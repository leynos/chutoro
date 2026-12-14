//! Property tests for checksum parsing, canonical display, and file
//! verification.

use chutoro_bench_datasets::{
    Checksum, DigestAlgorithm, DigestSink, IntegrityFailure, RecipeError, Sha256Sink,
    new_digest_sink, verify_file,
};
use chutoro_test_support::ci::property_test_profile::{PROPTEST_RNG_SEED, ProptestRunProfile};
use proptest::prelude::*;
use proptest::test_runner::{Config as ProptestConfig, RngSeed};

/// Build the suite proptest configuration shared with the recipe properties.
fn suite_proptest_config(default_cases: u32) -> ProptestConfig {
    let profile = ProptestRunProfile::load(default_cases, false);
    ProptestConfig {
        cases: profile.cases(),
        fork: profile.fork(),
        // Rejects are a budget for the whole run, so a deep run needs one in
        // proportion to the cases it asks for. See #260.
        max_global_rejects: profile.max_global_rejects(),
        rng_seed: RngSeed::Fixed(PROPTEST_RNG_SEED),
        ..ProptestConfig::default()
    }
}

/// Report whether `value` matches `^sha256:[0-9A-Fa-f]{64}$`.
fn is_valid_checksum_text(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|payload| {
        payload.len() == 64 && payload.bytes().all(|byte| byte.is_ascii_hexdigit())
    })
}

proptest! {
    #![proptest_config(suite_proptest_config(256))]

    #[test]
    fn checksum_round_trips_through_display(bytes in any::<[u8; 32]>()) {
        let checksum = Checksum::new(DigestAlgorithm::Sha256, bytes);
        let text = checksum.to_string();

        prop_assert!(text.starts_with("sha256:"));
        let parsed = Checksum::parse(&text)?;
        prop_assert_eq!(&parsed, &checksum);
        prop_assert_eq!(parsed.as_bytes(), &bytes);
    }

    #[test]
    fn checksum_parse_rejects_text_outside_the_grammar(value in any::<String>()) {
        prop_assume!(!is_valid_checksum_text(&value));
        prop_assert!(Checksum::parse(&value).is_err());
    }

    #[test]
    fn checksum_parse_rejects_non_hex_digest_bodies(payload in "[ -~]{64}") {
        prop_assume!(!payload.bytes().all(|byte| byte.is_ascii_hexdigit()));
        let text = format!("sha256:{payload}");
        prop_assert!(Checksum::parse(&text).is_err());
    }

    /// Streaming bytes through a `DigestSink` in one pass, hashing the whole
    /// buffer with a fresh `Sha256Sink`, and verifying it with `verify_file`
    /// all agree over arbitrary contents. The interruption point is `split`,
    /// which lands inside the buffer: a digest that carried any per-chunk state
    /// incorrectly would diverge only when the split is exercised.
    #[test]
    fn streaming_and_verify_agree_over_arbitrary_contents_and_splits(
        bytes in prop::collection::vec(any::<u8>(), 0..4096),
        raw_split in 0_usize..4096,
    ) {
        let split = raw_split.min(bytes.len());

        let one_shot = {
            let mut sink = Sha256Sink::new();
            sink.update(&bytes);
            Box::new(sink).finish()
        };

        let streamed = {
            let mut sink: Box<dyn DigestSink> = new_digest_sink(DigestAlgorithm::Sha256);
            if let Some(head) = bytes.get(..split) {
                sink.update(head);
            }
            if let Some(tail) = bytes.get(split..) {
                sink.update(tail);
            }
            sink.finish()
        };

        prop_assert_eq!(&streamed, &one_shot);
        verify_file(bytes.as_slice(), &one_shot)?;
    }

    /// A single flipped byte is always a digest mismatch, never a false
    /// acceptance.
    #[test]
    fn verify_file_rejects_any_single_byte_mutation(
        bytes in prop::collection::vec(any::<u8>(), 1..2048),
        raw_position in 0_usize..2048,
        flip in 1_u8..=255,
    ) {
        // Clamp rather than reduce modulo: `integer_division_remainder_used`
        // is denied workspace-wide, and any in-range index exercises the same
        // "one byte differs" case.
        let position = raw_position.min(bytes.len().saturating_sub(1));
        let expected = {
            let mut sink = Sha256Sink::new();
            sink.update(&bytes);
            Box::new(sink).finish()
        };

        let mut mutated = bytes.clone();
        if let Some(byte) = mutated.get_mut(position) {
            *byte ^= flip;
        }
        prop_assume!(mutated != bytes);

        let is_mismatch = matches!(
            verify_file(mutated.as_slice(), &expected),
            Err(RecipeError::Integrity(failure))
                if matches!(failure.as_ref(), IntegrityFailure::DigestMismatch { .. })
        );
        prop_assert!(is_mismatch);
    }
}
