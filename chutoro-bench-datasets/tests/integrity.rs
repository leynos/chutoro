//! Integration tests for the checksum parsing and file verification contract.

use chutoro_bench_datasets::{
    Checksum, DigestAlgorithm, DigestSink, IntegrityFailure, RecipeError, Sha256Sink,
    new_digest_sink, verify_file,
};
use rstest::rstest;

mod common;
use common::expect_err;

/// Canonical lowercase 64-character hexadecimal digest payload.
const CANONICAL_HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// Unwrap a checksum error into its typed integrity failure.
fn integrity_failure(error: RecipeError) -> IntegrityFailure {
    match error {
        RecipeError::Integrity(failure) => *failure,
        other => panic!("expected an integrity failure, got: {other}"),
    }
}

/// Build a `sha256:`-prefixed value from a digest payload.
fn checksum_text(payload: &str) -> String {
    format!("sha256:{payload}")
}

/// Require `text` to be rejected and return its typed integrity failure.
fn rejected(text: &str) -> IntegrityFailure {
    integrity_failure(expect_err!(
        Checksum::parse(text),
        "fixture should be rejected"
    ))
}

/// How a checksum's hexadecimal digits are re-cased for a parse test.
#[derive(Clone, Copy, Debug)]
enum HexCase {
    /// Every digit upper-cased.
    Upper,
    /// Every even-indexed digit upper-cased.
    Mixed,
}

impl HexCase {
    /// Re-case `hex` according to this style.
    ///
    /// Folding both styles into one method removes two string-argument helpers
    /// that only differed in how they mapped each character.
    fn apply(self, hex: &str) -> String {
        match self {
            Self::Upper => hex.to_uppercase(),
            Self::Mixed => hex
                .chars()
                .enumerate()
                .map(|(index, character)| {
                    if index.is_multiple_of(2) {
                        character.to_ascii_uppercase()
                    } else {
                        character
                    }
                })
                .collect(),
        }
    }
}

#[test]
fn checksum_parse_round_trips_canonical_lowercase() {
    let text = checksum_text(CANONICAL_HEX);
    let checksum = Checksum::parse(&text).expect("canonical checksum should parse");

    assert_eq!(checksum.algorithm(), DigestAlgorithm::Sha256);
    assert_eq!(checksum.to_string(), text);
}

#[rstest]
#[case::uppercase(HexCase::Upper)]
#[case::mixed(HexCase::Mixed)]
fn checksum_parse_normalizes_hex_case(#[case] style: HexCase) {
    let canonical =
        Checksum::parse(&checksum_text(CANONICAL_HEX)).expect("lowercase checksum should parse");
    let variant = Checksum::parse(&checksum_text(&style.apply(CANONICAL_HEX)))
        .expect("case variant should parse");

    assert_eq!(variant, canonical);
    assert_eq!(variant.to_string(), checksum_text(CANONICAL_HEX));
}

#[rstest]
#[case::bare_digest("")]
#[case::empty_prefix(":")]
fn checksum_parse_rejects_missing_algorithm_prefix(#[case] prefix: &str) {
    let failure = rejected(&format!("{prefix}{CANONICAL_HEX}"));

    assert!(
        matches!(failure, IntegrityFailure::MissingAlgorithmPrefix),
        "expected MissingAlgorithmPrefix, got: {failure:?}",
    );
}

#[rstest]
#[case::md5("md5")]
#[case::uppercase_sha256("SHA256")]
fn checksum_parse_rejects_unknown_algorithm(#[case] prefix: &str) {
    let failure = rejected(&format!("{prefix}:{CANONICAL_HEX}"));

    let IntegrityFailure::UnknownAlgorithm { prefix: reported } = failure else {
        panic!("expected UnknownAlgorithm, got: {failure:?}");
    };
    assert_eq!(reported.as_ref(), prefix);
}

#[rstest]
#[case::empty(0)]
#[case::short(63)]
#[case::long(65)]
fn checksum_parse_rejects_wrong_digest_length(#[case] length: usize) {
    let failure = rejected(&checksum_text(&"a".repeat(length)));

    let IntegrityFailure::InvalidDigestLength {
        algorithm,
        expected,
        actual,
    } = failure
    else {
        panic!("expected InvalidDigestLength, got: {failure:?}");
    };
    assert_eq!(algorithm, DigestAlgorithm::Sha256);
    assert_eq!(expected, 64);
    assert_eq!(actual, length);
}

#[test]
fn checksum_parse_reports_first_invalid_hex_position() {
    let failure = rejected(&checksum_text(&format!("{}g", "a".repeat(63))));

    let IntegrityFailure::InvalidHexCharacter { position } = failure else {
        panic!("expected InvalidHexCharacter, got: {failure:?}");
    };
    assert_eq!(position, 63);
}

#[test]
fn checksum_parse_classifies_multibyte_payload_after_width_check() {
    // 62 hex digits plus a two-byte 'é' is 64 bytes, so the width check passes
    // and hexadecimal decoding reports the character's first byte.
    let failure = rejected(&checksum_text(&format!("{}é", "a".repeat(62))));

    let IntegrityFailure::InvalidHexCharacter { position } = failure else {
        panic!("expected InvalidHexCharacter, got: {failure:?}");
    };
    assert_eq!(position, 62);
}

#[test]
fn checksum_parse_rejects_multibyte_payload_before_decoding() {
    // 63 hex digits plus a two-byte 'é' is 65 bytes, so the width check wins
    // before any byte is decoded.
    let failure = rejected(&checksum_text(&format!("{}é", "a".repeat(63))));

    let IntegrityFailure::InvalidDigestLength { actual, .. } = failure else {
        panic!("expected InvalidDigestLength, got: {failure:?}");
    };
    assert_eq!(actual, 65);
}

#[test]
fn checksum_exposes_algorithm_and_digest_bytes() {
    let checksum =
        Checksum::parse(&checksum_text(CANONICAL_HEX)).expect("canonical checksum should parse");
    let leading: Vec<u8> = checksum.as_bytes().iter().copied().take(4).collect();

    assert_eq!(checksum.algorithm(), DigestAlgorithm::Sha256);
    assert_eq!(leading, vec![0x01, 0x23, 0x45, 0x67]);
}

/// Known SHA-256 digest of the empty input, as a constructed `Checksum`.
///
/// Built with [`Checksum::new`] rather than parsed from hex so the constant
/// needs no fallible conversion and carries no `expect` in a non-test helper.
const SHA256_EMPTY: Checksum = Checksum::new(
    DigestAlgorithm::Sha256,
    [
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9,
        0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
        0xb8, 0x55,
    ],
);

/// Known SHA-256 digest of `"abc"`, as a constructed `Checksum`.
const SHA256_ABC: Checksum = Checksum::new(
    DigestAlgorithm::Sha256,
    [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ],
);

#[rstest]
#[case::empty(b"", SHA256_EMPTY)]
#[case::abc(b"abc", SHA256_ABC)]
fn sha256_sink_matches_known_vectors(#[case] input: &[u8], #[case] expected: Checksum) {
    let mut sink = Sha256Sink::new();
    sink.update(input);
    assert_eq!(Box::new(sink).finish(), expected);
}

#[test]
fn digest_sink_streams_the_same_digest_as_one_shot() {
    // Chunk boundaries must not change the digest: streaming "ab" then "c"
    // yields the same SHA-256 as the single input "abc".
    let mut streamed: Box<dyn DigestSink> = new_digest_sink(DigestAlgorithm::Sha256);
    streamed.update(b"ab");
    streamed.update(b"c");

    assert_eq!(streamed.finish(), SHA256_ABC);
}

#[rstest]
#[case::empty(b"".as_slice(), SHA256_EMPTY)]
#[case::abc(b"abc".as_slice(), SHA256_ABC)]
fn verify_file_accepts_matching_bytes(#[case] input: &[u8], #[case] expected: Checksum) {
    verify_file(input, &expected).expect("matching bytes should verify");
}

/// Unwrap a verification error into its typed integrity failure.
fn verification_failure(error: RecipeError) -> IntegrityFailure {
    integrity_failure(error)
}

#[test]
fn verify_file_rejects_a_single_flipped_byte() {
    let mut corrupted = *b"abc";
    corrupted[1] ^= 0x01;

    let failure = verification_failure(
        verify_file(&corrupted[..], &SHA256_ABC).expect_err("a one-byte mutation must be rejected"),
    );
    let IntegrityFailure::DigestMismatch {
        expected: reported,
        actual,
    } = failure
    else {
        panic!("expected DigestMismatch, got: {failure:?}");
    };
    assert_eq!(reported, SHA256_ABC);
    assert_ne!(actual, SHA256_ABC);
}

#[test]
fn verify_file_rejects_truncated_input() {
    let failure = verification_failure(
        verify_file(&b"ab"[..], &SHA256_ABC)
            .expect_err("a truncated input must not match the full-length digest"),
    );

    assert!(matches!(failure, IntegrityFailure::DigestMismatch { .. }));
}
