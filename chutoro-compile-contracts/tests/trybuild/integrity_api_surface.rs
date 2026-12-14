//! Compile-pass fixture: the integrity verification surface is usable.
//!
//! Exercises the `Integrity` value type, the `DigestSink` façade, the
//! `new_digest_sink` factory, and `verify_file` at their documented shapes, so
//! a downstream break in any of them fails the compile contract rather than an
//! integration test.

use chutoro_bench_datasets::{
    Checksum, DigestAlgorithm, DigestSink, Integrity, IntegrityFailure, RecipeError, Sha256Sink,
    SignatureSpec, SourceSpec, SourceUrl, new_digest_sink, verify_file,
};

const PINNED_SIZE: u64 = 3;

fn main() -> Result<(), RecipeError> {
    let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);

    // The pin pairs a digest with a byte length.
    let pinned = Integrity::pinned(checksum.clone(), PINNED_SIZE);
    assert_eq!(pinned.expected_size(), Some(PINNED_SIZE));
    assert!(pinned.is_pinned());

    // The escape hatch is a searchable value with its justification.
    let unpinned = Integrity::unpinned("upstream publishes no digest");
    assert_eq!(
        unpinned.justification(),
        Some("upstream publishes no digest"),
    );

    // A signature spec names only a trust root.
    let signed = Integrity::Signed {
        checksum: checksum.clone(),
        size_bytes: PINNED_SIZE,
        signature: SignatureSpec::new("release-key"),
    };
    assert!(signed.is_pinned());

    // A source carries the mandatory field and builder.
    let source = SourceSpec::primary(SourceUrl::parse("file://data.bin")?)
        .with_pin(checksum.clone(), PINNED_SIZE);
    assert_eq!(source.integrity.expected_size(), Some(PINNED_SIZE));

    // The sink façade erases the concrete hasher.
    let mut sink: Box<dyn DigestSink> = new_digest_sink(DigestAlgorithm::Sha256);
    sink.update(b"abc");
    let _ = sink.finish();
    let mut concrete = Sha256Sink::new();
    concrete.update(b"abc");

    // Verification returns a typed integrity failure, not an opaque error.
    let mismatch = verify_file(&b"xyz"[..], &checksum);
    assert!(matches!(
        mismatch,
        Err(RecipeError::Integrity(failure))
            if matches!(failure.as_ref(), IntegrityFailure::DigestMismatch { .. })
    ));

    Ok(())
}
