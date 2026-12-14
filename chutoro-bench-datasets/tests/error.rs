//! Integration tests for public dataset recipe error helpers.

use std::error::Error;

use chutoro_bench_datasets::{
    Checksum, CleanupFailure, DigestAlgorithm, FailureClass, IntegrityFailure, Phase, PortName,
    RecipeError,
};
use rstest::{fixture, rstest};

/// Innermost adapter error reached through the source chain.
#[derive(Debug, thiserror::Error)]
#[error("inner")]
struct Inner;

/// Opaque outer error that wraps [`Inner`].
#[derive(Debug, thiserror::Error)]
#[error("outer")]
struct Outer {
    /// Source preserved by the transparent wrapper.
    #[source]
    source: Inner,
}

/// Driver-created cleanup error retaining an opaque phase failure.
#[fixture]
fn compound_cleanup_error() -> RecipeError {
    RecipeError::cleanup_with_phase_error(
        Phase::Prepare,
        RecipeError::other(Outer { source: Inner }),
        RecipeError::port(PortName::Storage, "cache locked"),
    )
}

#[test]
fn recipe_error_other_wraps_arbitrary_source() {
    let error = RecipeError::other(Outer { source: Inner });

    assert_eq!(error.to_string(), "outer");
    assert_eq!(
        error
            .source()
            .expect("opaque error should preserve source")
            .to_string(),
        "inner",
    );
}

#[rstest]
fn cleanup_with_phase_error_reports_both_reasons(compound_cleanup_error: RecipeError) {
    assert_eq!(
        compound_cleanup_error.to_string(),
        concat!(
            "cleanup failed in phase Prepare: port Storage failed: cache locked; ",
            "original phase error: outer",
        ),
    );

    let cleanup_failure = compound_cleanup_error
        .cleanup_failure()
        .expect("driver-created cleanup error should retain both failures");
    assert_eq!(
        cleanup_failure.to_string(),
        "port Storage failed: cache locked; original phase error: outer",
    );
}

#[rstest]
fn cleanup_failure_accessors_expose_both_errors(compound_cleanup_error: RecipeError) {
    let cleanup_failure = compound_cleanup_error
        .cleanup_failure()
        .expect("driver-created cleanup error should retain both failures");

    let RecipeError::Port(cleanup_error) = cleanup_failure.cleanup_error() else {
        panic!("cleanup error should be a port failure");
    };
    assert_eq!(cleanup_error.port, PortName::Storage);
    assert_eq!(cleanup_error.reason.as_ref(), "cache locked");

    let RecipeError::Other(phase_error) = cleanup_failure.phase_error() else {
        panic!("phase error should preserve the original recipe error");
    };
    assert!(
        phase_error.downcast_ref::<Outer>().is_some(),
        "phase error should expose the boxed opaque error",
    );
}

#[rstest]
fn cleanup_failure_source_chain_reaches_phase_source(compound_cleanup_error: RecipeError) {
    let cleanup_failure = compound_cleanup_error
        .source()
        .expect("cleanup error should expose its source")
        .downcast_ref::<CleanupFailure>()
        .expect("cleanup source should be the driver payload");

    let phase_error = cleanup_failure
        .source()
        .expect("cleanup payload should expose the phase error")
        .downcast_ref::<RecipeError>()
        .expect("cleanup payload source should be the phase recipe error");

    let RecipeError::Other(boxed_phase_error) = phase_error else {
        panic!("phase error should preserve the original recipe error");
    };
    assert_eq!(
        boxed_phase_error
            .downcast_ref::<Outer>()
            .expect("phase error should expose the boxed opaque error")
            .to_string(),
        "outer",
    );
    assert!(
        phase_error
            .source()
            .expect("transparent phase error should forward its source")
            .is::<Inner>(),
        "source chain should reach the innermost adapter error",
    );
}

#[rstest]
#[case::two_argument_cleanup(RecipeError::cleanup(
    Phase::Fetch,
    std::io::Error::other("remove cache"),
))]
#[case::non_cleanup_variant(RecipeError::validate("bad manifest"))]
fn cleanup_failure_is_none_without_the_driver_payload(#[case] error: RecipeError) {
    assert!(error.cleanup_failure().is_none());
}

#[test]
fn integrity_failure_boxed_payload_preserves_source() {
    let failure = IntegrityFailure::InvalidHexCharacter { position: 63 };
    let expected = failure.to_string();
    let error = RecipeError::integrity(failure);

    assert_eq!(error.to_string(), format!("integrity failed: {expected}"));
    assert_eq!(
        error
            .source()
            .expect("integrity error should preserve source")
            .to_string(),
        expected,
    );
}

/// A digest mismatch keeps both digests and exposes the boxed payload as the
/// error source, mirroring the parse-failure coverage above.
#[test]
fn integrity_failure_digest_mismatch_preserves_source() {
    let expected = Checksum::new(DigestAlgorithm::Sha256, [0x11; 32]);
    let actual = Checksum::new(DigestAlgorithm::Sha256, [0x22; 32]);
    let failure = IntegrityFailure::DigestMismatch {
        expected: expected.clone(),
        actual: actual.clone(),
    };
    let error = RecipeError::integrity(failure);

    assert_eq!(
        error.to_string(),
        format!("integrity failed: digest mismatch: expected {expected}, found {actual}"),
    );
    assert_eq!(
        error
            .source()
            .expect("integrity error should preserve source")
            .to_string(),
        format!("digest mismatch: expected {expected}, found {actual}"),
    );
}

/// Keeps the 32-byte `RecipeError` budget visible from the test suite.
///
/// The budget keeps `Result<_, RecipeError>` small enough for the workspace's
/// denied `clippy::result_large_err` lint. The `const _` guard beside
/// `RecipeError` in `src/error/mod.rs` enforces the same upper bound at compile
/// time; this test reports a breach by name.
#[test]
fn recipe_error_size_budget_is_respected() {
    assert!(
        std::mem::size_of::<RecipeError>() <= 32,
        concat!(
            "RecipeError grew past its 32-byte budget ({} bytes). The budget keeps ",
            "`Result<_, RecipeError>` within `clippy::result_large_err`, and the ",
            "`const _` guard in `src/error/mod.rs` enforces the same bound.",
        ),
        std::mem::size_of::<RecipeError>(),
    );
}

/// Each `RecipeError` variant maps to the documented [`FailureClass`] and to
/// the documented retry decision.
///
/// The table is exhaustive over the constructible variants so a new variant
/// that forgets to classify itself fails this test rather than defaulting. The
/// retry expectation is a written-out boolean, not `expected.is_retryable()`,
/// so changing the production predicate fails here instead of moving both
/// sides of the assertion together.
#[rstest]
#[case::invalid_source(RecipeError::invalid_source("ftp://x"), FailureClass::Contract, false)]
#[case::invalid_version(RecipeError::invalid_version("1.2"), FailureClass::Contract, false)]
#[case::integrity(
    RecipeError::integrity(IntegrityFailure::MissingAlgorithmPrefix),
    FailureClass::Pin,
    false
)]
#[case::validate(RecipeError::validate("bad"), FailureClass::Contract, false)]
#[case::prepare(RecipeError::prepare("bad"), FailureClass::Contract, false)]
#[case::publish(RecipeError::publish("bad"), FailureClass::Contract, false)]
#[case::port(
    RecipeError::port(PortName::Storage, "locked"),
    FailureClass::Local,
    false
)]
#[case::unsupported_platform(
    RecipeError::staging_lock_unsupported_platform(),
    FailureClass::Contract,
    false
)]
#[case::invalid_lock_name(
    RecipeError::staging_lock_invalid_name("../x.lock"),
    FailureClass::Contract,
    false
)]
#[case::lock_contended(
    RecipeError::staging_lock_contended("cache/x.lock", 5),
    FailureClass::Transient,
    true
)]
#[case::lock_io_other(
    RecipeError::staging_lock_io("cache/x.lock", std::io::Error::other("boom")),
    FailureClass::Local,
    false
)]
#[case::lock_io_interrupted(
    RecipeError::staging_lock_io(
        "cache/x.lock",
        std::io::Error::from(std::io::ErrorKind::Interrupted),
    ),
    FailureClass::Transient,
    true
)]
#[case::other_is_contract(
    RecipeError::other(std::io::Error::other("adapter")),
    FailureClass::Contract,
    false
)]
fn recipe_error_classifies_each_variant(
    #[case] error: RecipeError,
    #[case] expected: FailureClass,
    #[case] retryable: bool,
) {
    assert_eq!(error.class(), expected);
    assert_eq!(error.is_retryable(), retryable);
}

/// `FailureClass::is_retryable` is a written-out decision table over all five
/// classes, including the ones no constructible `RecipeError` reaches yet.
///
/// Each expected boolean is literal rather than derived from the predicate, so
/// editing the predicate cannot make the test agree with itself.
#[rstest]
#[case::transient(FailureClass::Transient, true)]
#[case::local(FailureClass::Local, false)]
#[case::pin(FailureClass::Pin, false)]
#[case::hostile(FailureClass::Hostile, false)]
#[case::contract(FailureClass::Contract, false)]
fn failure_class_retryability_covers_every_class(
    #[case] class: FailureClass,
    #[case] retryable: bool,
) {
    assert_eq!(class.is_retryable(), retryable);
}

/// A compound cleanup failure inherits the retained phase error's class.
#[rstest]
fn cleanup_error_inherits_phase_class(compound_cleanup_error: RecipeError) {
    assert_eq!(compound_cleanup_error.class(), FailureClass::Contract);
    assert!(!compound_cleanup_error.is_retryable());
}

/// A fetch-size failure is a contract problem, not a transient one.
#[test]
fn fetch_size_exceeded_is_a_contract_failure() {
    let url = chutoro_bench_datasets::SourceUrl::parse("https://example.test/x")
        .expect("source URL fixture should parse");
    let error = RecipeError::fetch_size_exceeded(url, 8);

    assert_eq!(error.class(), FailureClass::Contract);
}

/// A port I/O failure is classified by its error kind, so a transient read is
/// retryable and a local read is not. This is the distinction `verify_file`
/// relies on when it returns `PortIo` rather than flattening the error.
#[rstest]
#[case::timed_out(std::io::ErrorKind::TimedOut, FailureClass::Transient)]
#[case::would_block(std::io::ErrorKind::WouldBlock, FailureClass::Transient)]
#[case::not_found(std::io::ErrorKind::NotFound, FailureClass::Local)]
#[case::permission_denied(std::io::ErrorKind::PermissionDenied, FailureClass::Local)]
fn port_io_classifies_by_error_kind(
    #[case] kind: std::io::ErrorKind,
    #[case] expected: FailureClass,
) {
    let error = RecipeError::port_io(PortName::Storage, std::io::Error::from(kind));

    assert_eq!(error.class(), expected);
    assert_eq!(error.is_retryable(), expected == FailureClass::Transient);
    assert!(
        !error.to_string().is_empty(),
        "port I/O error should render a message",
    );
}

/// An interrupted read is transient, so a caller retries it.
#[test]
fn port_io_treats_interrupted_as_transient() {
    let error = RecipeError::port_io(
        PortName::Storage,
        std::io::Error::from(std::io::ErrorKind::Interrupted),
    );
    assert_eq!(error.class(), FailureClass::Transient);
}
