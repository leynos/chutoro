//! Compile-time contract check for the distance error type.
//!
//! `DistanceError` is `#[non_exhaustive]`, so downstream code must keep a
//! wildcard arm when it matches the error. The fixtures pin both directions:
//! a match that names every variant fails to compile, and the wildcard form
//! compiles.

/// Verifies `DistanceError` requires a wildcard arm downstream.
#[test]
fn distance_error_requires_wildcard_arm() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/trybuild/distance_error_wildcard_match.rs");
    cases.compile_fail("tests/trybuild/distance_error_exhaustive.rs");
}
