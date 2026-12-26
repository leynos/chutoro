//! Compile-time contract checks for the `#[non_exhaustive]` public enums.
//!
//! `MstErrorCode`, `HierarchyErrorCode`, and `HnswErrorCode` are
//! `#[non_exhaustive]`, so downstream code must keep a wildcard arm when it
//! matches them. These fixtures pin the contract in both directions: an
//! exhaustive match fails to compile, and the wildcard form compiles.
//!
//! The generated `code()` and `as_str()` accessors are `#[must_use]`, so
//! discarding one of their results as a bare statement raises the
//! `unused_must_use` warning by default. The fixtures deny that lint, which
//! turns the warning into the compile error they assert. An explicit discard
//! with `let _ = ...` stays valid under the denial.
//!
//! `HnswInvariant` and `HnswInvariantViolation` carry the same wildcard-arm
//! contract. Their fixtures live here because this binary already belongs to the
//! nextest group that runs compiler-starting tests one at a time.

/// Verifies the error-code enums require a wildcard arm downstream.
#[test]
fn error_codes_require_wildcard_arm() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/trybuild/error_code_wildcard_match.rs");
    cases.compile_fail("tests/trybuild/error_code_mst_exhaustive.rs");
    cases.compile_fail("tests/trybuild/error_code_hierarchy_exhaustive.rs");
    cases.compile_fail("tests/trybuild/error_code_hnsw_exhaustive.rs");
}

/// Verifies a denied `unused_must_use` rejects a discarded accessor result.
#[test]
fn error_code_accessors_are_must_use() {
    let cases = trybuild::TestCases::new();
    cases.compile_fail("tests/trybuild/error_code_code_must_use.rs");
    cases.compile_fail("tests/trybuild/error_code_as_str_must_use.rs");
}

/// Verifies the invariant enums require a wildcard arm, and that
/// `HnswInvariant::all()` returns seven invariants.
#[test]
fn hnsw_invariants_require_wildcard_arm() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/trybuild/hnsw_invariant_wildcard_match.rs");
    cases.compile_fail("tests/trybuild/hnsw_invariant_exhaustive.rs");
    cases.compile_fail("tests/trybuild/hnsw_invariant_violation_exhaustive.rs");
}
