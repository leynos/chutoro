//! Tests for identifier-directory and reference-source overlap rules.

use std::path::PathBuf;

use rstest::rstest;

use super::{
    assert_incompatible, case, case_at, check, check_pair_error, current, manifest, reference,
};
use crate::ci::benchmark_baseline::BaselineError;

#[rstest]
#[case::change_cleanup("fixture/change")]
#[case::staging_reference("fixture/ci-reference")]
#[case::beneath_cleanup("fixture/change/deep")]
fn identifier_directories_that_overlap_staging_paths_are_rejected(#[case] nested_id: &str) {
    let cases = vec![case("fixture", true), case(nested_id, true)];

    let error = check_pair_error(
        &reference(cases.clone()),
        &current(cases),
        "an identifier directory on a staging path must be refused",
    );

    assert_incompatible(&error);
    assert!(matches!(error, BaselineError::OverlappingPaths { .. }));
    assert!(error.to_string().contains(nested_id), "{error}");
}

#[test]
fn nested_identifiers_without_a_path_collision_are_comparable() {
    let cases = vec![case("fixture", true), case("fixture/alpha", true)];

    let compatibility = check(&reference(cases.clone()), &current(cases))
        .expect("nested identifiers without a collision are comparable");

    assert_eq!(compatibility.comparable.len(), 2);
}

#[test]
fn a_staging_destination_cannot_cover_another_reference_source() {
    let reference_manifest = manifest(
        "ci-reference",
        vec![case_at("fixture/a", "x"), case_at("fixture/b", "x_2")],
    );
    let current_manifest = manifest(
        "ci-current",
        vec![case_at("fixture/a", "x_2"), case_at("fixture/b", "x")],
    );

    let error = check_pair_error(
        &reference_manifest,
        &current_manifest,
        "a staging destination on another reference source must be refused",
    );

    assert_incompatible(&error);
    assert!(matches!(error, BaselineError::OverlappingPaths { .. }));
    assert!(error.to_string().contains("reference source"), "{error}");
}

#[test]
fn a_staging_destination_cannot_contain_its_own_reference_source() {
    let mut reference_manifest = manifest("ci-reference", vec![case("fixture", true)]);
    reference_manifest.output_root = PathBuf::from("/work/criterion/fixture/ci-reference");
    let mut current_manifest = manifest("ci-current", vec![case("fixture", true)]);
    current_manifest.output_root = PathBuf::from("/work/criterion");

    let error = check_pair_error(
        &reference_manifest,
        &current_manifest,
        "a destination containing its own source must be refused",
    );

    assert_incompatible(&error);
    assert!(matches!(error, BaselineError::OverlappingPaths { .. }));
    assert!(error.to_string().contains("reference source"), "{error}");
}

#[test]
fn separate_output_roots_keep_swapped_directories_comparable() {
    let mut reference_manifest = manifest(
        "ci-reference",
        vec![case_at("fixture/a", "x"), case_at("fixture/b", "x_2")],
    );
    let mut current_manifest = manifest(
        "ci-current",
        vec![case_at("fixture/a", "x_2"), case_at("fixture/b", "x")],
    );
    reference_manifest.output_root = PathBuf::from("/reference/target/criterion");
    current_manifest.output_root = PathBuf::from("/current/target/criterion");

    let compatibility = check(&reference_manifest, &current_manifest)
        .expect("separate roots cannot share a source path");

    assert_eq!(compatibility.comparable.len(), 2);
}
