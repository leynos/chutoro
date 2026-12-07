//! Tests for identifier-directory and reference-source overlap rules.

use std::path::PathBuf;

use rstest::rstest;

use super::{
    assert_incompatible, assert_mentions, assert_pair_incompatible, case, case_at, check,
    check_pair_error, current, manifest, reference,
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

#[test]
fn a_staging_destination_cannot_cover_a_removed_reference_source() {
    let reference_manifest = manifest(
        "ci-reference",
        vec![case_at("fixture/a", "x"), case_at("fixture/b", "x_2")],
    );
    let current_manifest = manifest(
        "ci-current",
        vec![case_at("fixture/a", "x_2"), case_at("fixture/c", "x")],
    );

    let error = check_pair_error(
        &reference_manifest,
        &current_manifest,
        "a removed identifier's source must still be protected",
    );

    assert_incompatible(&error);
    assert!(matches!(error, BaselineError::OverlappingPaths { .. }));
    assert!(error.to_string().contains("reference source"), "{error}");
}

#[test]
fn identical_baseline_names_are_incompatible() {
    let reference_manifest = reference(vec![case("fixture/alpha", true)]);
    let current_manifest = reference(vec![case("fixture/alpha", true)]);

    assert_pair_incompatible(&reference_manifest, &current_manifest, &["baseline names"]);
}

#[rstest]
#[case::dot_prefix("./ci-current")]
#[case::separator("nested/ci-current")]
#[case::parent("..")]
fn baseline_names_must_be_plain_directory_components(#[case] name: &str) {
    let reference_manifest = reference(vec![case("fixture/alpha", true)]);
    let mut current_manifest = current(vec![case("fixture/alpha", true)]);
    current_manifest.baseline = name.to_owned();

    assert_pair_incompatible(&reference_manifest, &current_manifest, &["baseline name"]);
}

#[test]
fn a_baseline_alias_cannot_impersonate_the_current_baseline() {
    let mut reference_manifest = reference(vec![case("fixture/alpha", true)]);
    reference_manifest.baseline = "./ci-current".to_owned();
    let current_manifest = current(vec![case("fixture/alpha", true)]);

    assert_pair_incompatible(&reference_manifest, &current_manifest, &["baseline name"]);
}

#[test]
fn baseline_names_differing_only_by_case_are_incompatible() {
    let mut reference_manifest = reference(vec![case("fixture/alpha", true)]);
    reference_manifest.baseline = "ci-current".to_owned();
    let mut current_manifest = current(vec![case("fixture/alpha", true)]);
    current_manifest.baseline = "CI-CURRENT".to_owned();

    let error = check_pair_error(
        &reference_manifest,
        &current_manifest,
        "case-only baseline aliases must be refused",
    );

    assert_incompatible(&error);
    assert_mentions(&error, &["baseline names"]);
}

#[rstest]
#[case::change("Change")]
#[case::new("NEW")]
fn reserved_baseline_names_are_case_insensitive(#[case] name: &str) {
    let reference_manifest = reference(vec![case("fixture/alpha", true)]);
    let mut current_manifest = current(vec![case("fixture/alpha", true)]);
    current_manifest.baseline = name.to_owned();

    let error = check_pair_error(
        &reference_manifest,
        &current_manifest,
        "a reserved baseline name must be refused in any case",
    );

    assert_incompatible(&error);
    assert_mentions(&error, &["baseline name"]);
}
