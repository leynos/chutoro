//! Tests for baseline-name and output-root validation in staging.

use std::fs;

use rstest::rstest;
use tempfile::TempDir;

use super::super::{StageRequest, stage};
use super::{comparable, write_baseline};
use crate::ci::benchmark_baseline::BaselineError;

#[rstest]
#[case::change("change")]
#[case::new("NEW")]
fn stage_rejects_reserved_baseline_names(#[case] baseline: &str) {
    let reference = TempDir::new().expect("reference directory");
    let current = TempDir::new().expect("current directory");
    write_baseline(reference.path(), "fixture/alpha", baseline, "reference");
    let case = comparable("fixture/alpha", "fixture/alpha", "fixture/alpha");

    let error = stage(&StageRequest {
        reference_root: reference.path(),
        current_root: current.path(),
        reference_baseline: baseline,
        comparable: &[case],
    })
    .expect_err("a reserved baseline name must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(!current.path().join("fixture/alpha").exists());
}

#[rstest]
#[case::dot_change("./change")]
#[case::dot_new("./new")]
#[case::separator("nested/ci-reference")]
fn stage_rejects_non_plain_baseline_names(#[case] baseline: &str) {
    let reference = TempDir::new().expect("reference directory");
    let current = TempDir::new().expect("current directory");
    write_baseline(
        reference.path(),
        "fixture/alpha",
        "ci-reference",
        "reference",
    );
    let destination = write_baseline(current.path(), "fixture/alpha", "ci-reference", "previous");

    let error = stage(&StageRequest {
        reference_root: reference.path(),
        current_root: current.path(),
        reference_baseline: baseline,
        comparable: &[comparable(
            "fixture/alpha",
            "fixture/alpha",
            "fixture/alpha",
        )],
    })
    .expect_err("a non-plain baseline name must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(destination.join("benchmark.json").is_file());
}

#[test]
fn stage_rejects_equal_output_roots() {
    let root = TempDir::new().expect("shared root");
    write_baseline(root.path(), "fixture/alpha", "ci-reference", "reference");

    let error = stage(&StageRequest {
        reference_root: root.path(),
        current_root: root.path(),
        reference_baseline: "ci-reference",
        comparable: &[comparable(
            "fixture/alpha",
            "fixture/alpha",
            "fixture/alpha",
        )],
    })
    .expect_err("equal output roots must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(error.to_string().contains("output roots"), "{error}");
}

#[test]
fn stage_rejects_nested_output_roots() {
    let parent = TempDir::new().expect("parent root");
    let current = parent.path().join("current");
    fs::create_dir_all(&current).expect("nested current root");
    write_baseline(parent.path(), "fixture/alpha", "ci-reference", "reference");

    let error = stage(&StageRequest {
        reference_root: parent.path(),
        current_root: &current,
        reference_baseline: "ci-reference",
        comparable: &[comparable(
            "fixture/alpha",
            "fixture/alpha",
            "fixture/alpha",
        )],
    })
    .expect_err("nested output roots must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(error.to_string().contains("output roots"), "{error}");
}

#[cfg(unix)]
#[test]
fn stage_rejects_symlink_aliased_output_roots() {
    use std::os::unix::fs::symlink;

    let real = TempDir::new().expect("real root");
    let outer = TempDir::new().expect("outer root");
    let alias = outer.path().join("link");
    symlink(real.path(), &alias).expect("the alias must be created");
    write_baseline(real.path(), "fixture/alpha", "ci-reference", "reference");

    let error = stage(&StageRequest {
        reference_root: real.path(),
        current_root: &alias,
        reference_baseline: "ci-reference",
        comparable: &[comparable(
            "fixture/alpha",
            "fixture/alpha",
            "fixture/alpha",
        )],
    })
    .expect_err("symlink-aliased output roots must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(error.to_string().contains("output roots"), "{error}");
}

#[test]
fn stage_reports_unresolvable_output_roots() {
    let reference = TempDir::new().expect("reference directory");
    let current = TempDir::new().expect("current directory");
    let missing = current.path().join("missing");

    let error = stage(&StageRequest {
        reference_root: reference.path(),
        current_root: &missing,
        reference_baseline: "ci-reference",
        comparable: &[],
    })
    .expect_err("a missing output root must fail");

    assert!(matches!(error, BaselineError::OutputRoot { .. }));
    assert!(error.to_string().contains("missing"), "{error}");
}
