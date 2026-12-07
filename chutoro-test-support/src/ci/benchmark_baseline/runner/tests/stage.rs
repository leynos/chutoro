//! Staging-report tests that do not fit the compact runner suite.

use std::fs;

use tempfile::TempDir;

use super::super::artifacts::write_stage_filter;
use super::super::{stage_compatibility, stage_transfer};
use super::{manifest, write_baseline};
use crate::ci::benchmark_baseline::compatibility::Compatibility;
use crate::ci::benchmark_baseline::manifest::write_manifest;
use crate::ci::benchmark_baseline::preflight::{ComparableCase, PreflightReport};
use crate::ci::benchmark_baseline::runner::{PREFLIGHT_FILE, run_stage};
use crate::ci::benchmark_baseline::verdict::error_outcome;
use crate::ci::benchmark_baseline::{BaselineError, Outcome};

#[test]
fn a_missing_current_manifest_still_records_the_reference_summary() {
    let reference = TempDir::new().expect("reference directory");
    let evidence = TempDir::new().expect("evidence directory");
    write_baseline(reference.path(), "fixture/alpha", "ci-reference");
    let reference_path = evidence.path().join("reference-manifest.json");
    write_manifest(
        &reference_path,
        &manifest(
            reference.path(),
            "ci-reference",
            "aaa",
            &[("fixture/alpha", "fixture/alpha")],
        ),
    )
    .expect("reference manifest must be written");

    run_stage(&crate::ci::benchmark_baseline::args::StageArgs {
        bench: "hnsw".to_owned(),
        reference_manifest: reference_path,
        current_manifest: evidence.path().join("missing-current-manifest.json"),
        evidence: evidence.path().to_path_buf(),
        filter_output: None,
    })
    .expect_err("a missing current manifest must fail staging");

    let report = PreflightReport::read(&evidence.path().join(PREFLIGHT_FILE))
        .expect("a preflight report must be written on failure");
    let summary = report
        .reference
        .expect("the readable reference summary must be recorded");
    assert_eq!(summary.revision, "aaa");
}

#[test]
fn stage_compatibility_rejects_a_different_requested_bench() {
    let reference_root = TempDir::new().expect("reference directory");
    let current_root = TempDir::new().expect("current directory");
    let reference = manifest(
        reference_root.path(),
        "ci-reference",
        "aaa",
        &[("fixture/alpha", "fixture/alpha")],
    );
    let current = manifest(
        current_root.path(),
        "ci-current",
        "bbb",
        &[("fixture/alpha", "fixture/alpha")],
    );

    let error = stage_compatibility(&reference, &current, "mst")
        .expect_err("a manifest for another benchmark must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
}

#[test]
fn stage_transfer_copies_the_comparable_baselines() {
    let reference = TempDir::new().expect("reference directory");
    let current = TempDir::new().expect("current directory");
    write_baseline(reference.path(), "fixture/alpha", "ci-reference");
    write_baseline(current.path(), "fixture/alpha", "ci-current");
    let reference_manifest = manifest(
        reference.path(),
        "ci-reference",
        "aaa",
        &[("fixture/alpha", "fixture/alpha")],
    );
    let current_manifest = manifest(
        current.path(),
        "ci-current",
        "bbb",
        &[("fixture/alpha", "fixture/alpha")],
    );
    let compatibility = Compatibility {
        comparable: vec![ComparableCase {
            full_id: "fixture/alpha".to_owned(),
            reference_directory: "fixture/alpha".into(),
            current_directory: "fixture/alpha".into(),
        }],
        new_unverified: Vec::new(),
        removed: Vec::new(),
    };

    let outcome = stage_transfer(&reference_manifest, &current_manifest, &compatibility)
        .expect("the comparable baseline must be staged");

    assert_eq!(outcome.staged.len(), 1);
    assert!(current.path().join("fixture/alpha/ci-reference").is_dir());
}

#[test]
fn write_stage_filter_writes_only_when_requested() {
    let directory = TempDir::new().expect("evidence directory");
    let path = directory.path().join("filter.txt");

    write_stage_filter(Some(&path), "^(fixture/alpha)$").expect("the filter must be written");
    assert_eq!(
        fs::read_to_string(&path).expect("the filter must be readable"),
        "^(fixture/alpha)$\n"
    );
    write_stage_filter(None, "^(fixture/alpha)$").expect("no filter is not an error");
}

#[test]
fn stage_compatibility_rejects_a_shared_output_root() {
    let shared = TempDir::new().expect("shared directory");
    let reference = manifest(
        shared.path(),
        "ci-reference",
        "aaa",
        &[("fixture/alpha", "fixture/alpha")],
    );
    let current = manifest(
        shared.path(),
        "ci-current",
        "bbb",
        &[("fixture/alpha", "fixture/alpha")],
    );

    let error = stage_compatibility(&reference, &current, "hnsw")
        .expect_err("a shared output root must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(error.to_string().contains("output roots"), "{error}");
}

#[test]
fn stage_compatibility_rejects_nested_output_roots() {
    let shared = TempDir::new().expect("shared directory");
    let reference_root = shared.path().join("criterion");
    let current_root = reference_root.join("current");
    std::fs::create_dir_all(&current_root).expect("nested current root");
    let reference = manifest(
        &reference_root,
        "ci-reference",
        "aaa",
        &[("fixture/alpha", "fixture/alpha")],
    );
    let current = manifest(
        &current_root,
        "ci-current",
        "bbb",
        &[("fixture/alpha", "fixture/alpha")],
    );

    let error = stage_compatibility(&reference, &current, "hnsw")
        .expect_err("a nested output root must be refused");

    assert!(matches!(error, BaselineError::Incompatible { .. }));
    assert!(error.to_string().contains("output roots"), "{error}");
}

#[test]
fn incompatible_manifests_fail_staging_with_a_preflight_report() {
    let reference = TempDir::new().expect("reference directory");
    let current = TempDir::new().expect("current directory");
    let evidence = TempDir::new().expect("evidence directory");
    write_baseline(reference.path(), "fixture/alpha", "ci-reference");
    write_baseline(current.path(), "fixture/alpha", "ci-current");
    let reference_path = evidence.path().join("reference-manifest.json");
    let current_path = evidence.path().join("current-manifest.json");
    let mut reference_manifest = manifest(
        reference.path(),
        "ci-reference",
        "aaa",
        &[("fixture/alpha", "fixture/alpha")],
    );
    reference_manifest.tool_versions.criterion = "0.4.0".to_owned();
    write_manifest(&reference_path, &reference_manifest).expect("manifest must be written");
    write_manifest(
        &current_path,
        &manifest(
            current.path(),
            "ci-current",
            "bbb",
            &[("fixture/alpha", "fixture/alpha")],
        ),
    )
    .expect("manifest must be written");

    let error = run_stage(&crate::ci::benchmark_baseline::args::StageArgs {
        bench: "hnsw".to_owned(),
        reference_manifest: reference_path,
        current_manifest: current_path,
        evidence: evidence.path().to_path_buf(),
        filter_output: None,
    })
    .expect_err("incompatible manifests must fail staging");

    assert_eq!(error_outcome(&error), Some(Outcome::Incompatible));
    let report = PreflightReport::read(&evidence.path().join(PREFLIGHT_FILE))
        .expect("a preflight report must be written on failure");
    assert_eq!(report.outcome, Outcome::Incompatible);
    assert_eq!(report.diagnostics.len(), 1);
}
