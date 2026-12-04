//! Staging-report tests that do not fit the compact runner suite.

use tempfile::TempDir;

use super::{manifest, write_baseline};
use crate::ci::benchmark_baseline::manifest::write_manifest;
use crate::ci::benchmark_baseline::preflight::PreflightReport;
use crate::ci::benchmark_baseline::runner::{PREFLIGHT_FILE, run_stage};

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
