//! Tests for pending saves that discovery must not read as complete.

use std::fs;

use rstest::rstest;
use tempfile::TempDir;

use super::super::discover_cases;
use super::{CaseSpec, discover_error, instant, set_modified, single_case, write_case};
use crate::ci::benchmark_baseline::BaselineError;

/// Create an identifier with a pending measurement and no baseline directory.
fn pending_measurement(marker_seconds: u64, pending_seconds: u64) -> TempDir {
    let directory = TempDir::new().expect("temporary directory");
    let identifier = directory.path().join("fixture/beta");
    fs::create_dir_all(identifier.join("new")).expect("new directory");
    fs::write(
        identifier.join("new/benchmark.json"),
        "{\"full_id\":\"fixture/beta\",\"directory_name\":\"fixture/beta\"}",
    )
    .expect("pending benchmark.json must be written");
    let marker = directory.path().join("verdict.json");
    fs::write(&marker, "{}").expect("marker must be written");
    set_modified(&marker, instant(marker_seconds));
    set_modified(
        &identifier.join("new/benchmark.json"),
        instant(pending_seconds),
    );
    directory
}

#[rstest]
#[case::absent_baseline(false)]
#[case::baseline_is_a_file(true)]
fn a_fresh_measurement_without_a_usable_baseline_directory_is_incomplete(
    #[case] create_file: bool,
) {
    let directory = pending_measurement(1_000, 2_000);
    if create_file {
        fs::write(
            directory.path().join("fixture/beta/ci-reference"),
            "blocked",
        )
        .expect("blocking file must be written");
    }
    let marker = directory.path().join("verdict.json");

    let error = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect_err("a fresh save without a baseline directory must fail");

    assert!(matches!(error, BaselineError::MissingRequiredFile { .. }));
    assert!(error.to_string().contains("fixture/beta"), "{error}");
}

#[test]
fn a_pending_record_beside_an_older_baseline_fails_closed() {
    let directory = TempDir::new().expect("temporary directory");
    // An older complete baseline shares the root. Attribution is unsafe, so
    // discovery must report incomplete evidence rather than a removed id.
    write_case(
        directory.path(),
        "ci-reference",
        &CaseSpec {
            full_id: "fixture/beta",
            directory_name: "fixture/beta",
            required: true,
        },
    );
    let pending = directory.path().join("fixture/beta/new");
    fs::create_dir_all(&pending).expect("pending directory must be created");
    fs::write(
        pending.join("benchmark.json"),
        "{\"full_id\":\"fixture/beta\",\"directory_name\":\"fixture/beta\"}",
    )
    .expect("pending benchmark.json must be written");
    let marker = directory.path().join("verdict.json");
    fs::write(&marker, "{}").expect("marker must be written");
    set_modified(&marker, instant(1_000));
    set_modified(&pending.join("benchmark.json"), instant(2_000));

    let error = discover_cases(directory.path(), "ci-current", Some(&marker))
        .expect_err("an unattributable pending record must fail closed");

    assert!(matches!(error, BaselineError::MissingRequiredFile { .. }));
    assert!(error.to_string().contains("fixture/beta"), "{error}");
}

#[rstest]
#[case::sample("sample.json")]
#[case::estimates("estimates.json")]
fn a_measurement_entry_without_metadata_is_incomplete(#[case] entry: &str) {
    let directory = TempDir::new().expect("temporary directory");
    // A valid baseline keeps the failure specific to the damaged identifier.
    single_case(directory.path());
    let damaged = directory.path().join("fixture/beta/ci-reference");
    fs::create_dir_all(&damaged).expect("damaged baseline directory");
    fs::create_dir(damaged.join(entry)).expect("a directory must stand in for the entry");

    let error = discover_cases(directory.path(), "ci-reference", None)
        .expect_err("a measurement entry without metadata must fail");

    assert!(matches!(error, BaselineError::MissingRequiredFile { .. }));
    let message = error.to_string();
    assert!(message.contains("fixture/beta"), "{message}");
}

#[test]
fn a_stale_measurement_without_a_baseline_directory_is_historical() {
    let directory = pending_measurement(2_000, 1_000);
    let marker = directory.path().join("verdict.json");

    let cases = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect("historical pending data must be ignored");

    assert_eq!(cases, []);
}

#[test]
fn malformed_benchmark_json_names_the_path() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::write(baseline_directory.join("benchmark.json"), "{not json")
        .expect("malformed benchmark.json must be written");

    let error = discover_error(directory.path(), None, "malformed metadata must fail");

    let message = error.to_string();
    assert!(message.contains("benchmark.json"), "{message}");
}

#[test]
fn directory_name_mismatch_is_reported() {
    let directory = TempDir::new().expect("temporary directory");
    single_case(directory.path());
    let other = directory.path().join("fixture/wrong");
    let other_baseline = other.join("ci-reference");
    fs::create_dir_all(&other_baseline).expect("directory must be created");
    fs::write(
        other_baseline.join("benchmark.json"),
        "{\"full_id\":\"fixture/alpha/plain\",\"directory_name\":\"fixture/alpha/plain\"}",
    )
    .expect("benchmark.json must be written");

    let error = discover_error(directory.path(), None, "mismatched directory must fail");

    let message = error.to_string();
    assert!(message.contains("records directory"), "{message}");
}

#[test]
fn stale_baselines_are_rejected_against_the_marker() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    // Explicit timestamps make the ordering unambiguous whatever the host's
    // filesystem timestamp granularity is.
    for file in ["benchmark.json", "estimates.json", "sample.json"] {
        set_modified(&baseline_directory.join(file), instant(1_000));
    }
    let marker = directory.path().join("verdict.json");
    fs::write(&marker, "{}").expect("marker must be written");
    set_modified(&marker, instant(2_000));

    let error = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect_err("stale baseline must fail");

    assert!(matches!(error, BaselineError::StaleBaseline { .. }));
    let message = error.to_string();
    assert!(message.contains("older than"), "{message}");
    assert!(baseline_directory.join("benchmark.json").is_file());
}

#[test]
fn a_stale_sample_is_rejected_even_when_its_metadata_is_fresh() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    let marker = directory.path().join("verdict.json");
    fs::write(&marker, "{}").expect("marker must be written");
    set_modified(&marker, instant(1_000));
    for file in ["benchmark.json", "estimates.json"] {
        set_modified(&baseline_directory.join(file), instant(2_000));
    }
    set_modified(&baseline_directory.join("sample.json"), instant(500));

    let error = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect_err("a stale sample must fail");

    assert!(matches!(error, BaselineError::StaleBaseline { .. }));
    assert!(error.to_string().contains("sample.json"), "{error}");
}

#[test]
fn fresh_baselines_pass_the_marker_check() {
    let directory = TempDir::new().expect("temporary directory");
    let marker = directory.path().join("verdict.json");
    fs::write(&marker, "{}").expect("marker must be written");
    set_modified(&marker, instant(1_000));
    let baseline_directory = single_case(directory.path());
    for file in ["benchmark.json", "estimates.json", "sample.json"] {
        set_modified(&baseline_directory.join(file), instant(2_000));
    }

    let cases = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect("fresh baseline must be accepted");

    assert_eq!(cases.len(), 1);
}
