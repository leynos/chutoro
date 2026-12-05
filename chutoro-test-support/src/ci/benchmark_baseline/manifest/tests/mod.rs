//! Unit tests for baseline discovery and manifest recording.

mod measurement;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use rstest::rstest;
use tempfile::TempDir;

use super::{BaselineManifest, ToolVersions, discover_cases, write_manifest};
use crate::ci::benchmark_baseline::BaselineError;

/// A complete Criterion 0.5.1 estimates file with zero-valued estimates.
const ESTIMATES_JSON: &str = "{\"mean\":{\"confidence_interval\":{\"confidence_level\":0.95,\"lower_bound\":0.0,\"upper_bound\":0.0},\"point_estimate\":0.0,\"standard_error\":0.0},\"median\":{\"confidence_interval\":{\"confidence_level\":0.95,\"lower_bound\":0.0,\"upper_bound\":0.0},\"point_estimate\":0.0,\"standard_error\":0.0},\"median_abs_dev\":{\"confidence_interval\":{\"confidence_level\":0.95,\"lower_bound\":0.0,\"upper_bound\":0.0},\"point_estimate\":0.0,\"standard_error\":0.0},\"std_dev\":{\"confidence_interval\":{\"confidence_level\":0.95,\"lower_bound\":0.0,\"upper_bound\":0.0},\"point_estimate\":0.0,\"standard_error\":0.0}}";

/// Set one file's modification time without sleeping.
fn set_modified(path: &Path, time: SystemTime) {
    let file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("file must be openable to set its timestamp");
    file.set_modified(time).expect("timestamp must be settable");
}

/// A fixed instant used by the freshness tests.
fn instant(seconds_after_epoch: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(seconds_after_epoch)
}

/// Write the default single case into a fresh temporary directory.
fn single_case(root: &Path) -> PathBuf {
    write_case(
        root,
        "ci-reference",
        &CaseSpec {
            full_id: "fixture/alpha/plain",
            directory_name: "fixture/alpha/plain",
            required: true,
        },
    )
}

/// Discover with the default reference baseline and an optional marker.
fn discover_error(root: &Path, marker: Option<&Path>, expectation: &str) -> BaselineError {
    discover_cases(root, "ci-reference", marker).expect_err(expectation)
}

/// One case to stage for a discovery test.
struct CaseSpec<'a> {
    /// Recorded full identifier.
    full_id: &'a str,
    /// Directory name Criterion assigned.
    directory_name: &'a str,
    /// Whether the baseline carries every required file.
    required: bool,
}

/// Create an identifier directory with a `benchmark.json` and optional files.
fn write_case(root: &Path, baseline: &str, spec: &CaseSpec<'_>) -> PathBuf {
    let full_id = spec.full_id;
    let directory_name = spec.directory_name;
    let required = spec.required;
    let identifier_directory = root.join(directory_name);
    let baseline_directory = identifier_directory.join(baseline);
    fs::create_dir_all(&baseline_directory).expect("baseline directory must be created");
    let benchmark =
        format!("{{\"full_id\":\"{full_id}\",\"directory_name\":\"{directory_name}\"}}");
    fs::write(baseline_directory.join("benchmark.json"), benchmark)
        .expect("benchmark.json must be written");
    if required {
        fs::write(baseline_directory.join("estimates.json"), ESTIMATES_JSON)
            .expect("estimates.json must be written");
        fs::write(
            baseline_directory.join("sample.json"),
            "{\"sampling_mode\":\"Linear\",\"iters\":[1],\"times\":[1.0]}",
        )
        .expect("sample.json must be written");
    }
    baseline_directory
}

#[test]
fn discovery_finds_nested_identifiers_and_records_required_files() {
    let directory = TempDir::new().expect("temporary directory");
    single_case(directory.path());
    write_case(
        directory.path(),
        "ci-reference",
        &CaseSpec {
            full_id: "fixture/beta/n=1",
            directory_name: "fixture/beta/n=1",
            required: false,
        },
    );

    let cases =
        discover_cases(directory.path(), "ci-reference", None).expect("discovery must succeed");

    assert_eq!(cases.len(), 2);
    assert_eq!(
        cases.first().map(|case| case.full_id.as_str()),
        Some("fixture/alpha/plain")
    );
    assert!(
        cases
            .first()
            .is_some_and(|case| case.required_files.is_complete())
    );
    assert!(
        cases
            .get(1)
            .is_some_and(|case| !case.required_files.estimates)
    );
    assert_eq!(
        cases.get(1).map(|case| case.relative_directory.clone()),
        Some(PathBuf::from("fixture/beta/n=1"))
    );
}

#[test]
fn discovery_ignores_other_baseline_names() {
    let directory = TempDir::new().expect("temporary directory");
    write_case(
        directory.path(),
        "ci-current",
        &CaseSpec {
            full_id: "fixture/alpha/plain",
            directory_name: "fixture/alpha/plain",
            required: true,
        },
    );

    let cases =
        discover_cases(directory.path(), "ci-reference", None).expect("discovery must succeed");

    assert_eq!(cases, []);
}

#[test]
fn duplicate_identifiers_fail_discovery() {
    let directory = TempDir::new().expect("temporary directory");
    single_case(directory.path());
    write_case(
        directory.path(),
        "ci-reference",
        &CaseSpec {
            full_id: "fixture/alpha/plain",
            directory_name: "fixture/alpha/plain_2",
            required: true,
        },
    );

    let error = discover_error(directory.path(), None, "duplicate identifiers must fail");

    assert!(matches!(error, BaselineError::DuplicateId { .. }));
    let message = error.to_string();
    assert!(message.contains("fixture/alpha/plain"), "{message}");
}

#[test]
fn an_empty_baseline_with_a_pending_measurement_is_incomplete() {
    let directory = TempDir::new().expect("temporary directory");
    single_case(directory.path());
    let identifier = directory.path().join("fixture/beta");
    fs::create_dir_all(identifier.join("ci-reference")).expect("baseline directory");
    fs::create_dir_all(identifier.join("new")).expect("new directory");
    fs::write(
        identifier.join("new/benchmark.json"),
        "{\"full_id\":\"fixture/beta\",\"directory_name\":\"fixture/beta\"}",
    )
    .expect("pending benchmark.json must be written");

    let error = discover_error(directory.path(), None, "a failed first copy must fail");

    assert!(matches!(error, BaselineError::MissingRequiredFile { .. }));
    assert!(error.to_string().contains("fixture/beta"), "{error}");
}

#[test]
fn an_unrelated_empty_baseline_directory_is_ignored() {
    let directory = TempDir::new().expect("temporary directory");
    fs::create_dir_all(directory.path().join("fixture/beta/ci-reference"))
        .expect("empty baseline directory");

    let cases = discover_cases(directory.path(), "ci-reference", None)
        .expect("an unrelated empty directory is not evidence of a save");

    assert_eq!(cases, []);
}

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

#[test]
fn missing_marker_names_the_marker_path() {
    let directory = TempDir::new().expect("temporary directory");
    single_case(directory.path());
    let marker = directory.path().join("missing-marker.json");

    let error = discover_cases(directory.path(), "ci-reference", Some(&marker))
        .expect_err("missing marker must fail");

    let message = error.to_string();
    assert!(message.contains("missing-marker.json"), "{message}");
}

#[test]
fn manifest_is_written_as_readable_json() {
    let directory = TempDir::new().expect("temporary directory");
    let manifest = BaselineManifest {
        schema_version: 1,
        revision: "abc".to_owned(),
        bench: "hnsw".to_owned(),
        baseline: "ci-reference".to_owned(),
        output_root: PathBuf::from("/work/target/criterion"),
        tool_versions: ToolVersions {
            criterion: "0.5.1".to_owned(),
            cargo: "cargo 1.99.1".to_owned(),
            rustc: "rustc 1.99.1".to_owned(),
        },
        bench_arguments: vec!["--noplot".to_owned()],
        environment: std::collections::BTreeMap::new(),
        cases: Vec::new(),
    };
    let path = directory.path().join("evidence/manifest.json");

    write_manifest(&path, &manifest).expect("manifest must be written");

    let text = fs::read_to_string(&path).expect("manifest must be readable");
    assert!(text.contains("\"schema_version\": 1"));
    assert!(text.contains("\"baseline\": \"ci-reference\""));
}
