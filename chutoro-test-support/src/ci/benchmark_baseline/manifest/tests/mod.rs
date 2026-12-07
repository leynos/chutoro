//! Unit tests for baseline discovery and manifest recording.

mod measurement;
mod save;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use tempfile::TempDir;

use super::{
    BaselineCase, BaselineManifest, InventoryRequest, RequiredFiles, ToolVersions, discover_cases,
    inventory_with_runner, read_manifest, write_manifest,
};
use crate::ci::benchmark_baseline::BaselineError;
use crate::ci::benchmark_baseline::test_support::{FakeRunner, snapshot_tree};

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
            "{\"sampling_mode\":\"Linear\",\"iters\":[1,1],\"times\":[1.0,1.0]}",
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
fn a_manifest_directory_that_escapes_the_root_is_rejected() {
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
        cases: vec![BaselineCase {
            full_id: "fixture/alpha".to_owned(),
            directory_name: "../escape".to_owned(),
            relative_directory: PathBuf::from("../escape"),
            required_files: RequiredFiles {
                benchmark: true,
                estimates: true,
                sample: true,
            },
        }],
    };
    let path = directory.path().join("manifest.json");
    write_manifest(&path, &manifest).expect("the manifest must be written");

    let error = read_manifest(&path).expect_err("an escaping directory must be refused");

    assert!(matches!(error, BaselineError::UnsafeRelativePath { .. }));
    let message = error.to_string();
    assert!(message.contains("fixture/alpha"), "{message}");
    assert!(message.contains("../escape"), "{message}");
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

    let read_back = read_manifest(&path).expect("the written manifest must parse");
    assert_eq!(read_back, manifest);
}

#[test]
fn inventory_runs_only_version_commands_and_writes_nothing() {
    let workspace = TempDir::new().expect("temporary workspace");
    let output = TempDir::new().expect("temporary output root");
    single_case(output.path());
    fs::write(
        workspace.path().join("Cargo.lock"),
        "[[package]]\nname = \"criterion\"\nversion = \"0.5.1\"\n",
    )
    .expect("the workspace lockfile must be written");
    fs::write(workspace.path().join("marker.txt"), "workspace")
        .expect("the workspace marker must be written");
    fs::write(output.path().join("marker.txt"), "output")
        .expect("the output marker must be written");
    let runner = FakeRunner::succeeding("tool 1.0");
    let mut env = mockable::MockEnv::new();
    env.expect_path_buf().returning(|_| None);
    env.expect_string()
        .returning(|key| (key == "HOME").then(|| "/nonexistent-cargo-home".to_owned()));
    let arguments = vec!["--noplot".to_owned()];
    let environment = std::collections::BTreeMap::new();
    let workspace_before =
        snapshot_tree(workspace.path()).expect("the workspace snapshot must succeed");
    let output_before = snapshot_tree(output.path()).expect("the output snapshot must succeed");

    let manifest = inventory_with_runner(
        &InventoryRequest {
            workspace: workspace.path(),
            bench: "baseline",
            baseline: "ci-reference",
            revision: "abc",
            output_root: output.path(),
            fresh_since: None,
            bench_arguments: &arguments,
            environment: &environment,
        },
        &env,
        &runner,
    )
    .expect("inventory must succeed");

    assert_eq!(manifest.cases.len(), 1);
    assert_eq!(
        snapshot_tree(workspace.path()).expect("the workspace snapshot must succeed"),
        workspace_before
    );
    assert_eq!(
        snapshot_tree(output.path()).expect("the output snapshot must succeed"),
        output_before
    );
    let calls = runner.calls();
    assert_eq!(calls.len(), 2, "only the two version commands may run");
    let cargo = calls.first().expect("the cargo call must be recorded");
    assert_eq!(cargo.program, "cargo");
    assert_eq!(cargo.arguments, ["--version"]);
    let rustc = calls.get(1).expect("the rustc call must be recorded");
    assert_eq!(rustc.program, "rustc");
    assert_eq!(rustc.arguments, ["-Vv"]);
}
