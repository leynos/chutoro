//! Tests for the bounded filesystem boundary.

use std::env::VarError;
use std::fs;

use mockable::MockEnv;
use tempfile::tempdir;

use super::series::{
    MAX_SERIES_BYTES, MAX_SERIES_ENTRIES, MAX_SERIES_OBSERVATIONS, add_budget, collect_jsonl,
};
use super::*;

#[test]
fn a_file_over_its_bound_is_rejected() {
    let directory = tempdir().expect("temp dir");
    let path = directory.path().join("input.txt");
    fs::write(&path, "x".repeat(16)).expect("write");
    assert!(matches!(
        read_text(&path, 8),
        Err(CliError::Input("the input file exceeds its bound"))
    ));
}

#[test]
fn a_prefix_keeps_one_byte_beyond_the_bound() {
    let directory = tempdir().expect("temp dir");
    let path = directory.path().join("record.kv");
    fs::write(&path, "schema_version=1\n").expect("write");
    assert_eq!(read_prefix(&path, 8).expect("prefix"), "schema_ve");
}

#[cfg(unix)]
#[test]
fn a_symlink_is_not_read_as_a_telemetry_file() {
    let directory = tempdir().expect("temp dir");
    let target = directory.path().join("target.txt");
    fs::write(&target, "secret").expect("write");
    let link = directory.path().join("link.kv");
    std::os::unix::fs::symlink(&target, &link).expect("symlink");
    assert!(read_prefix(&link, 64).is_err());
}

#[test]
fn artefacts_are_read_from_subdirectories() {
    let directory = tempdir().expect("temp dir");
    let lane = directory.path().join("ci-telemetry-build-test-1");
    fs::create_dir(&lane).expect("dir");
    fs::write(lane.join("record.kv"), "record").expect("write");
    fs::write(lane.join("sccache.json"), "{}").expect("write");
    let artefacts = read_artefacts(directory.path()).expect("artefacts");
    assert_eq!(artefacts.len(), 1);
    assert_eq!(artefacts.first().map(|a| a.record.as_str()), Some("record"));
}

#[test]
fn hidden_directories_are_not_walked() {
    let directory = tempdir().expect("temp dir");
    fs::create_dir_all(directory.path().join(".git/objects/pack")).expect("git tree");
    let series = read_series(directory.path()).expect("series");
    assert_eq!(
        series,
        Vec::<chutoro_test_support::ci::ci_telemetry::observation::Observation>::new()
    );
}

#[test]
fn the_artefact_walk_rejects_an_exhausted_entry_budget() {
    let directory = tempdir().expect("temp dir");
    fs::write(directory.path().join("stray.txt"), "x").expect("write");
    let mut visited = MAX_ARTEFACT_ENTRIES;
    let mut candidates = Vec::new();
    let error = collect_record_dirs(directory.path(), 0, &mut visited, &mut candidates)
        .expect_err("the entry budget must fail");
    assert!(error.to_string().contains("entry bound"));
}

#[test]
fn the_series_walk_rejects_an_exhausted_entry_budget() {
    let directory = tempdir().expect("temp dir");
    fs::write(directory.path().join("run.jsonl"), "{}\n").expect("write");
    let mut visited = MAX_SERIES_ENTRIES;
    let mut files = Vec::new();
    let error = collect_jsonl(directory.path(), 0, &mut visited, &mut files)
        .expect_err("the entry budget must fail");
    assert!(error.to_string().contains("entry bound"));
}

#[test]
fn the_series_budgets_are_enforced() {
    let mut bytes = MAX_SERIES_BYTES;
    assert!(add_budget(&mut bytes, 1, MAX_SERIES_BYTES, "byte bound").is_err());

    let mut observations = MAX_SERIES_OBSERVATIONS;
    assert!(
        add_budget(
            &mut observations,
            1,
            MAX_SERIES_OBSERVATIONS,
            "observation bound"
        )
        .is_err()
    );
}

#[test]
fn a_missing_artefact_directory_is_empty() {
    let directory = tempdir().expect("temp dir");
    let missing = directory.path().join("absent");
    assert_eq!(read_artefacts(&missing).expect("artefacts"), Vec::new());
}

/// Build a mock environment whose GitHub output file is `path`.
fn output_env(path: &Path) -> MockEnv {
    let mut env = MockEnv::new();
    let output = path.to_path_buf();
    env.expect_raw().returning(move |name| match name {
        "GITHUB_OUTPUT" => Ok(output.display().to_string()),
        _ => Err(VarError::NotPresent),
    });
    env
}

#[test]
fn github_output_is_appended_when_set() {
    let directory = tempdir().expect("temp dir");
    let path = directory.path().join("output");
    let env = output_env(&path);
    append_github_output(&env, &[("run_id", "7".to_owned())]).expect("append");
    assert_eq!(fs::read_to_string(path).expect("read"), "run_id=7\n");
}

#[test]
fn a_line_break_in_a_github_output_is_rejected() {
    let directory = tempdir().expect("temp dir");
    let path = directory.path().join("output");
    let env = output_env(&path);
    assert!(append_github_output(&env, &[("run_id", "7\n8".to_owned())]).is_err());
}
