//! End-to-end tests for the collector's health queries and writers.
//!
//! The read-only query and the explicit writer share the output-destination
//! guard with `normalize`. These tests exercise the exit codes and alias
//! checks the collector scripts depend on.

#[path = "ci_telemetry_cli_support/support.rs"]
mod support;

use rstest::rstest;
use support::*;

#[test]
fn health_refuses_to_write_an_output() {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let output_path = fixture.path_text("health-from-health.json");
    let output = run_binary(
        &[
            "health",
            "--records",
            &fixture.path_text("records.jsonl"),
            "--output",
            &output_path,
        ],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 2);
    assert!(
        !fixture.path("health-from-health.json").exists(),
        "the read-only health query must not write a file"
    );
}

#[test]
fn a_read_failure_and_an_unhealthy_run_both_exit_one() {
    let fixture = Fixture::new().expect("fixture");
    let absent = run_binary(
        &["health", "--records", &fixture.path_text("absent.jsonl")],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&absent), 1);
    assert!(String::from_utf8_lossy(&absent.stderr).contains("cannot read"));

    // No record was uploaded, so the started lane is missing and enforced.
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let unhealthy = fixture.health(true).expect("health");
    assert_eq!(code(&unhealthy), 1);
    assert!(
        String::from_utf8_lossy(&unhealthy.stderr).is_empty(),
        "an unhealthy verdict is not a read failure"
    );
}

#[test]
fn missing_reports_an_unreadable_records_file() {
    let fixture = Fixture::new().expect("fixture");
    let output = run_binary(
        &["missing", "--records", &fixture.path_text("absent.jsonl")],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 1);
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot read"));
}

#[test]
fn health_write_persists_the_summary() {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let output = run_binary(
        &[
            "health-write",
            "--records",
            &fixture.path_text("records.jsonl"),
            "--output",
            &fixture.path_text("health-write.json"),
        ],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 0);
    let text = fixture.read("health-write.json").expect("health summary");
    assert!(text.contains("\"recorded\": 1"));
}

/// How a `health-write` output alias names the records file.
#[derive(Clone, Copy)]
enum RecordsAlias {
    /// The same path.
    Identical,
    /// A symlink to the records file.
    Symlink,
    /// A hard link to the records file.
    HardLink,
}

/// One `health-write` destination case.
struct HealthAlias {
    /// The `--output` value, relative to the fixture.
    output: &'static str,
    /// How `output` names the records file.
    alias: RecordsAlias,
}

#[rstest]
#[case::identical(HealthAlias {
    output: "records.jsonl",
    alias: RecordsAlias::Identical,
})]
#[case::symlink(HealthAlias {
    output: "records-link.jsonl",
    alias: RecordsAlias::Symlink,
})]
#[case::hard_link(HealthAlias {
    output: "records-hard.jsonl",
    alias: RecordsAlias::HardLink,
})]
fn health_write_refuses_to_replace_the_records(#[case] alias: HealthAlias) {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    #[cfg(unix)]
    match alias.alias {
        RecordsAlias::Identical => {}
        RecordsAlias::Symlink => {
            std::os::unix::fs::symlink(fixture.path("records.jsonl"), fixture.path(alias.output))
                .expect("symlink");
        }
        RecordsAlias::HardLink => {
            std::fs::hard_link(fixture.path("records.jsonl"), fixture.path(alias.output))
                .expect("hard link");
        }
    }
    #[cfg(not(unix))]
    if !matches!(alias.alias, RecordsAlias::Identical) {
        return;
    }
    let before = fixture.read("records.jsonl").expect("records");
    let output = run_binary(
        &[
            "health-write",
            "--records",
            &fixture.path_text("records.jsonl"),
            "--output",
            &fixture.path_text(alias.output),
        ],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 2);
    assert_eq!(
        fixture.read("records.jsonl").expect("records"),
        before,
        "a rejected invocation must leave the records untouched"
    );
}
