//! End-to-end tests for the `ci_telemetry` collector binary.
//!
//! The fixtures are the same shapes the workflow supplies: the repository
//! inventory, one REST run, one jobs page, and a lane artefact directory. The
//! tests exercise the published outputs and the exit codes the collector
//! depends on, without a network or a GitHub runner.

#[path = "ci_telemetry_cli_support/support.rs"]
mod support;

use std::fs;

use rstest::rstest;
use support::*;

#[test]
fn normalize_writes_a_record_and_healthy_summary() {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    let output = fixture.normalize(&[]).expect("normalize");
    assert_eq!(
        code(&output),
        0,
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let records = fixture.read("records.jsonl").expect("records");
    assert!(records.contains("\"state\":\"completed-with-record\""));
    assert!(records.contains("\"queue_wait_seconds\":10"));
    assert!(records.contains("\"hit_rate\":0.5"));

    let health = fixture.read("health.json").expect("health");
    assert!(health.contains("\"ok\": true"));
    assert!(health.contains("\"recorded\": 1"));
    assert!(stdout(&output).contains("CI telemetry health"));
}

#[test]
fn normalize_marks_a_started_lane_without_a_record() {
    let fixture = Fixture::new().expect("fixture");
    let output = fixture.normalize(&[]).expect("normalize");
    assert_eq!(code(&output), 0);
    assert!(
        fixture
            .read("records.jsonl")
            .expect("records")
            .contains("\"state\":\"completed-without-record\"")
    );
    assert!(
        fixture
            .read("health.json")
            .expect("health")
            .contains("\"ok\": false")
    );
}

#[test]
fn health_fails_only_when_asked_to_enforce() {
    let fixture = Fixture::new().expect("fixture");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);

    let advisory = fixture.health(false).expect("health");
    assert_eq!(code(&advisory), 0);

    let enforced = fixture.health(true).expect("health");
    assert_eq!(code(&enforced), 1);
}

#[test]
fn missing_lists_an_invalid_record_and_fails() {
    let fixture = Fixture::new().expect("fixture");
    let invalid = RECORD.replace("event_arm=pull-request", "event_arm=scheduled");
    fixture.add_record(&invalid).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);

    let output = fixture.missing().expect("missing");
    assert_eq!(code(&output), 1);
    let text = stdout(&output);
    assert!(text.contains("build-test"));
    assert!(text.contains("record-invalid"));
}

/// One output-alias case: two spellings that must name one destination.
struct DestinationAlias {
    /// The `--output` value, relative to the fixture.
    output: &'static str,
    /// The `--health` value, relative to the fixture.
    health: &'static str,
    /// The path that must not be written.
    destination: &'static str,
    /// Directory the `alias` symlink points at, when the case needs one.
    symlink_target: Option<&'static str>,
}

#[rstest]
#[case::identical(DestinationAlias {
    output: "results.jsonl",
    health: "results.jsonl",
    destination: "results.jsonl",
    symlink_target: None,
})]
#[case::equivalent(DestinationAlias {
    output: "results.jsonl",
    health: "nested/../results.jsonl",
    destination: "results.jsonl",
    symlink_target: None,
})]
#[case::parent_symlink(DestinationAlias {
    output: "real/results.jsonl",
    health: "alias/results.jsonl",
    destination: "real/results.jsonl",
    symlink_target: Some("real"),
})]
#[case::symlink_before_parent_component(DestinationAlias {
    output: "alias/../results.jsonl",
    health: "real/results.jsonl",
    destination: "real/results.jsonl",
    symlink_target: Some("real/child"),
})]
fn normalize_refuses_a_shared_output_destination(#[case] alias: DestinationAlias) {
    let fixture = Fixture::new().expect("fixture");
    if let Some(target) = alias.symlink_target {
        #[cfg(unix)]
        {
            std::fs::create_dir_all(fixture.path(target)).expect("symlink target");
            std::os::unix::fs::symlink(fixture.path(target), fixture.path("alias"))
                .expect("symlink");
        }
        #[cfg(not(unix))]
        return;
    }
    let output_path = fixture.path_text(alias.output);
    let health_path = fixture.path_text(alias.health);
    let output = run_binary(
        &[
            "normalize",
            "--lanes",
            &fixture.path_text("lanes.toml"),
            "--run",
            &fixture.path_text("run.json"),
            "--jobs",
            &fixture.path_text("jobs.jsonl"),
            "--artifacts",
            &fixture.path_text("artifacts"),
            "--output",
            &output_path,
            "--health",
            &health_path,
        ],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 2);
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("must differ"),
        "a shared output destination must be a usage error"
    );
    assert!(
        !fixture.path(alias.destination).exists(),
        "a rejected invocation must not write either output"
    );
}

#[test]
fn a_usage_error_exits_two_and_prints_the_usage_line() {
    let output = run_binary(&["normalize"], &[]).expect("binary");
    assert_eq!(code(&output), 2);
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("ci_telemetry {normalize|health"),
        "a miswired workflow step needs the usage line"
    );
}

#[test]
fn an_option_value_that_looks_like_an_option_is_a_usage_error() {
    let output = run_binary(
        &[
            "health",
            "--records",
            "records.jsonl",
            "--output",
            "--fail-on-missing",
        ],
        &[],
    )
    .expect("binary");
    assert_eq!(code(&output), 2);
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("looks like an option"),
        "a dropped --fail-on-missing must be a usage error, not a silent success"
    );
}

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

#[test]
fn github_output_receives_the_run_identity() {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    let output_path = fixture.path_text("github-output");
    let output = fixture
        .normalize(&[("GITHUB_OUTPUT", &output_path)])
        .expect("normalize");
    assert_eq!(code(&output), 0);
    let text = fs::read_to_string(output_path).expect("output file");
    assert!(text.contains("run_id=7"));
    assert!(text.contains("run_attempt=1"));
    assert!(text.contains("health_ok=true"));
}

#[rstest]
#[case::inside_the_window("7d", "2026-12-03T13:00:00Z", 1)]
#[case::outside_the_window("1d", "2027-01-01T00:00:00Z", 0)]
fn series_selects_rows_inside_the_window(
    #[case] window: &str,
    #[case] now: &str,
    #[case] expected_rows: usize,
) {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let series = fixture.publish_series(7, 1).expect("series");
    let series_text = series.to_string_lossy().into_owned();
    let output = run_binary(
        &[
            "series",
            "--dir",
            &series_text,
            "--window",
            window,
            "--now",
            now,
        ],
        &[],
    )
    .expect("series");
    assert_eq!(
        code(&output),
        0,
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = stdout(&output);
    assert!(text.starts_with("workflow\tjob\tmatrix"));
    assert_eq!(text.lines().count(), expected_rows + 1);
    if expected_rows == 1 {
        assert!(text.contains("ci.yml\tbuild-test\tnone\t7\t1"));
        assert!(text.contains("\tpaid\tubicloud-standard-4\t"));
        assert!(text.contains("\t0.500\t"));
    }
}

#[test]
fn series_replaces_a_tab_in_a_published_field() {
    let fixture = Fixture::new().expect("fixture");
    fixture.add_record(RECORD).expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let records = fixture.read("records.jsonl").expect("records");
    let tampered = records.replace("\"job\":\"build-test\"", "\"job\":\"build-test\\tforged\"");
    fixture
        .write("series/runs/7/1.jsonl", &tampered)
        .expect("series record");
    let series = fixture.path("series");
    let series_text = series.to_string_lossy().into_owned();
    let output = run_binary(
        &[
            "series",
            "--dir",
            &series_text,
            "--window",
            "7d",
            "--now",
            "2026-12-03T13:00:00Z",
        ],
        &[],
    )
    .expect("series");
    assert_eq!(code(&output), 0);
    let text = stdout(&output);
    let row = text.lines().nth(1).expect("one data row");
    assert_eq!(
        row.matches('\t').count(),
        18,
        "the row must keep the header's column count"
    );
    assert!(
        row.contains("build-test forged"),
        "a tab in a published field must not forge another column"
    );
}

#[test]
fn missing_replaces_a_tab_in_an_identity_field() {
    let fixture = Fixture::new().expect("fixture");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    let records = fixture.read("records.jsonl").expect("records");
    let tampered = records.replace("\"job\":\"build-test\"", "\"job\":\"build-test\\tforged\"");
    fixture.write("records.jsonl", &tampered).expect("records");
    let output = fixture.missing().expect("missing");
    assert_eq!(code(&output), 1);
    let text = stdout(&output);
    assert_eq!(
        text.matches('\t').count(),
        3,
        "the row must keep the four fields"
    );
    assert!(
        text.contains("build-test forged"),
        "a tab in a published field must not forge another column"
    );
}

#[rstest]
#[case::stale_attempt("run_attempt=1", "run_attempt=2", "record-invalid")]
#[case::other_lane("job=build-test", "job=verus-proofs", "completed-without-record")]
fn a_record_that_disagrees_with_the_run_keeps_the_lane_visible(
    #[case] from: &str,
    #[case] to: &str,
    #[case] expected: &str,
) {
    let fixture = Fixture::new().expect("fixture");
    fixture
        .add_record(&RECORD.replace(from, to))
        .expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    assert!(
        fixture
            .read("records.jsonl")
            .expect("records")
            .contains(&format!("\"state\":\"{expected}\"")),
        "expected the {expected} state"
    );
}
