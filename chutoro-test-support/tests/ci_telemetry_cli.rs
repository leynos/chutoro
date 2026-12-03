//! End-to-end tests for the `ci_telemetry` collector binary.
//!
//! The fixtures are the same shapes the workflow supplies: the repository
//! inventory, one REST run, one jobs page, and a lane artefact directory. The
//! tests exercise the published outputs and the exit codes the collector
//! depends on, without a network or a GitHub runner.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use rstest::rstest;
use tempfile::TempDir;

/// The binary under test.
const BIN: &str = env!("CARGO_BIN_EXE_ci_telemetry");

/// The repository inventory, unmodified.
const LANES: &str = include_str!("../../tools/ci-telemetry/lanes.toml");

/// One completed CI run.
const RUN: &str = r#"{"id":7,"name":"CI","event":"pull_request","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z","status":"completed","conclusion":"success"}"#;

/// The build-test job for that run.
const JOBS: &str = r#"{"jobs":[{"id":2,"name":"build-test","status":"completed",
"conclusion":"success","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z",
"started_at":"2026-12-03T12:00:10Z",
"completed_at":"2026-12-03T12:01:10Z",
"labels":["self-hosted","ubicloud-standard-4"]}]}"#;

/// A complete build-test lane record.
const RECORD: &str = "schema_version=1\nworkflow=ci.yml\njob=build-test\n\
matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
event_arm=pull-request\nrunner_class=paid\nrunner_environment=self-hosted\n\
run_id=7\nrun_attempt=1\ncache_kind=sccache\ncache_restore=exact-hit\n\
cache_reset=success\nsccache_status=ok\n\
disk_start_total_bytes=100\ndisk_start_available_bytes=80\n\
disk_end_total_bytes=100\ndisk_end_available_bytes=40\n";

/// The sccache payload the record claims.
const SCCACHE: &str = r#"{"stats":{"compile_requests":10,
"cache_hits":{"counts":{"Rust":5}},"cache_misses":{"counts":{"Rust":5}}},
"cache_size":1024,"max_cache_size":2048}"#;

/// Run the binary with the supplied arguments and environment.
fn run_binary(arguments: &[&str], environment: &[(&str, &str)]) -> io::Result<Output> {
    Command::new(BIN)
        .args(arguments)
        // The test runner exports GITHUB_OUTPUT for its own workflow step. A
        // child must not inherit it: a normalize test would append to the
        // real step output file, and concurrent tests would corrupt it. The
        // one test that needs the file passes it through `environment`.
        .env_remove("GITHUB_OUTPUT")
        .envs(environment.iter().copied())
        .output()
}

/// A temporary workspace holding one run's inputs and outputs.
struct Fixture {
    /// Directory that owns the fixture files.
    directory: TempDir,
}

impl Fixture {
    /// Create a workspace with the repository inventory and one run.
    fn new() -> io::Result<Self> {
        let fixture = Self {
            directory: TempDir::new()?,
        };
        fixture.write("lanes.toml", LANES)?;
        fixture.write("run.json", RUN)?;
        fixture.write("jobs.jsonl", JOBS)?;
        Ok(fixture)
    }

    /// Return a path inside the workspace.
    fn path(&self, name: impl AsRef<Path>) -> PathBuf {
        self.directory.path().join(name)
    }

    /// Return a path as text; temporary directories are always UTF-8 here.
    fn path_text(&self, name: impl AsRef<Path>) -> String {
        self.path(name).to_string_lossy().into_owned()
    }

    /// Write one file, creating its parent directory.
    fn write(&self, name: impl AsRef<Path>, content: &str) -> io::Result<PathBuf> {
        let path = self.path(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content)?;
        Ok(path)
    }

    /// Read one output file.
    fn read(&self, name: impl AsRef<Path>) -> io::Result<String> {
        fs::read_to_string(self.path(name))
    }

    /// Add the build-test artefact with a supplied record.
    fn add_record(&self, record: &str) -> io::Result<()> {
        self.write("artifacts/ci-telemetry-build-test-1/record.kv", record)?;
        self.write("artifacts/ci-telemetry-build-test-1/sccache.json", SCCACHE)?;
        Ok(())
    }

    /// Run `normalize` with the fixture paths.
    fn normalize(&self, environment: &[(&str, &str)]) -> io::Result<Output> {
        run_binary(
            &[
                "normalize",
                "--lanes",
                &self.path_text("lanes.toml"),
                "--run",
                &self.path_text("run.json"),
                "--jobs",
                &self.path_text("jobs.jsonl"),
                "--artifacts",
                &self.path_text("artifacts"),
                "--output",
                &self.path_text("records.jsonl"),
                "--health",
                &self.path_text("health.json"),
            ],
            environment,
        )
    }

    /// Run `missing` against the normalized records.
    fn missing(&self) -> io::Result<Output> {
        run_binary(
            &["missing", "--records", &self.path_text("records.jsonl")],
            &[],
        )
    }

    /// Run `health` against the normalized records.
    fn health(&self, enforce: bool) -> io::Result<Output> {
        let records = self.path_text("records.jsonl");
        let mut arguments: Vec<&str> = vec!["health", "--records", &records];
        if enforce {
            arguments.push("--fail-on-missing");
        }
        run_binary(&arguments, &[])
    }

    /// Publish the normalized records under a series root.
    fn publish_series(&self, run_id: u64, attempt: u32) -> io::Result<PathBuf> {
        let records = self.read("records.jsonl")?;
        self.write(format!("series/runs/{run_id}/{attempt}.jsonl"), &records)?;
        Ok(self.path("series"))
    }
}

/// Return the exit code of a completed process, or `-1` if it was signalled.
fn code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

/// Return standard output as text.
fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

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
        17,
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

#[test]
fn a_stale_attempt_is_invalid() {
    let fixture = Fixture::new().expect("fixture");
    fixture
        .add_record(&RECORD.replace("run_attempt=1", "run_attempt=2"))
        .expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    assert!(
        fixture
            .read("records.jsonl")
            .expect("records")
            .contains("\"state\":\"record-invalid\"")
    );
}

#[test]
fn a_record_for_another_lane_is_ignored() {
    let fixture = Fixture::new().expect("fixture");
    fixture
        .add_record(&RECORD.replace("job=build-test", "job=verus-proofs"))
        .expect("record");
    assert_eq!(code(&fixture.normalize(&[]).expect("normalize")), 0);
    assert!(
        fixture
            .read("records.jsonl")
            .expect("records")
            .contains("\"state\":\"completed-without-record\"")
    );
}
