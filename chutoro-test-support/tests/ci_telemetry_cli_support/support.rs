//! Fixture and command helpers for the `ci_telemetry` CLI tests.
//!
//! The fixtures are the same shapes the workflow supplies: the repository
//! inventory, one REST run, one jobs page, and a lane artefact directory. The
//! helpers keep the entrypoint focused on the assertions.

// Each CLI test binary includes this shared module but uses only the helpers
// its own assertions need, so the rest are intentionally unused in that crate.
#![allow(
    dead_code,
    reason = "each CLI test crate uses only the shared helpers it needs"
)]

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

/// The binary under test.
pub const BIN: &str = env!("CARGO_BIN_EXE_ci_telemetry");

/// The repository inventory, unmodified.
pub const LANES: &str = include_str!("../../../tools/ci-telemetry/lanes.toml");

/// One completed CI run.
pub const RUN: &str = r#"{"id":7,"name":"CI","event":"pull_request","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z","status":"completed","conclusion":"success"}"#;

/// The build-test job for that run.
pub const JOBS: &str = r#"{"jobs":[{"id":2,"name":"build-test","status":"completed",
"conclusion":"success","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z",
"started_at":"2026-12-03T12:00:10Z",
"completed_at":"2026-12-03T12:01:10Z",
"labels":["self-hosted","ubicloud-standard-4"]}]}"#;

/// A complete build-test lane record.
pub const RECORD: &str = "schema_version=1\nworkflow=ci.yml\njob=build-test\n\
matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
event_arm=pull-request\nrunner_class=paid\nrunner_environment=self-hosted\n\
run_id=7\nrun_attempt=1\ncache_kind=sccache\ncache_restore=exact-hit\n\
cache_reset=success\nsccache_status=ok\n\
disk_start_total_bytes=100\ndisk_start_available_bytes=80\n\
disk_end_total_bytes=100\ndisk_end_available_bytes=40\n";

/// The sccache payload the record claims.
pub const SCCACHE: &str = r#"{"stats":{"compile_requests":10,
"cache_hits":{"counts":{"Rust":5}},"cache_misses":{"counts":{"Rust":5}}},
"cache_size":1024,"max_cache_size":2048}"#;

/// Run the binary with the supplied arguments and environment.
pub fn run_binary(arguments: &[&str], environment: &[(&str, &str)]) -> io::Result<Output> {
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
pub struct Fixture {
    /// Directory that owns the fixture files.
    directory: TempDir,
}

impl Fixture {
    /// Create a workspace with the repository inventory and one run.
    pub fn new() -> io::Result<Self> {
        let fixture = Self {
            directory: TempDir::new()?,
        };
        fixture.write("lanes.toml", LANES)?;
        fixture.write("run.json", RUN)?;
        fixture.write("jobs.jsonl", JOBS)?;
        Ok(fixture)
    }

    /// Return a path inside the workspace.
    pub fn path(&self, name: impl AsRef<Path>) -> PathBuf {
        self.directory.path().join(name)
    }

    /// Return a path as text; temporary directories are always UTF-8 here.
    pub fn path_text(&self, name: impl AsRef<Path>) -> String {
        self.path(name).to_string_lossy().into_owned()
    }

    /// Write one file, creating its parent directory.
    pub fn write(&self, name: impl AsRef<Path>, content: &str) -> io::Result<PathBuf> {
        let path = self.path(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, content)?;
        Ok(path)
    }

    /// Read one output file.
    pub fn read(&self, name: impl AsRef<Path>) -> io::Result<String> {
        fs::read_to_string(self.path(name))
    }

    /// Add the build-test artefact with a supplied record.
    pub fn add_record(&self, record: &str) -> io::Result<()> {
        self.write("artifacts/ci-telemetry-build-test-1/record.kv", record)?;
        self.write("artifacts/ci-telemetry-build-test-1/sccache.json", SCCACHE)?;
        Ok(())
    }

    /// Run `normalize` with the fixture paths.
    pub fn normalize(&self, environment: &[(&str, &str)]) -> io::Result<Output> {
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
    pub fn missing(&self) -> io::Result<Output> {
        run_binary(
            &["missing", "--records", &self.path_text("records.jsonl")],
            &[],
        )
    }

    /// Run `health` against the normalized records.
    pub fn health(&self, enforce: bool) -> io::Result<Output> {
        let records = self.path_text("records.jsonl");
        let mut arguments: Vec<&str> = vec!["health", "--records", &records];
        if enforce {
            arguments.push("--fail-on-missing");
        }
        run_binary(&arguments, &[])
    }

    /// Publish the normalized records under a series root.
    pub fn publish_series(&self, run_id: u64, attempt: u32) -> io::Result<PathBuf> {
        let records = self.read("records.jsonl")?;
        self.write(format!("series/runs/{run_id}/{attempt}.jsonl"), &records)?;
        Ok(self.path("series"))
    }
}

/// Return the exit code of a completed process, or `-1` if it was signalled.
pub fn code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

/// Return standard output as text.
pub fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}
