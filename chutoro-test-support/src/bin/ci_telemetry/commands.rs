//! Dispatch the collector's subcommands.
//!
//! Each command validates its own option set, reads bounded inputs through
//! [`crate::io`], calls the pure telemetry module, and writes stable output.
//! Path identity lives in [`crate::path`], rendering in
//! [`crate::presentation`], and the "now" seam in [`crate::clock`]; this file
//! only orchestrates them.
//!
//! Exit codes are coarse: zero for a successful query and one for every
//! failure, including a health verdict the caller asked to enforce. `missing`
//! also exits one when it lists a lane, so code one alone does not distinguish
//! a listed lane, an unhealthy run, or a read failure; the printed rows and
//! the health JSON carry that distinction. Only a usage error exits two.

use std::io::Write as _;
use std::path::Path;

use chutoro_test_support::ci::ci_telemetry::health::Health;
use chutoro_test_support::ci::ci_telemetry::inventory::Inventory;
use chutoro_test_support::ci::ci_telemetry::normalize::normalize;
use chutoro_test_support::ci::ci_telemetry::observation::Observation;
use chutoro_test_support::ci::ci_telemetry::rest::{Run, parse_jobs_pages};
use chutoro_test_support::ci::ci_telemetry::series::{SeriesFilter, parse_window, select};
use chutoro_test_support::ci::ci_telemetry::time::parse_rfc3339_utc;
use mockable::Env;

use crate::args::{Args, Command, OptionName};
use crate::clock::Clock;
use crate::error::CliError;
use crate::io::{
    MAX_INVENTORY_BYTES, MAX_JOBS_BYTES, MAX_RUN_BYTES, append_github_output, read_artefacts,
    read_observations, read_series, read_text, write_text,
};
use crate::path::same_destination;
use crate::presentation::{health_markdown, missing_text, series_text};

/// Dispatch one parsed invocation.
///
/// # Errors
///
/// Returns [`CliError`] when an input is unreadable or invalid, an output
/// cannot be written, or the join itself fails.
pub fn run(args: &Args, env: &dyn Env, clock: &dyn Clock) -> Result<u8, CliError> {
    match args.command {
        Command::Normalize => normalize_command(args, env),
        Command::Health => health_command(args),
        Command::HealthWrite => health_write_command(args),
        Command::Missing => missing_command(args),
        Command::Series => {
            write_stdout(&series_command(args, clock)?)?;
            Ok(0)
        }
    }
}

/// Join one run's REST data with its lane artefacts.
fn normalize_command(args: &Args, env: &dyn Env) -> Result<u8, CliError> {
    args.only(&[
        OptionName::Lanes,
        OptionName::Run,
        OptionName::Jobs,
        OptionName::Artifacts,
        OptionName::Output,
        OptionName::Health,
    ])?;
    // Resolve every required option before any read or write, so a missing
    // option cannot leave an existing output file overwritten.
    let lanes = args.require(OptionName::Lanes)?;
    let run_path = args.require(OptionName::Run)?;
    let jobs_path = args.require(OptionName::Jobs)?;
    let artifacts_path = args.require(OptionName::Artifacts)?;
    let output = args.require(OptionName::Output)?;
    let health_path = args.require(OptionName::Health)?;
    if same_destination(output, health_path)? {
        // The health summary is written after the observations, so a shared
        // destination would silently replace the requested record file.
        return Err(CliError::Usage(
            "the --output and --health paths must differ",
        ));
    }

    let inventory = Inventory::parse(&read_text(Path::new(lanes), MAX_INVENTORY_BYTES)?)?;
    let run = Run::parse(&read_text(Path::new(run_path), MAX_RUN_BYTES)?)?;
    let jobs = parse_jobs_pages(&read_text(Path::new(jobs_path), MAX_JOBS_BYTES)?)?;
    let artefacts = read_artefacts(Path::new(artifacts_path))?;
    let normalized = normalize(&inventory, &run, &jobs, &artefacts)?;
    write_text(Path::new(output), &records_text(&normalized.observations)?)?;
    let health = normalized.health();
    write_text(
        Path::new(health_path),
        &serde_json::to_string_pretty(&health)?,
    )?;
    append_github_output(
        env,
        &[
            ("run_id", normalized.run.id.to_string()),
            ("run_attempt", normalized.run.run_attempt.to_string()),
            ("expected", health.expected.to_string()),
            ("recorded", health.recorded.to_string()),
            ("missing", health.missing.to_string()),
            ("invalid", health.invalid.to_string()),
            ("health_ok", health.ok.to_string()),
        ],
    )?;
    write_stdout(&health_markdown(&health))?;
    Ok(0)
}

/// Summarize health from published observations without writing a file.
fn health_command(args: &Args) -> Result<u8, CliError> {
    args.only(&[OptionName::Records, OptionName::FailOnMissing])?;
    let observations = read_observations(Path::new(args.require(OptionName::Records)?))?;
    // `from_observations` takes the identity from the first observation and
    // only reads its run argument when the slice is empty.
    let health = Health::from_observations(None, &observations);
    write_stdout(&health_markdown(&health))?;
    if args.flag(OptionName::FailOnMissing) && !health.ok {
        return Ok(1);
    }
    Ok(0)
}

/// Write a health summary for published observations.
fn health_write_command(args: &Args) -> Result<u8, CliError> {
    args.only(&[
        OptionName::Records,
        OptionName::Output,
        OptionName::FailOnMissing,
    ])?;
    let records = args.require(OptionName::Records)?;
    let output = args.require(OptionName::Output)?;
    if same_destination(records, output)? {
        // The summary is written after the records are read, so a shared
        // destination would replace the JSONL evidence with the summary.
        return Err(CliError::Usage(
            "the --records and --output paths must differ",
        ));
    }
    let observations = read_observations(Path::new(records))?;
    let health = Health::from_observations(None, &observations);
    write_text(Path::new(output), &serde_json::to_string_pretty(&health)?)?;
    write_stdout(&health_markdown(&health))?;
    if args.flag(OptionName::FailOnMissing) && !health.ok {
        return Ok(1);
    }
    Ok(0)
}

/// List started lanes whose record is absent or invalid.
fn missing_command(args: &Args) -> Result<u8, CliError> {
    args.only(&[OptionName::Records])?;
    let observations = read_observations(Path::new(args.require(OptionName::Records)?))?;
    let text = missing_text(&observations);
    let missing = !text.is_empty();
    write_stdout(&text)?;
    Ok(u8::from(missing))
}

/// Render the placement series for one window.
///
/// `--now` fixes the window for a reproducible query; without it the injected
/// [`Clock`] supplies the current instant.
fn series_command(args: &Args, clock: &dyn Clock) -> Result<String, CliError> {
    args.only(&[
        OptionName::Dir,
        OptionName::Window,
        OptionName::Workflow,
        OptionName::Job,
        OptionName::Now,
    ])?;
    let observations = read_series(Path::new(args.require(OptionName::Dir)?))?;
    let filter = SeriesFilter {
        workflow: args.option(OptionName::Workflow).map(str::to_owned),
        job: args.option(OptionName::Job).map(str::to_owned),
        now_epoch: match args.option(OptionName::Now) {
            Some(value) => {
                parse_rfc3339_utc(value).ok_or(CliError::Input("the --now timestamp is invalid"))?
            }
            None => clock.now_epoch()?,
        },
        window_seconds: parse_window(args.option(OptionName::Window).unwrap_or("7d"))?,
    };
    let selected = select(&observations, &filter)?;
    Ok(series_text(&selected))
}

/// Render observations as JSON Lines with a trailing newline.
fn records_text(observations: &[Observation]) -> Result<String, CliError> {
    let mut text = String::new();
    for observation in observations {
        text.push_str(&serde_json::to_string(observation)?);
        text.push('\n');
    }
    Ok(text)
}

/// Write one query result to standard output.
fn write_stdout(text: &str) -> Result<(), CliError> {
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(text.as_bytes())
        .map_err(|error| CliError::Write {
            path: "stdout".to_owned(),
            source: error,
        })
}

#[cfg(test)]
mod tests {
    //! Tests for the clock seam in the series query.

    use std::ffi::OsString;

    use chutoro_test_support::ci::ci_telemetry::observation::{LaneIdentity, Observation};
    use chutoro_test_support::ci::ci_telemetry::rest::Run;
    use chutoro_test_support::ci::ci_telemetry::schema::{Event, RecordState};

    use super::*;

    /// A clock that always reports one fixed instant.
    struct FixedClock(i64);

    impl Clock for FixedClock {
        fn now_epoch(&self) -> Result<i64, CliError> {
            Ok(self.0)
        }
    }

    fn args(items: &[&str]) -> Args {
        Args::parse(items.iter().map(OsString::from)).expect("arguments must parse")
    }

    /// Write one published observation whose run was created at noon.
    fn published_observation(directory: &Path) {
        let run = Run {
            id: 7,
            name: "CI".to_owned(),
            event: "pull_request".to_owned(),
            run_attempt: 1,
            created_at: "2026-12-03T12:00:00Z".to_owned(),
            status: "completed".to_owned(),
            conclusion: Some("success".to_owned()),
        };
        let mut observation = Observation::empty(
            LaneIdentity {
                workflow: "ci.yml",
                workflow_name: "CI",
                job: "build-test",
                matrix_axis: "none",
                matrix_value: "none",
            },
            &run,
            Event::PullRequest,
        );
        observation.state = RecordState::CompletedWithRecord;
        let line = serde_json::to_string(&observation).expect("observation must serialize");
        let runs = directory.join("runs/7");
        std::fs::create_dir_all(&runs).expect("series directory");
        std::fs::write(runs.join("1.jsonl"), format!("{line}\n")).expect("series record");
    }

    fn clock_epoch(instant: &str) -> i64 {
        parse_rfc3339_utc(instant).expect("test instant must parse")
    }

    #[test]
    fn series_uses_the_injected_clock_when_now_is_absent() {
        let directory = tempfile::tempdir().expect("temporary directory");
        published_observation(directory.path());
        let dir = directory.path().to_string_lossy().into_owned();
        let inside = args(&["series", "--dir", &dir, "--window", "1h"]);
        let text = series_command(&inside, &FixedClock(clock_epoch("2026-12-03T12:30:00Z")))
            .expect("series must run");
        assert_eq!(text.lines().count(), 2, "the row is inside the window");

        let outside = args(&["series", "--dir", &dir, "--window", "1h"]);
        let outside_text =
            series_command(&outside, &FixedClock(clock_epoch("2026-12-03T14:00:00Z")))
                .expect("series must run");
        assert_eq!(
            outside_text.lines().count(),
            1,
            "the row is outside the window"
        );
    }

    #[test]
    fn an_explicit_now_overrides_the_injected_clock() {
        let directory = tempfile::tempdir().expect("temporary directory");
        published_observation(directory.path());
        let dir = directory.path().to_string_lossy().into_owned();
        let query = args(&[
            "series",
            "--dir",
            &dir,
            "--window",
            "1h",
            "--now",
            "2026-12-03T12:30:00Z",
        ]);
        let text = series_command(&query, &FixedClock(clock_epoch("2026-12-03T14:00:00Z")))
            .expect("series must run");
        assert_eq!(text.lines().count(), 2, "--now must win over the clock");
    }
}
