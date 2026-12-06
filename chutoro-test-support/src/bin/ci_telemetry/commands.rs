//! The four subcommands: normalize, health, missing, and series.
//!
//! Each command reads bounded inputs through [`crate::io`], calls the pure
//! telemetry module, and writes stable output. Exit codes are the command's
//! only verdict: zero for a successful query, one for a health failure the
//! caller asked to enforce. `missing` also exits one when it lists a lane;
//! that code is shared with data errors, so a caller that must distinguish a
//! list from a read failure uses `health --fail-on-missing` instead.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use chutoro_test_support::ci::ci_telemetry::health::Health;
use chutoro_test_support::ci::ci_telemetry::inventory::Inventory;
use chutoro_test_support::ci::ci_telemetry::normalize::normalize;
use chutoro_test_support::ci::ci_telemetry::observation::Observation;
use chutoro_test_support::ci::ci_telemetry::rest::{Run, parse_jobs_pages};
use chutoro_test_support::ci::ci_telemetry::schema::RecordState;
use chutoro_test_support::ci::ci_telemetry::series::{SeriesFilter, parse_window, select};
use chutoro_test_support::ci::ci_telemetry::time::parse_rfc3339_utc;
use mockable::Env;

use crate::args::{Args, Command, OptionName};
use crate::error::CliError;
use crate::io::{
    MAX_INVENTORY_BYTES, MAX_JOBS_BYTES, MAX_RUN_BYTES, append_github_output, read_artefacts,
    read_observations, read_series, read_text, write_text,
};

/// The series table header, kept stable for downstream readers.
const SERIES_HEADER: &str = "workflow\tjob\tmatrix\trun_id\tattempt\tstate\tevent\t\
event_arm\trunner_class\trequested_shape\tqueue_wait_seconds\tduration_seconds\t\
conclusion\tcache_restore\tsccache_compile_requests\tsccache_cache_hits\t\
sccache_cache_misses\tsccache_hit_rate\tdisk";

/// The paid runner shapes this repository requests.
const PAID_SHAPES: [&str; 2] = ["ubicloud-standard-2", "ubicloud-standard-4"];

/// The labels GitHub attaches to its own hosted runners.
const GITHUB_SHAPES: [&str; 5] = [
    "ubuntu-latest",
    "ubuntu-24.04",
    "ubuntu-22.04",
    "windows-latest",
    "macos-latest",
];

/// Return the bounded runner shape the REST labels requested.
fn requested_shape(labels: &[String]) -> &str {
    if let Some(shape) = labels
        .iter()
        .find(|label| PAID_SHAPES.contains(&label.as_str()))
    {
        return shape;
    }
    if labels.iter().any(|label| label == "self-hosted") {
        return "self-hosted";
    }
    if labels
        .iter()
        .any(|label| GITHUB_SHAPES.contains(&label.as_str()))
    {
        return "github-hosted";
    }
    "unknown"
}

/// Dispatch one parsed invocation.
///
/// # Errors
///
/// Returns [`CliError`] when an input is unreadable or invalid, an output
/// cannot be written, or the join itself fails.
pub fn run(args: &Args, env: &dyn Env) -> Result<u8, CliError> {
    match args.command {
        Command::Normalize => normalize_command(args, env),
        Command::Health => health_command(args),
        Command::Missing => missing_command(args),
        Command::Series => series_command(args),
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
    write_stdout(&health.markdown())?;
    Ok(0)
}

/// Summarize health from published observations.
fn health_command(args: &Args) -> Result<u8, CliError> {
    args.only(&[
        OptionName::Records,
        OptionName::Output,
        OptionName::FailOnMissing,
    ])?;
    let observations = read_observations(Path::new(args.require(OptionName::Records)?))?;
    // `from_observations` takes the identity from the first observation and
    // only reads its run argument when the slice is empty.
    let health = Health::from_observations(None, &observations);
    if let Some(output) = args.option(OptionName::Output) {
        write_text(Path::new(output), &serde_json::to_string_pretty(&health)?)?;
    }
    write_stdout(&health.markdown())?;
    if args.flag(OptionName::FailOnMissing) && !health.ok {
        return Ok(1);
    }
    Ok(0)
}

/// List started lanes whose record is absent or invalid.
fn missing_command(args: &Args) -> Result<u8, CliError> {
    args.only(&[OptionName::Records])?;
    let observations = read_observations(Path::new(args.require(OptionName::Records)?))?;
    let mut text = String::new();
    for observation in &observations {
        if matches!(
            observation.state,
            RecordState::CompletedWithoutRecord | RecordState::RecordInvalid
        ) {
            writeln!(
                text,
                "{}\t{}\t{}\t{}",
                cell(&observation.workflow),
                cell(&observation.job),
                cell(&observation.matrix_value),
                observation.state.as_str()
            )
            .unwrap_or(());
        }
    }
    let missing = !text.is_empty();
    write_stdout(&text)?;
    Ok(u8::from(missing))
}

/// Print the placement series for one window.
fn series_command(args: &Args) -> Result<u8, CliError> {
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
            None => now_epoch()?,
        },
        window_seconds: parse_window(args.option(OptionName::Window).unwrap_or("7d"))?,
    };
    let selected = select(&observations, &filter)?;
    write_stdout(&series_text(&selected))?;
    Ok(0)
}

/// Render the selected observations as TSV.
fn series_text(observations: &[&Observation]) -> String {
    let mut text = String::new();
    text.push_str(SERIES_HEADER);
    text.push('\n');
    for observation in observations {
        let cache_evidence = observation.cache.as_ref();
        let counters = cache_evidence.and_then(|evidence| evidence.sccache.as_ref());
        writeln!(
            text,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            cell(&observation.workflow),
            cell(&observation.job),
            cell(&observation.matrix_value),
            observation.run_id,
            observation.run_attempt,
            observation.state.as_str(),
            observation.event.as_str(),
            observation.event_arm.map_or("-", |arm| arm.as_str()),
            observation.runner_class.map_or("-", |class| class.as_str()),
            cell(requested_shape(&observation.requested_labels)),
            option_text(observation.queue_wait_seconds),
            option_text(observation.duration_seconds),
            cell(&observation.conclusion),
            cache_evidence.map_or("-", |evidence| evidence.restore.as_str()),
            option_text(counters.map(|entry| entry.compile_requests)),
            option_text(counters.map(|entry| entry.cache_hits)),
            option_text(counters.map(|entry| entry.cache_misses)),
            counters
                .and_then(|entry| entry.hit_rate)
                .map_or_else(|| "-".to_owned(), |rate| format!("{rate:.3}")),
            disk_text(observation),
        )
        .unwrap_or(());
    }
    text
}

/// Return whether two output paths name the same filesystem destination.
///
/// Existing files are compared after resolving symlinks. Paths that do not
/// exist yet are made absolute and lexically normalised, so `results.jsonl`
/// and `nested/../results.jsonl` compare equal.
fn same_destination(left: &str, right: &str) -> Result<bool, CliError> {
    let left_path = Path::new(left);
    let right_path = Path::new(right);
    if let (Ok(left_canon), Ok(right_canon)) = (
        std::fs::canonicalize(left_path),
        std::fs::canonicalize(right_path),
    ) {
        return Ok(left_canon == right_canon);
    }
    Ok(resolve_destination(left_path)? == resolve_destination(right_path)?)
}

/// Resolve one path as far as the filesystem allows.
///
/// The deepest existing ancestor is canonicalized, which resolves any parent
/// symlink, and the remaining components are appended lexically. A file that
/// does not exist yet is therefore still compared by its real destination.
fn resolve_destination(path: &Path) -> Result<PathBuf, CliError> {
    let absolute =
        std::path::absolute(path).map_err(|_| CliError::Input("an output path is invalid"))?;
    let normalised = lexical_normalised(&absolute);
    let mut existing = normalised.as_path();
    let mut remainder = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Ok(normalised);
        };
        remainder.push(name.to_owned());
        let Some(parent) = existing.parent() else {
            return Ok(normalised);
        };
        existing = parent;
    }
    let mut resolved = std::fs::canonicalize(existing)
        .map_err(|_| CliError::Input("an output path is invalid"))?;
    for name in remainder.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

/// Remove `.` and `..` components from an absolute path.
fn lexical_normalised(absolute: &Path) -> PathBuf {
    let mut normalised = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalised.pop();
            }
            other => normalised.push(other.as_os_str()),
        }
    }
    normalised
}

/// Render one TSV cell, replacing delimiters so a hostile published value
/// cannot forge another column or row.
fn cell(value: &str) -> String {
    value.replace(['\t', '\n', '\r'], " ")
}

/// Render an optional whole number.
fn option_text(value: Option<u64>) -> String {
    value.map_or_else(|| "-".to_owned(), |number| number.to_string())
}

/// Render the disk checkpoints as one field.
fn disk_text(observation: &Observation) -> String {
    if observation.disk.is_empty() {
        return "-".to_owned();
    }
    observation
        .disk
        .iter()
        .map(|(label, reading)| {
            format!(
                "{}:{}/{}",
                cell(label),
                reading.available_bytes,
                reading.total_bytes
            )
        })
        .collect::<Vec<_>>()
        .join(";")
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

/// Return the current time as seconds since the epoch.
fn now_epoch() -> Result<i64, CliError> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CliError::Input("the system clock is before the epoch"))?;
    i64::try_from(elapsed.as_secs())
        .map_err(|_| CliError::Input("the system clock is out of range"))
}
