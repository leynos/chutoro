//! The binary's filesystem and environment boundary.
//!
//! Everything here treats an artefact as hostile: regular files only, bounded
//! reads, capped directory walks, and no execution. The pure telemetry module
//! receives strings and decides validity; this module never interprets them.

use std::env::VarError;
use std::ffi::OsStr;
use std::fs::OpenOptions;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

use chutoro_test_support::ci::ci_telemetry::normalize::Artefact;
use chutoro_test_support::ci::ci_telemetry::observation::Observation;
use chutoro_test_support::ci::ci_telemetry::schema::{
    MAX_ARTEFACTS, MAX_RECORD_BYTES, MAX_SCCACHE_BYTES, SCHEMA_VERSION,
};
use mockable::Env;

use crate::error::{CliError, read_error, write_error};

/// Largest lane inventory accepted.
pub const MAX_INVENTORY_BYTES: usize = 64 * 1024;

/// Largest REST run payload accepted.
pub const MAX_RUN_BYTES: usize = 256 * 1024;

/// Largest set of REST job pages accepted.
pub const MAX_JOBS_BYTES: usize = 4 * 1024 * 1024;

/// Largest published observations file accepted.
pub const MAX_OBSERVATIONS_BYTES: usize = 8 * 1024 * 1024;

/// Largest number of published observation lines accepted.
pub const MAX_OBSERVATION_LINES: usize = 4096;

/// Largest number of series files read for one query.
///
/// The publisher retains 180 days of attempts, so this is a safety bound
/// against an unexpectedly large checkout rather than the normal working size.
pub const MAX_SERIES_FILES: usize = 16_384;

/// Largest aggregate JSONL text read for one series query.
///
/// The per-file limit alone would permit 16,384 files of 8 MiB each. This
/// aggregate bound stops a hostile checkout from exhausting memory even when
/// every file is individually valid.
pub const MAX_SERIES_BYTES: usize = 64 * 1024 * 1024;

/// Largest number of observations retained for one series query.
pub const MAX_SERIES_OBSERVATIONS: usize = 131_072;

/// Largest number of directory entries the series walk visits.
///
/// Empty directories consume this budget even though they add no file, so a
/// tree of empty directories cannot make the walk unbounded.
pub const MAX_SERIES_ENTRIES: usize = 65_536;

/// Deepest directory walk under the series root.
pub const MAX_SERIES_DEPTH: usize = 3;

/// Largest number of directories the artefact walk visits.
///
/// This is separate from [`MAX_ARTEFACTS`]: container directories consume
/// traversal budget without contributing a record.
pub const MAX_ARTEFACT_DIRS: usize = 512;

/// Read one regular file completely, rejecting one over `limit`.
///
/// # Errors
///
/// Returns [`CliError::Input`] for a non-regular file or a non-UTF-8 payload,
/// and [`CliError::Read`] for a filesystem failure.
pub fn read_text(path: &Path, limit: usize) -> Result<String, CliError> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| read_error(path, error))?;
    if !metadata.file_type().is_file() {
        return Err(CliError::Input("the input path is not a regular file"));
    }
    let read_limit =
        u64::try_from(limit).map_err(|_| CliError::Input("the read bound is invalid"))?;
    if metadata.len() > read_limit {
        return Err(CliError::Input("the input file exceeds its bound"));
    }
    // Read through a bounded handle: a file that grows after the metadata
    // check must not defeat the bound by being read in full.
    let file = std::fs::File::open(path).map_err(|error| read_error(path, error))?;
    let mut bytes = Vec::new();
    file.take(read_limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| read_error(path, error))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > read_limit {
        return Err(CliError::Input("the input file exceeds its bound"));
    }
    String::from_utf8(bytes).map_err(|_| CliError::Input("the input file is not UTF-8"))
}

/// Read up to one byte beyond `limit`, lossily decoded.
///
/// The extra byte is deliberate: an oversized record must still reach
/// `LaneRecord::parse` so it is rejected as `TooLarge` and attributed to its
/// lane, and an oversized sccache payload must reach its own parser so it is
/// rejected rather than silently truncated into validity.
///
/// # Errors
///
/// Returns [`CliError::Input`] for a non-regular file and [`CliError::Read`]
/// for a filesystem failure.
pub fn read_prefix(path: &Path, limit: usize) -> Result<String, CliError> {
    let metadata = std::fs::symlink_metadata(path).map_err(|error| read_error(path, error))?;
    if !metadata.file_type().is_file() {
        return Err(CliError::Input("a telemetry file is not regular"));
    }
    let bounded = limit.saturating_add(1);
    let read_limit =
        u64::try_from(bounded).map_err(|_| CliError::Input("the read bound is invalid"))?;
    let file = std::fs::File::open(path).map_err(|error| read_error(path, error))?;
    let mut buffer = Vec::new();
    file.take(read_limit)
        .read_to_end(&mut buffer)
        .map_err(|error| read_error(path, error))?;
    buffer.truncate(bounded);
    Ok(String::from_utf8_lossy(&buffer).into_owned())
}

/// Read every lane artefact under one download directory.
///
/// A missing directory is an empty artefact set: the collector treats every
/// started lane as missing a record and reports that, rather than failing to
/// collect at all.
///
/// # Errors
///
/// Returns [`CliError`] when a directory cannot be read, a record cannot be
/// read, or the artefact count exceeds its bound.
pub fn read_artefacts(directory: &Path) -> Result<Vec<Artefact>, CliError> {
    let metadata = match std::fs::symlink_metadata(directory) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(read_error(directory, error)),
    };
    if !metadata.file_type().is_dir() {
        return Err(CliError::Input("the artefact path is not a directory"));
    }
    let mut candidates = vec![directory.to_path_buf()];
    collect_record_dirs(directory, 0, &mut candidates)?;

    let mut artefacts = Vec::new();
    for candidate in candidates {
        let record_path = candidate.join("record.kv");
        if !is_regular_file(&record_path)? {
            continue;
        }
        let record = read_prefix(&record_path, MAX_RECORD_BYTES)?;
        let sccache_path = candidate.join("sccache.json");
        let sccache = if is_regular_file(&sccache_path)? {
            read_prefix(&sccache_path, MAX_SCCACHE_BYTES).ok()
        } else {
            None
        };
        artefacts.push(Artefact { record, sccache });
        if artefacts.len() > MAX_ARTEFACTS {
            return Err(CliError::Input("the artefact set exceeds its bound"));
        }
    }
    Ok(artefacts)
}

/// Read and validate one published observations file.
///
/// # Errors
///
/// Returns [`CliError`] when the file cannot be read, exceeds its bounds, or
/// contains a line that is not the current observation schema.
pub fn read_observations(path: &Path) -> Result<Vec<Observation>, CliError> {
    let text = read_text(path, MAX_OBSERVATIONS_BYTES)?;
    observations_from_text(&text)
}

/// Read and validate every JSON Lines file under a published series root.
///
/// # Errors
///
/// Returns [`CliError`] when the root cannot be read, the walk exceeds its
/// bounds, or a file fails validation.
pub fn read_series(directory: &Path) -> Result<Vec<Observation>, CliError> {
    let candidate_root = directory.join("runs");
    let series_root = if candidate_root.is_dir() {
        candidate_root
    } else {
        directory.to_path_buf()
    };
    if !series_root.is_dir() {
        return Err(CliError::Input("the series directory does not exist"));
    }
    let mut files = Vec::new();
    let mut visited = 0usize;
    collect_jsonl(&series_root, 0, &mut visited, &mut files)?;
    files.sort();
    let mut observations = Vec::new();
    let mut bytes_read = 0usize;
    let mut observation_count = 0usize;
    for file in files {
        let text = read_text(&file, MAX_OBSERVATIONS_BYTES)?;
        add_budget(
            &mut bytes_read,
            text.len(),
            MAX_SERIES_BYTES,
            "the series exceeds its aggregate byte bound",
        )?;
        let parsed = observations_from_text(&text)?;
        add_budget(
            &mut observation_count,
            parsed.len(),
            MAX_SERIES_OBSERVATIONS,
            "the series exceeds its observation bound",
        )?;
        observations.extend(parsed);
    }
    Ok(observations)
}

/// Write one output file, creating its parent directory.
///
/// # Errors
///
/// Returns [`CliError::Write`] when the directory or file cannot be created.
pub fn write_text(path: &Path, content: &str) -> Result<(), CliError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| write_error(parent, error))?;
    }
    std::fs::write(path, content).map_err(|error| write_error(path, error))
}

/// Read an optional environment variable through the injected environment.
///
/// # Errors
///
/// Returns [`CliError::Input`] when the variable exists but is not UTF-8.
pub fn read_optional_env(env: &dyn Env, name: &str) -> Result<Option<String>, CliError> {
    match env.raw(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(_) => Err(CliError::Input("an environment value is not UTF-8")),
    }
}

/// Append simple key/value pairs to GitHub's output file when it is set.
///
/// # Errors
///
/// Returns [`CliError`] when the output file cannot be opened or written, or
/// a value contains a line break.
pub fn append_github_output(env: &dyn Env, pairs: &[(&str, String)]) -> Result<(), CliError> {
    let Some(path) = read_optional_env(env, "GITHUB_OUTPUT")? else {
        return Ok(());
    };
    if path.is_empty() {
        return Ok(());
    }
    let output_path = Path::new(&path);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(output_path)
        .map_err(|error| write_error(output_path, error))?;
    for (key, value) in pairs {
        if value.contains('\n') || value.contains('\r') {
            return Err(CliError::Input("a GitHub output value has a line break"));
        }
        writeln!(file, "{key}={value}").map_err(|error| write_error(output_path, error))?;
    }
    Ok(())
}

/// Collect candidate directories up to two levels below the root.
///
/// `actions/upload-artifact` puts the uploaded directory's contents at the
/// artefact root, and `gh run download` then adds one directory per artefact,
/// so a record sits one level down. Two levels tolerate a workflow that
/// uploads the parent directory without opening the walk to arbitrary depth.
fn collect_record_dirs(
    directory: &Path,
    depth: usize,
    candidates: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    if depth >= 2 {
        return Ok(());
    }
    let entries = std::fs::read_dir(directory).map_err(|error| read_error(directory, error))?;
    for raw_entry in entries {
        let entry = raw_entry.map_err(|error| read_error(directory, error))?;
        let file_type = entry
            .file_type()
            .map_err(|error| read_error(directory, error))?;
        if !file_type.is_dir() {
            continue;
        }
        let path = entry.path();
        candidates.push(path.clone());
        if candidates.len() > MAX_ARTEFACT_DIRS {
            return Err(CliError::Input("the artefact walk exceeds its bound"));
        }
        collect_record_dirs(&path, depth.saturating_add(1), candidates)?;
    }
    Ok(())
}

/// Report whether `path` is a regular file, without following a symlink.
///
/// A missing path is `Ok(false)`; any other metadata failure is propagated so
/// an inaccessible record cannot be silently omitted from the evidence.
fn is_regular_file(path: &Path) -> Result<bool, CliError> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => Ok(metadata.file_type().is_file()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(read_error(path, error)),
    }
}

/// Validate observations from JSON Lines text.
fn observations_from_text(text: &str) -> Result<Vec<Observation>, CliError> {
    let mut observations = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        if observations.len() >= MAX_OBSERVATION_LINES {
            return Err(CliError::Input(
                "the observations file exceeds its line bound",
            ));
        }
        let observation: Observation = serde_json::from_str(line)
            .map_err(|_| CliError::Input("a published observation is invalid"))?;
        if observation.schema_version != SCHEMA_VERSION {
            return Err(CliError::Input(
                "a published observation has a stale schema",
            ));
        }
        observations.push(observation);
    }
    Ok(observations)
}

/// Collect `.jsonl` files under `directory`, bounded by depth, entries, and
/// count.
///
/// The entry budget counts every directory entry, including hidden ones that
/// the walk skips, so empty or hidden directories cannot make the traversal
/// unbounded work.
fn collect_jsonl(
    directory: &Path,
    depth: usize,
    visited: &mut usize,
    files: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    if depth >= MAX_SERIES_DEPTH {
        return Err(CliError::Input(
            "the series directory exceeds its depth bound",
        ));
    }
    let entries = std::fs::read_dir(directory).map_err(|error| read_error(directory, error))?;
    for raw_entry in entries {
        let entry = raw_entry.map_err(|error| read_error(directory, error))?;
        *visited = visited.saturating_add(1);
        if *visited > MAX_SERIES_ENTRIES {
            return Err(CliError::Input("the series walk exceeds its entry bound"));
        }
        let file_type = entry
            .file_type()
            .map_err(|error| read_error(directory, error))?;
        let path = entry.path();
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        if file_type.is_dir() {
            collect_jsonl(&path, depth.saturating_add(1), visited, files)?;
        } else {
            push_jsonl(file_type.is_file(), path, files)?;
        }
    }
    Ok(())
}

/// Add one file's contribution to a series budget, rejecting an overrun.
const fn add_budget(
    total: &mut usize,
    additional: usize,
    limit: usize,
    message: &'static str,
) -> Result<(), CliError> {
    *total = total.saturating_add(additional);
    if *total > limit {
        return Err(CliError::Input(message));
    }
    Ok(())
}

/// Append one regular `.jsonl` file, enforcing the file bound.
fn push_jsonl(is_file: bool, path: PathBuf, files: &mut Vec<PathBuf>) -> Result<(), CliError> {
    if !is_file {
        return Ok(());
    }
    if !has_jsonl_extension(&path) {
        return Ok(());
    }
    files.push(path);
    if files.len() > MAX_SERIES_FILES {
        return Err(CliError::Input(
            "the series directory exceeds its file bound",
        ));
    }
    Ok(())
}

/// Report whether `path` ends in `.jsonl`, compared without case.
fn has_jsonl_extension(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|extension| extension.eq_ignore_ascii_case("jsonl"))
}

#[cfg(test)]
mod tests;
