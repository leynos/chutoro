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
pub const MAX_SERIES_FILES: usize = 4096;

/// Deepest directory walk under the series root.
pub const MAX_SERIES_DEPTH: usize = 3;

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
    let bytes = std::fs::read(path).map_err(|error| read_error(path, error))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > read_limit {
        return Err(CliError::Input("the input file exceeds its bound"));
    }
    String::from_utf8(bytes).map_err(|_| CliError::Input("the input file is not UTF-8"))
}

/// Read at most `limit` bytes of a regular file, lossily decoded.
///
/// This exists for the lane record: an oversized record must still be
/// attributable to its lane so the collector can report `record-invalid`
/// instead of losing the failure.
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
    let read_limit =
        u64::try_from(limit).map_err(|_| CliError::Input("the read bound is invalid"))?;
    let file = std::fs::File::open(path).map_err(|error| read_error(path, error))?;
    let mut buffer = Vec::new();
    file.take(read_limit.saturating_add(1))
        .read_to_end(&mut buffer)
        .map_err(|error| read_error(path, error))?;
    buffer.truncate(limit);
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
    let Ok(metadata) = std::fs::symlink_metadata(directory) else {
        return Ok(Vec::new());
    };
    if !metadata.file_type().is_dir() {
        return Err(CliError::Input("the artefact path is not a directory"));
    }
    let mut candidates = vec![directory.to_path_buf()];
    collect_record_dirs(directory, 0, &mut candidates)?;

    let mut artefacts = Vec::new();
    for candidate in candidates {
        let record_path = candidate.join("record.kv");
        if !is_regular_file(&record_path) {
            continue;
        }
        let record = read_prefix(&record_path, MAX_RECORD_BYTES)?;
        let sccache_path = candidate.join("sccache.json");
        let sccache = is_regular_file(&sccache_path)
            .then(|| read_prefix(&sccache_path, MAX_SCCACHE_BYTES).ok())
            .flatten();
        artefacts.push(Artefact { record, sccache });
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
    collect_jsonl(&series_root, 0, &mut files)?;
    files.sort();
    let mut observations = Vec::new();
    for file in files {
        observations.extend(read_observations(&file)?);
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
        if candidates.len() > MAX_ARTEFACTS {
            return Err(CliError::Input("the artefact set exceeds its bound"));
        }
        collect_record_dirs(&path, depth.saturating_add(1), candidates)?;
    }
    Ok(())
}

/// Report whether `path` is a regular file, without following a symlink.
fn is_regular_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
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

/// Collect `.jsonl` files under `directory`, bounded by depth and count.
fn collect_jsonl(directory: &Path, depth: usize, files: &mut Vec<PathBuf>) -> Result<(), CliError> {
    if depth >= MAX_SERIES_DEPTH {
        return Ok(());
    }
    let entries = std::fs::read_dir(directory).map_err(|error| read_error(directory, error))?;
    for raw_entry in entries {
        let entry = raw_entry.map_err(|error| read_error(directory, error))?;
        let file_type = entry
            .file_type()
            .map_err(|error| read_error(directory, error))?;
        let path = entry.path();
        if file_type.is_dir() {
            collect_jsonl(&path, depth.saturating_add(1), files)?;
        } else {
            push_jsonl(file_type.is_file(), path, files)?;
        }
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
mod tests {
    //! Tests for the bounded filesystem boundary.

    use std::env::VarError;
    use std::fs;

    use mockable::MockEnv;
    use tempfile::tempdir;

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
    fn a_prefix_is_truncated_rather_than_rejected() {
        let directory = tempdir().expect("temp dir");
        let path = directory.path().join("record.kv");
        fs::write(&path, "schema_version=1\n").expect("write");
        assert_eq!(read_prefix(&path, 8).expect("prefix"), "schema_v");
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
}
