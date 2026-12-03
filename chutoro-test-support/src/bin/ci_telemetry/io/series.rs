//! Read and bound the published series tree.
//!
//! A series query reads every published run attempt under the root, so it
//! needs bounds that a single file read does not: a file count, a visited
//! entry count, an aggregate byte count, and a retained observation count.
//! The bounds keep a hostile or unexpectedly large checkout from turning a
//! query into unbounded memory or filesystem work.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use chutoro_test_support::ci::ci_telemetry::observation::Observation;

use crate::error::{CliError, read_error};

use super::{MAX_OBSERVATIONS_BYTES, observations_from_text, read_text};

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

/// Read and validate every JSON Lines file under a published series root.
///
/// # Errors
///
/// Returns [`CliError`] when the root cannot be read, the walk exceeds its
/// bounds, the aggregate text or observation bounds are exceeded, or a file
/// fails validation.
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

/// Collect `.jsonl` files under `directory`, bounded by depth, entries, and
/// count.
///
/// The entry budget counts every directory entry, including hidden ones that
/// the walk skips, so empty or hidden directories cannot make the traversal
/// unbounded work.
pub(super) fn collect_jsonl(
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
pub(super) const fn add_budget(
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
