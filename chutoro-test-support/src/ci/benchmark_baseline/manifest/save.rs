//! Detect baseline saves that did not finish.
//!
//! Criterion copies `new/` into the named baseline directory and logs a
//! failure without failing the benchmark process. An empty or absent baseline
//! directory would otherwise look like a removed identifier.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::super::error::BaselineError;
use super::discovery::CriterionBenchmarkId;

/// Reject a fresh measurement whose baseline directory was never created.
///
/// `Criterion` logs a failed copy from `new/` into the baseline directory
/// without failing the benchmark process. When creating the baseline directory
/// itself failed, discovery reaches no baseline directory, so the identifier
/// would look merely `removed`; the pending `new/benchmark.json` is the only
/// evidence of the attempted save. A pending record older than the freshness
/// marker is historical and stays ignored.
pub(super) fn reject_missing_baseline(
    directory: &Path,
    baseline: &str,
    root: &Path,
    freshness: Option<(&Path, SystemTime)>,
) -> Result<(), BaselineError> {
    let Some(pending) = pending_save(directory)? else {
        return Ok(());
    };
    if is_baseline_directory(&directory.join(baseline))? {
        return Ok(());
    }
    if !is_fresh(&pending.path, freshness)? {
        return Ok(());
    }
    if !pending.matches_root(directory, root) {
        return Ok(());
    }
    // Paired reference and current saves must use distinct output roots. When
    // they share one, the pending record may belong to the other save, so an
    // identifier this save did not measure is `removed`, not a failed save.
    if has_other_complete_baseline(directory, baseline)? {
        return Ok(());
    }

    Err(BaselineError::MissingRequiredFile {
        id: pending.record.full_id,
        path: directory.join(baseline).join("benchmark.json"),
        remedy: "delete the stale Criterion tree and rerun the save step",
    })
}

/// A pending `new/benchmark.json` record for one identifier.
struct PendingSave {
    /// Path of the pending record.
    path: PathBuf,
    /// Identifier and directory the record names.
    record: CriterionBenchmarkId,
}

impl PendingSave {
    /// Return whether the record names `directory` relative to `root`.
    fn matches_root(&self, directory: &Path, root: &Path) -> bool {
        directory
            .strip_prefix(root)
            .is_ok_and(|relative| Path::new(&self.record.directory_name) == relative)
    }
}

/// Read the pending measurement record for `directory`, when one exists.
fn pending_save(directory: &Path) -> Result<Option<PendingSave>, BaselineError> {
    let path = directory.join("new").join("benchmark.json");
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(BaselineError::Read {
                path,
                source,
                remedy: "check that the Criterion output tree is readable",
            });
        }
    };

    Ok(serde_json::from_slice(&bytes)
        .ok()
        .map(|record| PendingSave { path, record }))
}

/// Directories Criterion writes that are not saved baselines.
const NON_BASELINE_DIRECTORIES: [&str; 2] = ["new", "change"];

/// Return whether `name` is a saved baseline other than `requested`.
fn is_other_baseline_name(name: &str, requested: &str) -> bool {
    name != requested && !NON_BASELINE_DIRECTORIES.contains(&name)
}

/// Return `true` when the identifier holds a complete baseline under another
/// name in the same output root.
///
/// The pending `new/` directory is not attributed to a particular save, so a
/// complete baseline beside it is the only evidence that another producer may
/// have written the record.
fn has_other_complete_baseline(directory: &Path, requested: &str) -> Result<bool, BaselineError> {
    let entries = fs::read_dir(directory).map_err(|source| BaselineError::Read {
        path: directory.to_path_buf(),
        source,
        remedy: "check that the Criterion output tree is readable",
    })?;
    for entry_result in entries {
        let entry = entry_result.map_err(|source| BaselineError::Read {
            path: directory.to_path_buf(),
            source,
            remedy: "check that the Criterion output tree is readable",
        })?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !is_other_baseline_name(name, requested) {
            continue;
        }
        let file_type = entry.file_type().map_err(|source| BaselineError::Read {
            path: entry.path(),
            source,
            remedy: "check that the Criterion output tree is readable",
        })?;
        if !file_type.is_dir() {
            continue;
        }
        let candidate = entry.path();
        let is_complete = ["benchmark.json", "estimates.json", "sample.json"]
            .iter()
            .all(|file| candidate.join(file).is_file());
        if is_complete {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Return `true` when `path` is a traversable, non-symlink directory.
///
/// A baseline path that is a regular file or symlink is not a saved baseline.
/// Criterion can leave one behind after logging a failed copy.
fn is_baseline_directory(path: &Path) -> Result<bool, BaselineError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(metadata.file_type().is_dir()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "check that the Criterion output tree is readable",
        }),
    }
}

/// Return `true` when `path` is at least as new as the freshness marker.
///
/// Without a marker every pending measurement is treated as current, because
/// the caller has not declared a boundary between historical and fresh data.
fn is_fresh(path: &Path, freshness: Option<(&Path, SystemTime)>) -> Result<bool, BaselineError> {
    let Some((_, threshold)) = freshness else {
        return Ok(true);
    };
    let modified = fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .map_err(|source| BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "check that the Criterion output tree is readable",
        })?;

    Ok(modified >= threshold)
}
