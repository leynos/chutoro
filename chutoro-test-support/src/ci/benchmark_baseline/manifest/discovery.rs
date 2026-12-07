//! Walk a Criterion output tree and record the baselines it contains.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use serde::Deserialize;

use super::super::error::BaselineError;
use super::measurement::validate_measurements;
use super::save;
use super::{BaselineCase, RequiredFiles};

/// One identifier as recorded by Criterion in `benchmark.json`.
#[derive(Debug, Deserialize)]
pub(super) struct CriterionBenchmarkId {
    /// Full benchmark identifier.
    pub(super) full_id: String,
    /// Directory name Criterion assigned.
    pub(super) directory_name: String,
}

/// Discovery state carried through the recursive walk.
struct Discovery<'a> {
    /// Output root being walked.
    root: &'a Path,
    /// Baseline directory name.
    baseline: &'a str,
    /// Optional freshness marker and its modification time.
    freshness: Option<(&'a Path, SystemTime)>,
    /// Cases found so far.
    cases: Vec<BaselineCase>,
    /// First path seen for each identifier.
    first_seen: HashMap<String, PathBuf>,
}

/// Discover every baseline entry for `baseline` beneath `root`.
pub(crate) fn discover_cases(
    root: &Path,
    baseline: &str,
    fresh_since: Option<&Path>,
) -> Result<Vec<BaselineCase>, BaselineError> {
    let freshness = fresh_since
        .map(|marker| marker_time(marker).map(|time| (marker, time)))
        .transpose()?;
    let mut discovery = Discovery {
        root,
        baseline,
        freshness,
        cases: Vec::new(),
        first_seen: HashMap::new(),
    };

    walk(root, &mut discovery)?;
    discovery
        .cases
        .sort_by(|left, right| left.full_id.cmp(&right.full_id));

    Ok(discovery.cases)
}

/// Return the modification time of the freshness marker.
fn marker_time(marker: &Path) -> Result<SystemTime, BaselineError> {
    fs::metadata(marker)
        .and_then(|metadata| metadata.modified())
        .map_err(|source| BaselineError::Read {
            path: marker.to_path_buf(),
            source,
            remedy: "write the freshness marker before measuring any baseline",
        })
}

/// Walk a directory recursively, recording baseline identifiers.
fn walk(directory: &Path, discovery: &mut Discovery<'_>) -> Result<(), BaselineError> {
    let entries = read_directory(directory)?;

    for entry in entries {
        let dir_entry = entry.map_err(|source| BaselineError::Read {
            path: directory.to_path_buf(),
            source,
            remedy: "check that the Criterion output root is readable",
        })?;
        visit(&dir_entry, discovery)?;
    }

    Ok(())
}

/// Read a directory, naming it when it cannot be read.
fn read_directory(directory: &Path) -> Result<fs::ReadDir, BaselineError> {
    fs::read_dir(directory).map_err(|source| BaselineError::Read {
        path: directory.to_path_buf(),
        source,
        remedy: "check that the Criterion output root exists and is readable",
    })
}

/// Visit one directory entry, recursing into directories.
fn visit(entry: &fs::DirEntry, discovery: &mut Discovery<'_>) -> Result<(), BaselineError> {
    let path = entry.path();
    let file_type = entry.file_type().map_err(|source| BaselineError::Read {
        path: path.clone(),
        source,
        remedy: "check that the Criterion output root is readable",
    })?;
    if file_type.is_dir() {
        reject_partial_baseline(&path, discovery)?;
        save::reject_missing_baseline(
            &path,
            discovery.baseline,
            discovery.root,
            discovery.freshness,
        )?;
        walk(&path, discovery)?;
    } else if file_type.is_file() {
        consider_file(&path, discovery)?;
    }

    Ok(())
}

/// Reject a baseline directory that holds measurements but no metadata.
///
/// Discovery keys cases off `benchmark.json`. A directory that holds only
/// `sample.json` or `estimates.json` would otherwise be skipped, and
/// compatibility would report the reference identifier as merely `removed`,
/// letting the lane pass without ever assessing the current measurement.
fn reject_partial_baseline(
    directory: &Path,
    discovery: &Discovery<'_>,
) -> Result<(), BaselineError> {
    if directory
        .file_name()
        .is_none_or(|name| name != discovery.baseline)
    {
        return Ok(());
    }
    // Use non-following metadata: `visit` skips a symlink, so a symlinked
    // `benchmark.json` would otherwise be accepted here and never recorded,
    // silently turning the identifier into a `removed` case.
    match fs::symlink_metadata(directory.join("benchmark.json")) {
        Ok(metadata) if metadata.file_type().is_file() => return Ok(()),
        // A directory or symlink named `benchmark.json` is not metadata, so
        // fall through to the partial-baseline check below.
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        // A permission or I/O failure must not be read as "no metadata yet":
        // that would silently demote the identifier to a `removed` case.
        Err(source) => {
            return Err(BaselineError::Read {
                path: directory.join("benchmark.json"),
                source,
                remedy: "check that the baseline directory is readable",
            });
        }
    }
    let has_measurement = entry_exists(&directory.join("sample.json"))?
        || entry_exists(&directory.join("estimates.json"))?;
    // Criterion creates the baseline directory before copying the first file,
    // so a failed first copy leaves an empty directory. The pending
    // measurement in `new/` identifies the attempt; without it an unrelated
    // empty directory that merely shares the baseline name stays ignored.
    let evidence = attempted_save(directory, discovery)?;
    if !has_measurement && evidence.is_none() {
        return Ok(());
    }
    let identifier = evidence.map_or_else(
        || {
            directory.parent().and_then(Path::file_name).map_or_else(
                || "<unknown>".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            )
        },
        |record| record.full_id,
    );

    Err(BaselineError::MissingRequiredFile {
        id: identifier,
        path: directory.join("benchmark.json"),
        remedy: "delete the partial baseline and rerun the save step",
    })
}

/// Return the pending measurement that names this identifier, if any.
///
/// Criterion writes `<identifier>/new/benchmark.json` before it copies the
/// saved baseline. A matching record proves the baseline directory belongs to
/// a save that did not finish, even when the directory is empty.
fn attempted_save(
    directory: &Path,
    discovery: &Discovery<'_>,
) -> Result<Option<CriterionBenchmarkId>, BaselineError> {
    let Some(identifier_directory) = directory.parent() else {
        return Ok(None);
    };
    let new_benchmark = identifier_directory.join("new").join("benchmark.json");
    let bytes = match fs::read(&new_benchmark) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(BaselineError::Read {
                path: new_benchmark,
                source,
                remedy: "check that the Criterion output tree is readable",
            });
        }
    };
    let Ok(record) = serde_json::from_slice::<CriterionBenchmarkId>(&bytes) else {
        return Ok(None);
    };
    let Ok(relative_directory) = identifier_directory.strip_prefix(discovery.root) else {
        return Ok(None);
    };
    if Path::new(&record.directory_name) == relative_directory {
        Ok(Some(record))
    } else {
        Ok(None)
    }
}

/// Return the identifier directory when `path` is a baseline `benchmark.json`.
fn identifier_directory<'a>(path: &'a Path, baseline: &str) -> Option<&'a Path> {
    if path.file_name().is_none_or(|name| name != "benchmark.json") {
        return None;
    }
    let baseline_directory = path.parent()?;
    if baseline_directory
        .file_name()
        .is_none_or(|name| name != baseline)
    {
        return None;
    }

    baseline_directory.parent()
}

/// Reject an identifier already recorded from another directory.
fn reject_duplicate(
    discovery: &mut Discovery<'_>,
    record: &CriterionBenchmarkId,
    path: &Path,
) -> Result<(), BaselineError> {
    if let Some(first) = discovery.first_seen.get(&record.full_id) {
        return Err(BaselineError::DuplicateId {
            id: record.full_id.clone(),
            first: first.clone(),
            second: path.to_path_buf(),
            remedy: "delete the stale baseline tree and rerun the save step",
        });
    }
    discovery
        .first_seen
        .insert(record.full_id.clone(), path.to_path_buf());

    Ok(())
}

/// Record a `benchmark.json` when it sits directly inside the baseline.
fn consider_file(path: &Path, discovery: &mut Discovery<'_>) -> Result<(), BaselineError> {
    let Some(identifier_directory) = identifier_directory(path, discovery.baseline) else {
        return Ok(());
    };

    check_freshness(path, discovery.freshness)?;
    let relative_directory = identifier_directory
        .strip_prefix(discovery.root)
        .map_err(|_| BaselineError::OutputRoot {
            reason: format!(
                "{} is outside the output root {}",
                identifier_directory.display(),
                discovery.root.display()
            ),
            remedy: "inventory the resolved Criterion output root, not its parent",
        })?;
    let bytes = fs::read(path).map_err(|source| BaselineError::Read {
        path: path.to_path_buf(),
        source,
        remedy: "delete the malformed baseline and rerun the save step",
    })?;
    let record: CriterionBenchmarkId =
        serde_json::from_slice(&bytes).map_err(|source| BaselineError::Parse {
            path: path.to_path_buf(),
            source,
            remedy: "delete the malformed baseline and rerun the save step",
        })?;

    if Path::new(&record.directory_name) != relative_directory {
        return Err(BaselineError::OutputRoot {
            reason: format!(
                "{} records directory {} but sits at {}",
                path.display(),
                record.directory_name,
                relative_directory.display()
            ),
            remedy: "rerun the save step; Criterion and the filesystem disagree",
        });
    }

    reject_duplicate(discovery, &record, path)?;

    let recorded_baseline = path.parent().unwrap_or(path);
    let estimates = recorded_baseline.join("estimates.json");
    let sample = recorded_baseline.join("sample.json");
    // Probe each file once: the same observation decides both freshness and
    // the recorded presence, so a file cannot appear between two probes.
    let has_estimates = entry_exists(&estimates)?;
    let has_sample = entry_exists(&sample)?;
    // A stale sample would be handed to Criterion as comparison input, so
    // every present file must also be newer than the marker, not just the
    // metadata that names the case.
    for (present, file) in [(has_estimates, &estimates), (has_sample, &sample)] {
        if present {
            check_freshness(file, discovery.freshness)?;
        }
    }
    let required_files = RequiredFiles {
        benchmark: true,
        estimates: has_estimates,
        sample: has_sample,
    };
    validate_measurements(recorded_baseline, &record.full_id, required_files)?;
    discovery.cases.push(BaselineCase {
        full_id: record.full_id,
        directory_name: record.directory_name,
        relative_directory: relative_directory.to_path_buf(),
        required_files,
    });

    Ok(())
}

/// Return whether a measurement entry exists, without following symlinks.
///
/// An entry of any type counts as present: a directory or dangling symlink at
/// `sample.json` is damaged evidence, not an absent measurement.
fn entry_exists(path: &Path) -> Result<bool, BaselineError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "check that the Criterion output tree is readable",
        }),
    }
}

/// Reject a baseline file older than the freshness marker.
fn check_freshness(
    path: &Path,
    freshness: Option<(&Path, SystemTime)>,
) -> Result<(), BaselineError> {
    let Some((marker, threshold)) = freshness else {
        return Ok(());
    };
    let modified = fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .map_err(|source| BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "check that the baseline file is readable",
        })?;
    if modified < threshold {
        return Err(BaselineError::StaleBaseline {
            path: path.to_path_buf(),
            marker: marker.to_path_buf(),
            remedy: "delete the stale Criterion tree and rerun the save step",
        });
    }

    Ok(())
}
