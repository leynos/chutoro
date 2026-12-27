//! Read the summaries and baselines `gungraun-runner` leaves behind.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::super::BaselineError;
use super::REFERENCE_BASELINE;

/// Summary schema version written by the pinned `gungraun-runner`.
const SUMMARY_VERSION: u32 = 7;

/// File name of a per-benchmark summary.
const SUMMARY_FILE: &str = "summary.json";

/// Instruction counts of one benchmark.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Counts {
    /// Instructions retired by the revision under test.
    pub(super) current: u64,
    /// Instructions retired by the reference, when it has the benchmark.
    pub(super) reference: Option<u64>,
}

/// The parts of a summary this policy reads.
#[derive(Deserialize)]
struct Summary {
    /// Summary schema version.
    version: String,
    /// One entry for each Valgrind tool that ran.
    profiles: Vec<Profile>,
}

/// One tool's results.
#[derive(Deserialize)]
struct Profile {
    /// Name of the Valgrind tool.
    tool: String,
    /// Its recorded data.
    data: ProfileData,
}

/// A tool's recorded data.
#[derive(Deserialize)]
struct ProfileData {
    /// Metrics summed over every part and thread.
    total: Total,
}

/// Metrics summed over a whole run.
#[derive(Deserialize)]
struct Total {
    /// Metrics by name; ratios are not integers, so each is parsed on demand.
    metrics: BTreeMap<String, serde_json::Value>,
}

/// One metric.
#[derive(Deserialize)]
struct Metric {
    /// Its values.
    values: Values,
}

/// A metric's current and reference values.
#[derive(Deserialize)]
struct Values {
    /// Value for the revision under test.
    new: u64,
    /// Value for the reference baseline, when one exists.
    old: Option<u64>,
}

/// Read every summary below `home`, keyed by benchmark id.
pub(super) fn read_all(home: &Path) -> Result<BTreeMap<String, Counts>, BaselineError> {
    let mut measured = BTreeMap::new();
    for path in files_below(home)? {
        if path.file_name().is_some_and(|name| name == SUMMARY_FILE) {
            measured.insert(benchmark_id(&path)?, read_counts(&path)?);
        }
    }
    if measured.is_empty() {
        return Err(unusable(home, "no summary.json was written"));
    }
    Ok(measured)
}

/// Return the ids that have a reference baseline below `home`.
pub(super) fn reference_ids(home: &Path) -> Result<BTreeSet<String>, BaselineError> {
    let suffix = format!(".out.base@{REFERENCE_BASELINE}");
    files_below(home)?
        .iter()
        .filter(|path| path.to_string_lossy().ends_with(&suffix))
        .map(|path| benchmark_id(path))
        .collect()
}

/// Name a benchmark after the group and benchmark directories holding `file`.
fn benchmark_id(file: &Path) -> Result<String, BaselineError> {
    let directory = file.parent();
    let parts = (
        directory.and_then(Path::parent).and_then(Path::file_name),
        directory.and_then(Path::file_name),
    );
    let (Some(group), Some(benchmark)) = parts else {
        return Err(unusable(file, "it is not inside a benchmark directory"));
    };
    Ok(format!(
        "{}/{}",
        group.to_string_lossy(),
        benchmark.to_string_lossy()
    ))
}

/// Read one summary's Callgrind instruction counts.
fn read_counts(path: &Path) -> Result<Counts, BaselineError> {
    let bytes = std::fs::read(path).map_err(|source| read_error(path, source))?;
    let summary: Summary =
        serde_json::from_slice(&bytes).map_err(|source| BaselineError::Parse {
            path: path.to_path_buf(),
            source,
            remedy: "run the benchmarks with the pinned gungraun-runner",
        })?;
    if summary.version != SUMMARY_VERSION.to_string() {
        return Err(BaselineError::Schema {
            location: path.display().to_string(),
            found: summary.version.parse().unwrap_or(0),
            expected: SUMMARY_VERSION,
            remedy: "use the gungraun-runner version this helper reads",
        });
    }
    let metric = summary
        .profiles
        .into_iter()
        .find(|profile| profile.tool == "Callgrind")
        .and_then(|mut profile| profile.data.total.metrics.remove("Ir"))
        .and_then(|value| serde_json::from_value::<Metric>(value).ok())
        .ok_or_else(|| unusable(path, "it has no Callgrind instruction count"))?;
    if metric.values.old == Some(0) {
        return Err(unusable(path, "the reference count is zero"));
    }
    Ok(Counts {
        current: metric.values.new,
        reference: metric.values.old,
    })
}

/// List every file below `root`.
fn files_below(root: &Path) -> Result<Vec<PathBuf>, BaselineError> {
    let mut pending = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(directory) = pending.pop() {
        let entries =
            std::fs::read_dir(&directory).map_err(|source| read_error(&directory, source))?;
        for entry in entries {
            let (path, kind) = entry
                .and_then(|found| Ok((found.path(), found.file_type()?)))
                .map_err(|source| read_error(&directory, source))?;
            if kind.is_dir() {
                pending.push(path);
            } else {
                files.push(path);
            }
        }
    }
    Ok(files)
}

/// Build the error for unreadable evidence.
fn read_error(path: &Path, source: std::io::Error) -> BaselineError {
    BaselineError::Read {
        path: path.to_path_buf(),
        source,
        remedy: "check that the Gungraun output directory is readable",
    }
}

/// Build the error for evidence the policy cannot use.
fn unusable(path: &Path, reason: &str) -> BaselineError {
    BaselineError::InstructionCounts {
        path: path.to_path_buf(),
        reason: reason.to_owned(),
        remedy: "rerun the instruction-count benchmarks with --save-summary=json",
    }
}
