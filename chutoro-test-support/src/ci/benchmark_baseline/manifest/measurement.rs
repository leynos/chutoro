//! Validate the Criterion measurement files a baseline records.
//!
//! Criterion needs `estimates.json` and `sample.json` during comparison; a
//! truncated or mistyped file would otherwise be staged and fail inside
//! Criterion rather than as a diagnosed lane defect.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::super::error::BaselineError;
use super::RequiredFiles;

/// Criterion's persisted estimates file, reduced to the mean interval.
#[derive(Debug, Deserialize)]
struct Estimates {
    /// Mean estimate entry.
    mean: MeanEstimate,
}

/// The mean entry of a Criterion estimates file.
#[derive(Debug, Deserialize)]
struct MeanEstimate {
    /// Confidence interval of the mean.
    confidence_interval: ConfidenceInterval,
}

/// A confidence interval recorded in an estimates file.
#[derive(Debug, Deserialize)]
struct ConfidenceInterval {
    /// Lower bound of the interval.
    lower_bound: f64,
    /// Upper bound of the interval.
    upper_bound: f64,
}

/// Criterion's persisted sample file.
#[derive(Debug, Deserialize)]
struct SavedSample {
    /// Iteration counts recorded for each sample.
    iters: Vec<f64>,
    /// Times recorded for each sample.
    times: Vec<f64>,
}

/// Reject measurement files that are not valid Criterion data.
///
/// Criterion needs `estimates.json` and `sample.json` during comparison; a
/// truncated or mistyped file would otherwise be staged and fail inside
/// Criterion rather than as a diagnosed lane defect.
pub(super) fn validate_measurements(
    directory: &Path,
    id: &str,
    files: RequiredFiles,
) -> Result<(), BaselineError> {
    if files.estimates {
        let path = directory.join("estimates.json");
        let bytes = fs::read(&path).map_err(|source| BaselineError::Read {
            path: path.clone(),
            source,
            remedy: "delete the malformed baseline and rerun the save step",
        })?;
        let estimates: Estimates =
            serde_json::from_slice(&bytes).map_err(|source| BaselineError::Parse {
                path: path.clone(),
                source,
                remedy: "delete the malformed baseline and rerun the save step",
            })?;
        let interval = estimates.mean.confidence_interval;
        if !interval.lower_bound.is_finite() || !interval.upper_bound.is_finite() {
            return Err(BaselineError::MalformedMeasurement {
                id: id.to_owned(),
                path,
                message: "the mean confidence interval is not finite".to_owned(),
                remedy: "delete the malformed baseline and rerun the save step",
            });
        }
    }
    if files.sample {
        let path = directory.join("sample.json");
        let bytes = fs::read(&path).map_err(|source| BaselineError::Read {
            path: path.clone(),
            source,
            remedy: "delete the malformed baseline and rerun the save step",
        })?;
        let sample: SavedSample =
            serde_json::from_slice(&bytes).map_err(|source| BaselineError::Parse {
                path: path.clone(),
                source,
                remedy: "delete the malformed baseline and rerun the save step",
            })?;
        if sample.iters.is_empty() || sample.iters.len() != sample.times.len() {
            return Err(BaselineError::MalformedMeasurement {
                id: id.to_owned(),
                path,
                message: format!(
                    "sample.iters and sample.times must be non-empty and equal length, \
                     found {} and {}",
                    sample.iters.len(),
                    sample.times.len()
                ),
                remedy: "delete the malformed baseline and rerun the save step",
            });
        }
    }

    Ok(())
}
