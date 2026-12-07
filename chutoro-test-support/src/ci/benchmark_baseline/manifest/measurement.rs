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

/// Criterion's persisted estimates file.
///
/// The structs mirror Criterion 0.5.1's `Estimates` and `Estimate`, because
/// serde rejects a file that lacks any required field.
#[derive(Debug, Deserialize)]
struct Estimates {
    /// Mean estimate entry.
    mean: Estimate,
    /// Median estimate entry.
    median: Estimate,
    /// Median absolute deviation estimate entry.
    median_abs_dev: Estimate,
    /// Slope estimate entry, present only for linear sampling.
    slope: Option<Estimate>,
    /// Standard deviation estimate entry.
    std_dev: Estimate,
}

/// One estimate recorded by Criterion.
#[derive(Debug, Deserialize)]
struct Estimate {
    /// Confidence interval of the estimate.
    confidence_interval: ConfidenceInterval,
    /// Point estimate.
    #[serde(rename = "point_estimate")]
    point: f64,
    /// Standard error of the estimate.
    standard_error: f64,
}

/// A confidence interval recorded in an estimates file.
#[derive(Debug, Deserialize)]
struct ConfidenceInterval {
    /// Confidence level the interval was computed at.
    confidence_level: f64,
    /// Lower bound of the interval.
    lower_bound: f64,
    /// Upper bound of the interval.
    upper_bound: f64,
}

/// Criterion's persisted sample file.
#[derive(Debug, Deserialize)]
struct SavedSample {
    /// Sampling mode the samples were taken with.
    sampling_mode: SamplingMode,
    /// Iteration counts recorded for each sample.
    iters: Vec<f64>,
    /// Times recorded for each sample.
    times: Vec<f64>,
}

/// Criterion's sampling modes.
#[derive(Debug, Deserialize)]
enum SamplingMode {
    /// Criterion chose the mode.
    Auto,
    /// Iterations scale linearly with sample size.
    Linear,
    /// Every sample uses the same iteration count.
    Flat,
}

/// Parse one measurement file, naming the identifier when it is invalid.
fn parse<T: for<'de> Deserialize<'de>>(
    path: &Path,
    id: &str,
    bytes: &[u8],
) -> Result<T, BaselineError> {
    serde_json::from_slice(bytes).map_err(|source| malformed(id, path, source.to_string()))
}

/// Build a malformed-measurement failure with the shared remedy.
fn malformed(id: &str, path: &Path, message: impl Into<String>) -> BaselineError {
    BaselineError::MalformedMeasurement {
        id: id.to_owned(),
        path: path.to_path_buf(),
        message: message.into(),
        remedy: "delete the malformed baseline and rerun the save step",
    }
}

/// Reject an estimate whose fields are not finite.
fn validate_estimate(
    estimate: &Estimate,
    name: &str,
    id: &str,
    path: &Path,
) -> Result<(), BaselineError> {
    let interval = &estimate.confidence_interval;
    let finite = interval.confidence_level.is_finite()
        && interval.lower_bound.is_finite()
        && interval.upper_bound.is_finite()
        && estimate.point.is_finite()
        && estimate.standard_error.is_finite();
    if finite {
        return Ok(());
    }

    Err(malformed(
        id,
        path,
        format!("the {name} estimate is not finite"),
    ))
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
        validate_estimates_file(directory, id)?;
    }
    if files.sample {
        validate_sample_file(directory, id)?;
    }

    Ok(())
}

/// Validate `estimates.json` and every estimate it carries.
fn validate_estimates_file(directory: &Path, id: &str) -> Result<(), BaselineError> {
    let path = directory.join("estimates.json");
    let bytes = read_measurement(&path)?;
    let estimates: Estimates = parse(&path, id, &bytes)?;
    validate_estimate(&estimates.mean, "mean", id, &path)?;
    validate_estimate(&estimates.median, "median", id, &path)?;
    validate_estimate(&estimates.median_abs_dev, "median_abs_dev", id, &path)?;
    validate_estimate(&estimates.std_dev, "std_dev", id, &path)?;
    if let Some(slope) = &estimates.slope {
        validate_estimate(slope, "slope", id, &path)?;
    }

    Ok(())
}

/// Validate `sample.json`, including its sampling mode and sample shape.
fn validate_sample_file(directory: &Path, id: &str) -> Result<(), BaselineError> {
    let path = directory.join("sample.json");
    let bytes = read_measurement(&path)?;
    let sample: SavedSample = parse(&path, id, &bytes)?;
    let SavedSample {
        sampling_mode,
        iters,
        times,
    } = sample;
    // Reading the mode is the presence check; serde has already rejected an
    // unknown spelling.
    match sampling_mode {
        SamplingMode::Auto | SamplingMode::Linear | SamplingMode::Flat => {}
    }
    validate_sample_lengths(id, &path, iters.len(), times.len())?;
    if iters
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(malformed(
            id,
            &path,
            "sample.iters must contain positive finite counts",
        ));
    }
    if times.iter().any(|value| !value.is_finite()) {
        return Err(malformed(id, &path, "sample.times must be finite"));
    }

    Ok(())
}

/// Reject sample arrays that are too short or of unequal length.
fn validate_sample_lengths(
    id: &str,
    path: &Path,
    iters: usize,
    times: usize,
) -> Result<(), BaselineError> {
    if iters >= 2 && iters == times {
        return Ok(());
    }

    Err(malformed(
        id,
        path,
        format!(
            "sample.iters and sample.times must have at least two equal-length entries, \
             found {iters} and {times}"
        ),
    ))
}

/// Read one measurement file, naming it when it cannot be read.
fn read_measurement(path: &Path) -> Result<Vec<u8>, BaselineError> {
    fs::read(path).map_err(|source| BaselineError::Read {
        path: path.to_path_buf(),
        source,
        remedy: "delete the malformed baseline and rerun the save step",
    })
}
