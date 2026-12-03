//! Classify Criterion's relative change estimates against a regression policy.
//!
//! Criterion writes `change/estimates.json` for each compared identifier. Its
//! `mean` entry holds the relative change and a confidence interval. Criterion
//! itself reports a change as significant using a t-test and a noise
//! threshold; that judgement is not a policy, so this module applies an
//! explicit rule instead: only a mean-change interval that lies wholly above
//! the threshold is a regression. An interval that straddles the threshold is
//! within noise, because the evidence does not exclude either side.

use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::verdict::CaseClass;
use super::{BaselineError, REQUIRED_CONFIDENCE_LEVEL};

/// The confidence interval Criterion recorded for one estimate.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct Estimate {
    /// Confidence level the interval was computed at.
    pub confidence_interval: ConfidenceInterval,
    /// Point estimate of the relative change.
    pub point_estimate: f64,
}

/// One confidence interval from a Criterion estimate.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct ConfidenceInterval {
    /// Confidence level the interval was computed at.
    pub confidence_level: f64,
    /// Lower bound of the interval.
    pub lower_bound: f64,
    /// Upper bound of the interval.
    pub upper_bound: f64,
}

/// The subset of Criterion's `change/estimates.json` this helper reads.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
pub struct ChangeEstimates {
    /// Relative change in the mean.
    pub mean: Estimate,
}

/// Classification of one interval under the configured threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Classification {
    /// Verdict class assigned to the identifier.
    pub class: CaseClass,
    /// Lower bound of the mean change interval.
    pub lower_bound: f64,
    /// Upper bound of the mean change interval.
    pub upper_bound: f64,
}

/// Classify a mean change interval under a two-sided threshold.
///
/// A lower bound strictly above the input's threshold is a regression; an
/// upper bound strictly below its negation is an improvement; anything else
/// is within noise.
///
/// # Errors
///
/// Returns [`IntervalError`] when a bound is not finite, when the bounds are
/// inverted, or when the threshold is not a finite positive fraction.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::classification::{
///     IntervalInput, classify_interval,
/// };
/// use chutoro_test_support::ci::benchmark_baseline::CaseClass;
///
/// let input = IntervalInput {
///     lower_bound: 0.12,
///     upper_bound: 0.30,
///     threshold: 0.05,
/// };
/// let regressed = classify_interval(input).expect("ordered interval");
/// assert_eq!(regressed.class, CaseClass::Regressed);
///
/// let noise = classify_interval(IntervalInput {
///     lower_bound: -0.01,
///     upper_bound: 0.20,
///     threshold: 0.05,
/// })
/// .expect("ordered interval");
/// assert_eq!(noise.class, CaseClass::WithinNoise);
/// ```
pub fn classify_interval(input: IntervalInput) -> Result<Classification, IntervalError> {
    validate_interval(input)?;
    let class = classify_valid(input);

    Ok(Classification {
        class,
        lower_bound: input.lower_bound,
        upper_bound: input.upper_bound,
    })
}

/// The fractional mean-change interval and threshold the policy judges.
///
/// Grouping the three fractions in one named value keeps the policy's
/// arguments a single domain object rather than positional primitives that a
/// caller can transpose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalInput {
    /// Lower bound of the mean change interval.
    pub lower_bound: f64,
    /// Upper bound of the mean change interval.
    pub upper_bound: f64,
    /// Fraction above which a lower bound is a regression.
    pub threshold: f64,
}

/// An interval that cannot be classified.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum IntervalError {
    /// The bounds are inverted.
    #[error("interval bounds are inverted ({lower_bound} > {upper_bound})")]
    Inverted {
        /// Lower bound as supplied.
        lower_bound: f64,
        /// Upper bound as supplied.
        upper_bound: f64,
    },
    /// A bound or the threshold is not finite.
    #[error("interval bound or threshold is not finite")]
    NonFinite {
        /// Lower bound as supplied.
        lower_bound: f64,
        /// Upper bound as supplied.
        upper_bound: f64,
        /// Threshold as supplied.
        threshold: f64,
    },
    /// The threshold is not a positive fraction.
    #[error("threshold {threshold} is not a finite positive fraction")]
    Threshold {
        /// Threshold as supplied.
        threshold: f64,
    },
}

/// The relative change and interval recorded for one identifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaseChange {
    /// Change estimates read from `change/estimates.json`.
    pub estimates: ChangeEstimates,
}

impl CaseChange {
    /// Classify this identifier's mean change interval.
    ///
    /// # Errors
    ///
    /// Returns an error when the interval used a different confidence level or
    /// when its bounds are inverted.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_test_support::ci::benchmark_baseline::classification::{
    ///     CaseChange, ChangeEstimates, Classification, ConfidenceInterval, Estimate,
    /// };
    /// use chutoro_test_support::ci::benchmark_baseline::CaseClass;
    ///
    /// let change = CaseChange {
    ///     estimates: ChangeEstimates {
    ///         mean: Estimate {
    ///             confidence_interval: ConfidenceInterval {
    ///                 confidence_level: 0.95,
    ///                 lower_bound: 0.30,
    ///                 upper_bound: 0.40,
    ///             },
    ///             point_estimate: 0.35,
    ///         },
    ///     },
    /// };
    /// let classification = change.classify("fixture/alpha", 0.05).expect("valid interval");
    /// assert_eq!(classification.class, CaseClass::Regressed);
    /// ```
    pub fn classify(&self, id: &str, threshold: f64) -> Result<Classification, BaselineError> {
        let interval = self.estimates.mean.confidence_interval;
        require_confidence_level(id, interval.confidence_level)?;
        classify_interval(IntervalInput {
            lower_bound: interval.lower_bound,
            upper_bound: interval.upper_bound,
            threshold,
        })
        .map_err(|error| match error {
            IntervalError::Inverted {
                lower_bound,
                upper_bound,
            } => BaselineError::InvertedInterval {
                id: id.to_owned(),
                lower: lower_bound,
                upper: upper_bound,
                remedy: "delete the malformed change estimates and rerun the comparison",
            },
            IntervalError::NonFinite { .. } => BaselineError::NonFiniteInterval {
                id: id.to_owned(),
                remedy: "delete the malformed change estimates and rerun the comparison",
            },
            IntervalError::Threshold { threshold: invalid } => BaselineError::InvalidThreshold {
                threshold: invalid,
                remedy: "pass a finite positive --threshold fraction",
            },
        })
    }
}

/// Return whether every value is finite.
fn all_finite(values: [f64; 3]) -> bool {
    values.iter().all(|value| value.is_finite())
}

/// Reject an interval the policy cannot classify.
fn validate_interval(input: IntervalInput) -> Result<(), IntervalError> {
    // The threshold is a configured policy value, so a non-finite one is a
    // configuration error, not malformed evidence; report it separately.
    if !input.threshold.is_finite() || input.threshold <= 0.0 {
        return Err(IntervalError::Threshold {
            threshold: input.threshold,
        });
    }
    if !all_finite([input.lower_bound, input.upper_bound, input.threshold]) {
        return Err(IntervalError::NonFinite {
            lower_bound: input.lower_bound,
            upper_bound: input.upper_bound,
            threshold: input.threshold,
        });
    }
    if input.lower_bound > input.upper_bound {
        return Err(IntervalError::Inverted {
            lower_bound: input.lower_bound,
            upper_bound: input.upper_bound,
        });
    }

    Ok(())
}

/// Classify an interval whose bounds and threshold have already been validated.
#[expect(
    clippy::float_arithmetic,
    reason = "the policy is defined over Criterion's floating-point change interval"
)]
fn classify_valid(input: IntervalInput) -> CaseClass {
    let negative_threshold = -input.threshold;
    if input.lower_bound > input.threshold {
        CaseClass::Regressed
    } else if input.upper_bound < negative_threshold {
        CaseClass::Improved
    } else {
        CaseClass::WithinNoise
    }
}

/// Reject an estimate computed at a confidence level the policy did not assume.
#[expect(
    clippy::float_arithmetic,
    reason = "the confidence level is a float written by Criterion"
)]
fn require_confidence_level(id: &str, found: f64) -> Result<(), BaselineError> {
    let expected = REQUIRED_CONFIDENCE_LEVEL;
    let difference = (found - expected).abs();
    if difference < f64::EPSILON {
        return Ok(());
    }

    Err(BaselineError::ConfidenceLevel {
        id: id.to_owned(),
        found,
        expected,
        remedy: "compare with `--confidence-level 0.95`, the level this policy assumes",
    })
}

/// Read one identifier's change estimates from a Criterion output root.
///
/// # Errors
///
/// Returns an error when the comparison did not write change estimates, or
/// when they cannot be parsed.
///
/// # Examples
///
/// ```no_run
/// # use std::path::Path;
/// use chutoro_test_support::ci::benchmark_baseline::classification::read_case_change;
///
/// let change = read_case_change(
///     Path::new("target/criterion"),
///     "fixture/alpha",
///     "fixture/alpha",
/// )
/// .expect("the comparison wrote change estimates");
/// assert!(change.estimates.mean.point_estimate.is_finite());
/// ```
pub fn read_case_change(
    output_root: &Path,
    directory_name: &str,
    id: &str,
) -> Result<CaseChange, BaselineError> {
    let path = change_estimates_path(output_root, directory_name);
    let bytes = std::fs::read(&path).map_err(|source| match source.kind() {
        std::io::ErrorKind::NotFound => BaselineError::MissingChange {
            id: id.to_owned(),
            path: path.clone(),
            remedy: "compare with `--load-baseline` and `--baseline` so Criterion writes change estimates",
        },
        _ => BaselineError::Read {
            path: path.clone(),
            source,
            remedy: "check that the change estimates are readable",
        },
    })?;
    let estimates: ChangeEstimates =
        serde_json::from_slice(&bytes).map_err(|source| BaselineError::MalformedChange {
            id: id.to_owned(),
            path: path.clone(),
            source,
            remedy: "delete the malformed change estimates and rerun the comparison",
        })?;

    Ok(CaseChange { estimates })
}

/// Return the path Criterion writes change estimates to.
///
/// # Examples
///
/// ```
/// use std::path::Path;
/// use chutoro_test_support::ci::benchmark_baseline::classification::change_estimates_path;
///
/// assert_eq!(
///     change_estimates_path(Path::new("/criterion"), "fixture/alpha/n=1"),
///     Path::new("/criterion/fixture/alpha/n=1/change/estimates.json"),
/// );
/// ```
#[must_use]
pub fn change_estimates_path(output_root: &Path, directory_name: &str) -> PathBuf {
    output_root
        .join(directory_name)
        .join("change")
        .join("estimates.json")
}

#[cfg(test)]
mod tests;
