//! Per-benchmark tolerances for instruction-count changes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Deserialize;

use super::super::BaselineError;

/// The fraction by which each benchmark's instruction count may grow.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Tolerances {
    /// Fraction recorded as the verdict's threshold.
    default: f64,
    /// Fraction for each benchmark id.
    benchmarks: BTreeMap<String, f64>,
}

impl Tolerances {
    /// Read and validate a tolerance file.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read or parsed, or a tolerance
    /// is not a finite positive fraction.
    pub fn read(path: &Path) -> Result<Self, BaselineError> {
        let text = std::fs::read_to_string(path).map_err(|source| BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "pass the tolerance file that lists the counted benchmarks",
        })?;
        let tolerances: Self =
            toml::from_str(&text).map_err(|error| unusable(path, error.to_string()))?;
        let is_fraction = |value: &f64| value.is_finite() && *value > 0.0;
        if !std::iter::once(&tolerances.default)
            .chain(tolerances.benchmarks.values())
            .all(is_fraction)
        {
            return Err(unusable(
                path,
                String::from("every tolerance must be a finite positive fraction"),
            ));
        }
        Ok(tolerances)
    }

    /// Return the file's default fraction.
    #[must_use]
    pub const fn default_fraction(&self) -> f64 {
        self.default
    }

    /// Return one benchmark's fraction, or the default when it has none.
    #[must_use]
    pub fn fraction(&self, id: &str) -> f64 {
        self.benchmarks.get(id).copied().unwrap_or(self.default)
    }

    /// Require the file to list exactly the measured benchmarks.
    ///
    /// # Errors
    ///
    /// Returns an error naming each benchmark without a documented tolerance
    /// and each entry that matches no benchmark.
    pub(super) fn require_exactly<'a>(
        &self,
        measured: impl Iterator<Item = &'a str>,
        path: &Path,
    ) -> Result<(), BaselineError> {
        let found: BTreeSet<&str> = measured.collect();
        let listed: BTreeSet<&str> = self.benchmarks.keys().map(String::as_str).collect();
        let differences: Vec<&str> = found.symmetric_difference(&listed).copied().collect();
        if differences.is_empty() {
            return Ok(());
        }
        Err(unusable(
            path,
            format!(
                "these benchmarks are measured or listed but not both: {}",
                differences.join(", ")
            ),
        ))
    }
}

/// Build the error for a tolerance file the policy cannot use.
fn unusable(path: &Path, reason: String) -> BaselineError {
    BaselineError::InstructionCounts {
        path: path.to_path_buf(),
        reason,
        remedy: "give every counted benchmark one tolerance, and no others",
    }
}
