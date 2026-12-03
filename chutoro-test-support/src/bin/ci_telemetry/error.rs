//! The binary's error type and exit-code policy.
//!
//! A usage error exits 2 so a workflow miswire is distinguishable from a data
//! problem. Every other failure exits 1. The messages never echo a value from
//! an artefact, and paths are printed with debug escaping so a newline in an
//! artefact name cannot forge a workflow command on the runner's stderr.

use thiserror::Error;

use chutoro_test_support::ci::ci_telemetry::inventory::InventoryError;
use chutoro_test_support::ci::ci_telemetry::normalize::NormalizeError;
use chutoro_test_support::ci::ci_telemetry::rest::RestError;
use chutoro_test_support::ci::ci_telemetry::series::SeriesError;

/// A failure in one CLI invocation.
#[derive(Debug, Error)]
pub enum CliError {
    /// The command line is wrong.
    #[error("usage error: {0}")]
    Usage(&'static str),
    /// An input file could not be read.
    #[error("cannot read {path:?}: {source}")]
    Read {
        /// Path supplied on the command line.
        path: String,
        /// Underlying filesystem failure.
        #[source]
        source: std::io::Error,
    },
    /// An output file could not be written.
    #[error("cannot write {path:?}: {source}")]
    Write {
        /// Path supplied on the command line.
        path: String,
        /// Underlying filesystem failure.
        #[source]
        source: std::io::Error,
    },
    /// An input was readable but not in the expected bounded form.
    #[error("invalid input: {0}")]
    Input(&'static str),
    /// The REST run payload was invalid.
    #[error(transparent)]
    Rest(#[from] RestError),
    /// The lane inventory was invalid.
    #[error(transparent)]
    Inventory(#[from] InventoryError),
    /// The join could not be performed.
    #[error(transparent)]
    Normalize(#[from] NormalizeError),
    /// The series query was invalid.
    #[error(transparent)]
    Series(#[from] SeriesError),
    /// JSON serialization failed.
    #[error("cannot serialize the output: {0}")]
    Serialize(#[from] serde_json::Error),
}

impl CliError {
    /// Return the process exit code this failure requires.
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_) => 2,
            Self::Read { .. }
            | Self::Write { .. }
            | Self::Input(_)
            | Self::Rest(_)
            | Self::Inventory(_)
            | Self::Normalize(_)
            | Self::Series(_)
            | Self::Serialize(_) => 1,
        }
    }
}

/// Wrap a filesystem read failure with the path that produced it.
pub fn read_error(path: &std::path::Path, source: std::io::Error) -> CliError {
    CliError::Read {
        path: path.display().to_string(),
        source,
    }
}

/// Wrap a filesystem write failure with the path that produced it.
pub fn write_error(path: &std::path::Path, source: std::io::Error) -> CliError {
    CliError::Write {
        path: path.display().to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the diagnostic boundary.

    use super::*;

    #[test]
    fn a_path_with_a_newline_is_escaped() {
        let error = CliError::Read {
            path: "lane\n::error::forged".to_owned(),
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
        };
        let rendered = error.to_string();
        assert!(!rendered.contains('\n'), "the path must not add a line");
        assert!(rendered.contains("\\n"), "the newline must be visible");
    }

    #[test]
    fn a_usage_error_names_its_reason() {
        let error = CliError::Usage("a required option is missing");
        assert_eq!(
            error.to_string(),
            "usage error: a required option is missing"
        );
    }
}
