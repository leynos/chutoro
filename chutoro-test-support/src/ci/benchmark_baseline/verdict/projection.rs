//! Project failures onto lane outcomes, exit codes, and diagnostics.
//!
//! [`BaselineError`] records failure facts and their remedy; which lane outcome
//! a failure contributes, and the process exit code that follows, is policy
//! owned by the verdict layer. Keeping the mapping here leaves the error type
//! free of lane semantics.

use std::path::PathBuf;

use super::{BaselineDiagnostic, BaselineError, Outcome};
use crate::ci::benchmark_baseline::{EXIT_USAGE, exit_code};

/// Return the outcome this failure contributes to a verdict.
///
/// Usage errors return `None` because they never produce a verdict.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::{
///     BaselineError, Outcome, verdict::error_outcome,
/// };
///
/// let error = BaselineError::Usage {
///     message: "missing subcommand".to_owned(),
///     remedy: "run with --help".into(),
/// };
/// assert_eq!(error_outcome(&error), None);
/// ```
#[must_use]
pub const fn error_outcome(error: &BaselineError) -> Option<Outcome> {
    match error {
        BaselineError::Incompatible { .. }
        | BaselineError::Schema { .. }
        | BaselineError::OverlappingPaths(_)
        | BaselineError::ConfidenceLevel { .. } => Some(Outcome::Incompatible),
        BaselineError::NoReference { .. } => Some(Outcome::NoReference),
        BaselineError::Usage { .. } => None,
        BaselineError::OutputRoot { .. }
        | BaselineError::MetadataCommand { .. }
        | BaselineError::MetadataMissingTarget { .. }
        | BaselineError::MetadataJson { .. }
        | BaselineError::ToolVersion { .. }
        | BaselineError::WorkspaceManifest { .. }
        | BaselineError::Read { .. }
        | BaselineError::Write { .. }
        | BaselineError::Remove { .. }
        | BaselineError::Parse { .. }
        | BaselineError::Serialize { .. }
        | BaselineError::DuplicateId { .. }
        | BaselineError::UnsafeRelativePath { .. }
        | BaselineError::MissingRequiredFile { .. }
        | BaselineError::MalformedMeasurement { .. }
        | BaselineError::StaleBaseline { .. }
        | BaselineError::EmptyComparable { .. }
        | BaselineError::StageCopy { .. }
        | BaselineError::MissingChange { .. }
        | BaselineError::MalformedChange { .. }
        | BaselineError::InvertedInterval { .. }
        | BaselineError::NonFiniteInterval { .. }
        | BaselineError::InvalidThreshold { .. }
        | BaselineError::InstructionCounts { .. } => Some(Outcome::Incomplete),
    }
}

/// Return the helper exit code for this failure.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::{
///     BaselineError, EXIT_USAGE, verdict::error_exit_code,
/// };
///
/// let error = BaselineError::Usage {
///     message: "missing subcommand".to_owned(),
///     remedy: "run with --help".into(),
/// };
/// assert_eq!(error_exit_code(&error), EXIT_USAGE);
/// ```
#[must_use]
pub fn error_exit_code(error: &BaselineError) -> i32 {
    error_outcome(error).map_or(EXIT_USAGE, exit_code)
}

/// Convert the failure into a serializable diagnostic.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::{
///     BaselineError, verdict::error_diagnostic,
/// };
///
/// let error = BaselineError::NoReference {
///     reason: "shallow",
///     remedy: "fetch two commits".into(),
/// };
/// assert_eq!(error_diagnostic(&error).stage, "unset");
/// ```
#[must_use]
pub fn error_diagnostic(error: &BaselineError) -> BaselineDiagnostic {
    let (id, path, expected) = diagnostic_location(error);
    BaselineDiagnostic {
        stage: "unset".to_owned(),
        outcome: error_outcome(error).unwrap_or(Outcome::Incomplete),
        id,
        path,
        expected,
        remedy: remedy(error).to_owned(),
        message: error.to_string(),
    }
}

/// Return the identifier, path, and expectation named by this failure.
fn diagnostic_location(error: &BaselineError) -> (Option<String>, Option<PathBuf>, Option<String>) {
    match error {
        BaselineError::Read { path, .. }
        | BaselineError::WorkspaceManifest { path, .. }
        | BaselineError::Write { path, .. }
        | BaselineError::Remove { path, .. }
        | BaselineError::Parse { path, .. }
        | BaselineError::Serialize { path, .. }
        | BaselineError::StaleBaseline { path, .. }
        | BaselineError::InstructionCounts { path, .. } => (None, Some(path.clone()), None),

        BaselineError::MetadataCommand { workspace, .. }
        | BaselineError::MetadataMissingTarget { workspace, .. }
        | BaselineError::MetadataJson { workspace, .. } => (None, Some(workspace.clone()), None),
        BaselineError::DuplicateId { id, first, .. } => {
            (Some(id.clone()), Some(first.clone()), None)
        }
        BaselineError::UnsafeRelativePath { manifest, id, .. } => {
            (Some(id.clone()), Some(manifest.clone()), None)
        }
        BaselineError::MissingRequiredFile { id, path, .. }
        | BaselineError::MalformedMeasurement { id, path, .. }
        | BaselineError::MissingChange { id, path, .. }
        | BaselineError::MalformedChange { id, path, .. } => {
            (Some(id.clone()), Some(path.clone()), None)
        }
        BaselineError::StageCopy {
            id,
            source_directory,
            destination_directory,
            ..
        } => (
            Some(id.clone()),
            Some(destination_directory.clone()),
            Some(source_directory.display().to_string()),
        ),
        BaselineError::ConfidenceLevel { id, expected, .. } => {
            (Some(id.clone()), None, Some(expected.to_string()))
        }
        BaselineError::InvertedInterval { id, .. }
        | BaselineError::NonFiniteInterval { id, .. } => (Some(id.clone()), None, None),
        BaselineError::EmptyComparable { .. } => (
            None,
            None,
            Some("at least one shared benchmark id".to_owned()),
        ),
        BaselineError::OverlappingPaths(detail) => (
            Some(detail.id.clone()),
            Some(detail.path.clone()),
            Some(detail.directory.display().to_string()),
        ),
        // An incompatibility's message names both values; the field is not an
        // expectation that the reference value satisfies, since support and
        // distinct-name checks reject the reference itself.
        BaselineError::Incompatible { .. }
        | BaselineError::Schema { .. }
        | BaselineError::OutputRoot { .. }
        | BaselineError::ToolVersion { .. }
        | BaselineError::NoReference { .. }
        | BaselineError::Usage { .. }
        | BaselineError::InvalidThreshold { .. } => (None, None, None),
    }
}

/// Return the remedy attached to this failure.
fn remedy(error: &BaselineError) -> &'static str {
    match error {
        BaselineError::OutputRoot { remedy, .. }
        | BaselineError::MetadataCommand { remedy, .. }
        | BaselineError::MetadataMissingTarget { remedy, .. }
        | BaselineError::MetadataJson { remedy, .. }
        | BaselineError::ToolVersion { remedy, .. }
        | BaselineError::WorkspaceManifest { remedy, .. }
        | BaselineError::Read { remedy, .. }
        | BaselineError::Write { remedy, .. }
        | BaselineError::Remove { remedy, .. }
        | BaselineError::Parse { remedy, .. }
        | BaselineError::Serialize { remedy, .. }
        | BaselineError::Schema { remedy, .. }
        | BaselineError::DuplicateId { remedy, .. }
        | BaselineError::UnsafeRelativePath { remedy, .. }
        | BaselineError::MissingRequiredFile { remedy, .. }
        | BaselineError::MalformedMeasurement { remedy, .. }
        | BaselineError::StaleBaseline { remedy, .. }
        | BaselineError::EmptyComparable { remedy, .. }
        | BaselineError::Incompatible { remedy, .. }
        | BaselineError::StageCopy { remedy, .. }
        | BaselineError::MissingChange { remedy, .. }
        | BaselineError::MalformedChange { remedy, .. }
        | BaselineError::ConfidenceLevel { remedy, .. }
        | BaselineError::InvertedInterval { remedy, .. }
        | BaselineError::NonFiniteInterval { remedy, .. }
        | BaselineError::InvalidThreshold { remedy, .. }
        | BaselineError::NoReference { remedy, .. }
        | BaselineError::InstructionCounts { remedy, .. }
        | BaselineError::Usage { remedy, .. } => remedy,
        BaselineError::OverlappingPaths(detail) => detail.remedy,
    }
}
