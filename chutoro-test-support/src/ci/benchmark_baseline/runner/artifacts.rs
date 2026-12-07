//! Write the evidence and comparison inputs a stage orchestrator produces.
//!
//! Keeping report and filter writes here leaves `runner` responsible for
//! ordering the stages, not for the files each stage leaves behind.

use std::path::Path;

use super::super::compatibility::Compatibility;
use super::super::preflight::PreflightReport;
use super::super::transfer::StageOutcome;
use super::super::verdict::{error_diagnostic, error_outcome};
use super::super::{BaselineDiagnostic, BaselineError, Outcome};

/// Record a staging failure in the preflight report and return the error.
pub(super) fn record_stage_failure(
    report: &mut PreflightReport,
    report_path: &Path,
    stage: &str,
    error: BaselineError,
) -> BaselineError {
    report.outcome = error_outcome(&error).unwrap_or(Outcome::Incomplete);
    report.reason = Some(error.to_string());
    let diagnostic = error_diagnostic(&error).with_stage(stage);
    report.diagnostics.push(diagnostic);
    // A failed evidence write must not mask the original failure, so the
    // write error is logged rather than returned.
    if let Err(write_error) = report.write(report_path) {
        tracing::warn!(
            path = %report_path.display(),
            error = %write_error,
            "could not write the preflight report for a failed stage",
        );
    }
    error
}

/// Record a successful transfer in the preflight report.
pub(super) fn record_success(
    report: &mut PreflightReport,
    compatibility: &Compatibility,
    outcome: &StageOutcome,
) {
    report.outcome = Outcome::Pass;
    report.comparable.clone_from(&compatibility.comparable);
    report
        .new_unverified
        .clone_from(&compatibility.new_unverified);
    report.removed.clone_from(&compatibility.removed);
    if !report.new_unverified.is_empty() {
        report.diagnostics.push(BaselineDiagnostic {
            stage: String::from("compatibility"),
            outcome: Outcome::Pass,
            id: None,
            path: None,
            expected: None,
            remedy: String::from(
                "save a reference baseline for these identifiers before relying on them",
            ),
            message: format!(
                "{} current-only identifier(s) were not compared",
                report.new_unverified.len()
            ),
        });
    }
    for case in &outcome.staged {
        tracing::debug!(
            id = %case.full_id,
            destination = %case.destination.display(),
            "staged reference baseline",
        );
    }
}

/// Write the emitted filter when the caller requested a filter file.
pub(super) fn write_stage_filter(path: Option<&Path>, filter: &str) -> Result<(), BaselineError> {
    path.map_or(Ok(()), |target| write_filter(target, filter))
}

/// Write the comparison filter, appending a newline for shell substitution.
fn write_filter(path: &Path, filter: &str) -> Result<(), BaselineError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| BaselineError::Write {
            path: parent.to_path_buf(),
            source,
            remedy: "ensure the evidence directory is writable",
        })?;
    }

    std::fs::write(path, format!("{filter}\n")).map_err(|source| BaselineError::Write {
        path: path.to_path_buf(),
        source,
        remedy: "ensure the evidence directory is writable",
    })
}
