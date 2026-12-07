//! Classification tests for confidence evidence and outcome precedence.

use rstest::rstest;
use tempfile::TempDir;

use super::{
    CaseLists, ChangeSpec, classify, stage_fixture, staged_fixture, write_baseline, write_change,
    write_change_with_confidence,
};
use crate::ci::benchmark_baseline::verdict::{error_exit_code, error_outcome};
use crate::ci::benchmark_baseline::{BaselineError, EXIT_INCOMPATIBLE, Outcome};

#[rstest]
fn a_different_confidence_level_is_incompatible(
    #[from(staged_fixture)] fixture: (TempDir, TempDir, TempDir),
) {
    let (reference, current, evidence) = fixture;
    stage_fixture(
        &reference,
        &current,
        &evidence,
        CaseLists {
            reference: &[("fixture/alpha", "fixture/alpha")],
            current: &[("fixture/alpha", "fixture/alpha")],
        },
    );
    // The interval itself is a clear regression; the confidence level, not
    // the magnitude, is what makes the comparison incompatible.
    write_change_with_confidence(
        current.path(),
        "fixture/alpha",
        ChangeSpec {
            lower: 0.30,
            upper: 0.45,
            confidence: 0.99,
        },
    );

    let verdict = classify(&evidence);

    assert_eq!(verdict.outcome, Outcome::Incompatible);
    let reason = verdict.reason.unwrap_or_default();
    assert!(reason.contains("confidence"), "{reason}");
}

#[rstest]
fn incompatible_evidence_takes_precedence_over_a_regression(
    #[from(staged_fixture)] fixture: (TempDir, TempDir, TempDir),
) {
    let (reference, current, evidence) = fixture;
    write_baseline(reference.path(), "fixture/beta", "ci-reference");
    write_baseline(current.path(), "fixture/beta", "ci-current");
    stage_fixture(
        &reference,
        &current,
        &evidence,
        CaseLists {
            reference: &[
                ("fixture/alpha", "fixture/alpha"),
                ("fixture/beta", "fixture/beta"),
            ],
            current: &[
                ("fixture/alpha", "fixture/alpha"),
                ("fixture/beta", "fixture/beta"),
            ],
        },
    );
    write_change(current.path(), "fixture/alpha", 0.30, 0.45);
    write_change_with_confidence(
        current.path(),
        "fixture/beta",
        ChangeSpec {
            lower: -0.01,
            upper: 0.01,
            confidence: 0.99,
        },
    );

    let verdict = classify(&evidence);

    assert_eq!(verdict.outcome, Outcome::Incompatible);
    assert_eq!(verdict.regressed_ids(), vec!["fixture/alpha"]);
}

#[test]
fn confidence_level_errors_map_to_incompatible_and_exit_three() {
    let error = BaselineError::ConfidenceLevel {
        id: "fixture/alpha".to_owned(),
        found: 0.99,
        expected: 0.95,
        remedy: "measure both revisions with the same confidence level",
    };

    assert_eq!(error_outcome(&error), Some(Outcome::Incompatible));
    assert_eq!(error_exit_code(&error), EXIT_INCOMPATIBLE);
}
