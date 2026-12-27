//! Judge the instruction counts Gungraun recorded for the counted kernels.
//!
//! The counted tier is the benchmark gate's pass or fail signal (ADR 0022).
//! `gungraun-runner` writes one `summary.json` per benchmark, holding the new
//! instruction count and, where the reference baseline exists, the old one.
//! This module applies a per-benchmark tolerance to the relative change and
//! writes the same [`BaselineVerdict`] the wall-time lane writes, so both
//! tiers share evidence and exit codes.

use std::collections::{BTreeMap, BTreeSet};

use mockable::{DefaultEnv, Env};

use super::args::CountsArgs;
use super::runner::write_step_summary;
use super::verdict::{BaselineVerdict, CaseClass, CaseVerdict};
use super::{BaselineError, Outcome};

mod summary;
mod tolerances;

pub use tolerances::Tolerances;

/// Baseline name under which the reference revision is measured.
///
/// Gungraun accepts only letters, digits and underscores here.
pub const REFERENCE_BASELINE: &str = "ci_reference";

/// Bench name recorded in the counted tier's verdicts.
pub const COUNTS_BENCH: &str = "instruction_counts";

/// Run `counts` and write the verdict.
///
/// # Errors
///
/// Returns an error when the summaries or tolerances cannot be read, or the
/// verdict cannot be written. A regression is reported in the verdict, not as
/// an error.
pub fn run_counts(args: &CountsArgs) -> Result<BaselineVerdict, BaselineError> {
    run_counts_with_env(args, &DefaultEnv)
}

/// Run `counts` against an injected environment.
///
/// # Errors
///
/// As [`run_counts`].
pub fn run_counts_with_env(
    args: &CountsArgs,
    env: &dyn Env,
) -> Result<BaselineVerdict, BaselineError> {
    let tolerances = Tolerances::read(&args.tolerances)?;
    let measured = summary::read_all(&args.gungraun_home)?;
    let referenced = summary::reference_ids(&args.gungraun_home)?;
    tolerances.require_exactly(measured.keys().map(String::as_str), &args.tolerances)?;

    let mut verdict = judge(&tolerances, &measured, &referenced);
    verdict
        .reference_revision
        .clone_from(&args.reference_revision);
    verdict.current_revision.clone_from(&args.current_revision);
    verdict.write(&args.verdict)?;
    if let Err(error) = write_step_summary(&verdict, env) {
        tracing::warn!(
            error = %error,
            "could not append the verdict to GITHUB_STEP_SUMMARY",
        );
    }

    Ok(verdict)
}

/// Apply the tolerances to every measured and referenced benchmark.
fn judge(
    tolerances: &Tolerances,
    measured: &BTreeMap<String, summary::Counts>,
    referenced: &BTreeSet<String>,
) -> BaselineVerdict {
    let mut verdict = BaselineVerdict::started(COUNTS_BENCH, tolerances.default_fraction());
    verdict.stage = String::from("classify");
    for (id, counts) in measured {
        match counts.reference {
            Some(reference) => {
                verdict.comparable_count += 1;
                verdict.cases.push(compared_case(
                    id,
                    counts.current,
                    reference,
                    tolerances.fraction(id),
                ));
            }
            None => verdict.cases.push(CaseVerdict::not_compared(
                id,
                CaseClass::NewUnverified,
                "no reference baseline for this benchmark",
            )),
        }
    }
    for id in referenced.iter().filter(|id| !measured.contains_key(*id)) {
        verdict.cases.push(CaseVerdict::not_compared(
            id,
            CaseClass::Removed,
            "no current measurement for this benchmark",
        ));
    }
    verdict.cases.sort_by(|left, right| left.id.cmp(&right.id));
    decide(&mut verdict);
    verdict
}

/// Set the outcome and reason from the classified cases.
fn decide(verdict: &mut BaselineVerdict) {
    let regressed = verdict.regressed_ids().join(", ");
    let (outcome, reason) = if verdict.comparable_count == 0 {
        (
            Outcome::Incomplete,
            Some(String::from(
                "no benchmark had both a current and a reference count",
            )),
        )
    } else if regressed.is_empty() {
        (Outcome::Pass, None)
    } else {
        (
            Outcome::Regression,
            Some(format!("instruction counts regressed: {regressed}")),
        )
    };
    verdict.outcome = outcome;
    verdict.reason = reason;
}

/// Classify one benchmark's relative change in instructions.
///
/// A change equal to the tolerance passes; only a larger one is a regression.
#[expect(
    clippy::float_arithmetic,
    clippy::cast_precision_loss,
    reason = "the policy is a fraction of an instruction count far below 2^52"
)]
fn compared_case(id: &str, current: u64, reference: u64, tolerance: f64) -> CaseVerdict {
    let change = (current as f64 - reference as f64) / reference as f64;
    let class = if change > tolerance {
        CaseClass::Regressed
    } else if change < -tolerance {
        CaseClass::Improved
    } else {
        CaseClass::WithinNoise
    };
    let mut case = CaseVerdict::classified(id, class, change, change);
    case.reason = Some(format!(
        "{current} instructions against {reference}; tolerance {tolerance}"
    ));
    case
}

#[cfg(test)]
mod tests;
