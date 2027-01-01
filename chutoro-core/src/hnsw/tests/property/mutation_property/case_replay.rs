//! Replay of a recorded case, for investigating a stopped or failed batch.
//!
//! `case_input` reads the case; this module decides how often to run it, for
//! how long, and how to report the result. It never writes to the record.

use std::{
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::Duration,
};

use cap_std::fs_utf8::Dir;
use proptest::test_runner::{TestCaseError, TestCaseResult};

use super::{case_input::load, phase::Unobserved, run_mutation_property};
use crate::hnsw::tests::property::types::{HnswFixture, MutationPlan};

/// How often a replay repeats its case. Insertion staging iterates a hash map
/// (#570), so each attempt may build a different graph from the same input.
pub(super) const REPLAY_ATTEMPTS: usize = 20;

/// Limit for a whole replay: the weekly lane's ten seconds for each attempt.
pub(super) const REPLAY_LIMIT: Duration = Duration::from_secs(200);

const REPLAY_STACK_BYTES: usize = 96 * 1024 * 1024;

/// How the attempts of a replay ended, when none failed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ReplayReport {
    pub(super) passed: usize,
    pub(super) rejected: usize,
}

/// Runs the recorded case [`REPLAY_ATTEMPTS`] times, within `limit` overall.
///
/// Returns an error at the first failure or panic, when the limit expires, or
/// when every attempt was rejected and so checked nothing. Nothing is recorded,
/// so the evidence being read is never overwritten.
pub(super) fn replay(dir: &Dir, limit: Duration) -> Result<ReplayReport, String> {
    replay_with(dir, limit, |fixture, plan| {
        run_mutation_property(fixture, plan, &Unobserved)
    })
}

/// Implements [`replay`] with an injected evaluator, so tests can choose how
/// an attempt ends.
///
/// The attempts run on their own thread, with the stack the property itself
/// uses. A thread cannot be stopped, so one that outlives the limit is left
/// behind and ends with the test process.
pub(super) fn replay_with(
    dir: &Dir,
    limit: Duration,
    evaluate: impl FnMut(&HnswFixture, &MutationPlan) -> TestCaseResult + Send + 'static,
) -> Result<ReplayReport, String> {
    let (fixture, plan) = load(dir)?;
    let (sender, receiver) = mpsc::channel();
    thread::Builder::new()
        .stack_size(REPLAY_STACK_BYTES)
        .spawn(move || {
            // The receiver is gone only once the limit has expired.
            drop(sender.send(run_attempts(&fixture, &plan, evaluate)));
        })
        .map_err(|err| format!("cannot start the replay: {err}"))?;
    match receiver.recv_timeout(limit) {
        Ok(result) => result,
        Err(RecvTimeoutError::Timeout) => Err(format!("replay did not finish within {limit:?}")),
        Err(RecvTimeoutError::Disconnected) => Err("a replay attempt panicked".to_owned()),
    }
}

fn run_attempts(
    fixture: &HnswFixture,
    plan: &MutationPlan,
    mut evaluate: impl FnMut(&HnswFixture, &MutationPlan) -> TestCaseResult,
) -> Result<ReplayReport, String> {
    let mut report = ReplayReport::default();
    for attempt in 1..=REPLAY_ATTEMPTS {
        match evaluate(fixture, plan) {
            Ok(()) => report.passed += 1,
            Err(TestCaseError::Reject(_)) => report.rejected += 1,
            Err(TestCaseError::Fail(reason)) => {
                return Err(format!(
                    "attempt {attempt} of {REPLAY_ATTEMPTS} failed: {reason}"
                ));
            }
        }
    }
    if report.passed == 0 {
        return Err("every attempt was rejected, so the replay checked nothing".to_owned());
    }
    Ok(report)
}

#[cfg(test)]
#[path = "case_replay_tests.rs"]
mod tests;
