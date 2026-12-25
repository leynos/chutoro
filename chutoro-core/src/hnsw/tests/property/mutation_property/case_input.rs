//! On-disk form of one mutation case, and its replay.
//!
//! Holds only what the evaluator reads: vectors, parameters and the plan.
//! Floats are stored as their bit patterns, so a reload is exact. Generator
//! metadata is not stored; a reloaded fixture carries placeholders for it.
//! This format serves `case_record` alone and carries no compatibility promise.

use std::{
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::Duration,
};

use cap_std::{ambient_authority, fs_utf8::Dir, fs_utf8::camino::Utf8Path};
use proptest::test_runner::{TestCaseError, TestCaseResult};
use serde::{Deserialize, Serialize};

use super::{phase::Unobserved, run_mutation_property};
use crate::hnsw::tests::property::types::{
    DistributionMetadata, HnswFixture, HnswParamsSeed, MutationPlan, VectorDistribution,
};

/// File holding the input of the last case started.
pub(super) const LAST_CASE_FILE: &str = "last-case.json";

/// File holding the input of the first case that failed or was interrupted,
/// once a later case has started.
pub(super) const FIRST_FAILURE_FILE: &str = "first-failure.json";

/// How often a replay repeats its case. Insertion staging iterates a hash map
/// (#570), so each attempt may build a different graph from the same input.
pub(super) const REPLAY_ATTEMPTS: usize = 20;

/// Limit for a whole replay: the weekly lane's ten seconds for each attempt.
pub(super) const REPLAY_LIMIT: Duration = Duration::from_secs(200);

const REPLAY_STACK_BYTES: usize = 96 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct RecordedCase {
    vectors: Vec<Vec<u32>>,
    params: HnswParamsSeed,
    plan: MutationPlan,
}

/// Serializes one case to its JSON form.
pub(super) fn encode(fixture: &HnswFixture, plan: &MutationPlan) -> serde_json::Result<Vec<u8>> {
    let vectors = fixture
        .vectors
        .iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect();
    serde_json::to_vec(&RecordedCase {
        vectors,
        params: fixture.params.clone(),
        plan: plan.clone(),
    })
}

/// Names the case to replay from `directory`: the first failure if one was set
/// aside, since proptest then ran smaller candidates, or else the last case.
pub(super) fn replayed_file(directory: &Utf8Path) -> Result<&'static str, String> {
    let has_first_failure = Dir::open_ambient_dir(directory, ambient_authority())
        .and_then(|dir| dir.try_exists(FIRST_FAILURE_FILE))
        .map_err(|err| format!("cannot read {directory}: {err}"))?;
    Ok(if has_first_failure {
        FIRST_FAILURE_FILE
    } else {
        LAST_CASE_FILE
    })
}

/// Reads the case to replay from `directory`, without writing anything there.
pub(super) fn load(directory: &Utf8Path) -> Result<(HnswFixture, MutationPlan), String> {
    let file = replayed_file(directory)?;
    let text = Dir::open_ambient_dir(directory, ambient_authority())
        .and_then(|dir| dir.read_to_string(file))
        .map_err(|err| format!("cannot read {directory}/{file}: {err}"))?;
    let case: RecordedCase = serde_json::from_str(&text)
        .map_err(|err| format!("malformed {directory}/{file}: {err}"))?;
    let fixture = HnswFixture {
        // Placeholders: the evaluator reads neither field.
        distribution: VectorDistribution::Uniform,
        metadata: DistributionMetadata::Uniform { bound: 0.0 },
        vectors: case
            .vectors
            .into_iter()
            .map(|row| row.into_iter().map(f32::from_bits).collect())
            .collect(),
        params: case.params,
    };
    Ok((fixture, case.plan))
}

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
pub(super) fn replay(directory: &Utf8Path, limit: Duration) -> Result<ReplayReport, String> {
    replay_with(directory, limit, |fixture, plan| {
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
    directory: &Utf8Path,
    limit: Duration,
    evaluate: impl FnMut(&HnswFixture, &MutationPlan) -> TestCaseResult + Send + 'static,
) -> Result<ReplayReport, String> {
    let (fixture, plan) = load(directory)?;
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
#[path = "case_input_tests.rs"]
mod tests;
