//! On-disk form of one mutation case, and its replay.
//!
//! Holds only what the evaluator reads: vectors, parameters and the plan.
//! Floats are stored as their bit patterns, so a reload is exact. Generator
//! metadata is not stored; a reloaded fixture carries placeholders for it.
//! This format serves `case_record` alone and carries no compatibility promise.

use cap_std::{ambient_authority, fs_utf8::Dir, fs_utf8::camino::Utf8Path};
use proptest::test_runner::TestCaseError;
use serde::{Deserialize, Serialize};

use super::{case_record::CaseRecorder, run_mutation_property};
use crate::hnsw::tests::property::types::{
    DistributionMetadata, HnswFixture, HnswParamsSeed, MutationPlan, VectorDistribution,
};

/// File holding the input of the last case started.
pub(super) const LAST_CASE_FILE: &str = "last-case.json";

/// How often a replay repeats its case. Insertion staging iterates a hash map
/// (#570), so each attempt may build a different graph from the same input.
pub(super) const REPLAY_ATTEMPTS: usize = 20;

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

/// Reads the recorded case from `directory`, without writing anything there.
pub(super) fn load(directory: &Utf8Path) -> Result<(HnswFixture, MutationPlan), String> {
    let text = Dir::open_ambient_dir(directory, ambient_authority())
        .and_then(|dir| dir.read_to_string(LAST_CASE_FILE))
        .map_err(|err| format!("cannot read {directory}/{LAST_CASE_FILE}: {err}"))?;
    let case: RecordedCase = serde_json::from_str(&text)
        .map_err(|err| format!("malformed {directory}/{LAST_CASE_FILE}: {err}"))?;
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

/// Runs the recorded case [`REPLAY_ATTEMPTS`] times, stopping at a failure.
///
/// Recording stays disabled, so the evidence being read is never overwritten.
pub(super) fn replay(directory: &Utf8Path) -> Result<(), String> {
    let (fixture, plan) = load(directory)?;
    let recorder = CaseRecorder::disabled();
    for attempt in 1..=REPLAY_ATTEMPTS {
        if let Err(TestCaseError::Fail(reason)) = run_mutation_property(&fixture, &plan, &recorder)
        {
            return Err(format!(
                "attempt {attempt} of {REPLAY_ATTEMPTS} failed: {reason}"
            ));
        }
    }
    Ok(())
}
