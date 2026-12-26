//! On-disk form of one mutation case.
//!
//! Holds only what the evaluator reads: vectors, parameters and the plan.
//! Floats are stored as their bit patterns, so a reload is exact. Generator
//! metadata is not stored; a reloaded fixture carries placeholders for it.
//! This format serves `case_record` alone and carries no compatibility promise.

use cap_std::fs_utf8::Dir;
use serde::{Deserialize, Serialize};

use crate::hnsw::tests::property::types::{
    DistributionMetadata, HnswFixture, HnswParamsSeed, MutationPlan, VectorDistribution,
};

/// File holding the input of the last case started.
pub(super) const LAST_CASE_FILE: &str = "last-case.json";

/// File holding the input of the first case that failed or was interrupted,
/// once a later case has started.
pub(super) const FIRST_FAILURE_FILE: &str = "first-failure.json";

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

/// Names the case to replay from `dir`: the first failure if one was set
/// aside, since proptest then ran smaller candidates, or else the last case.
pub(super) fn replayed_file(dir: &Dir) -> Result<&'static str, String> {
    let has_first_failure = dir
        .try_exists(FIRST_FAILURE_FILE)
        .map_err(|err| format!("cannot look for {FIRST_FAILURE_FILE}: {err}"))?;
    Ok(if has_first_failure {
        FIRST_FAILURE_FILE
    } else {
        LAST_CASE_FILE
    })
}

/// Reads the case to replay from `dir`, without writing anything there.
pub(super) fn load(dir: &Dir) -> Result<(HnswFixture, MutationPlan), String> {
    let file = replayed_file(dir)?;
    let text = dir
        .read_to_string(file)
        .map_err(|err| format!("cannot read {file}: {err}"))?;
    let case: RecordedCase =
        serde_json::from_str(&text).map_err(|err| format!("malformed {file}: {err}"))?;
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

#[cfg(test)]
#[path = "case_input_tests.rs"]
mod tests;
