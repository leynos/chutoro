//! Test fixture loading utilities.
//!
//! Provides functions for loading test fixtures from embedded JSON files.

use serde::Deserialize;

use super::types::HnswParamsSeed;

#[derive(Deserialize)]
struct BootstrapVectors(Vec<Vec<f32>>);

/// Loads bootstrap uniform vectors from the embedded fixture file.
pub(super) fn load_bootstrap_uniform_vectors_from_fixture()
-> Result<Vec<Vec<f32>>, serde_json::Error> {
    const RAW: &str = include_str!("bootstrap_uniform_vectors.json");
    Ok(serde_json::from_str::<BootstrapVectors>(RAW)?.0)
}

/// Exact proptest counterexample recorded by issue #269.
///
/// The vectors and mutation plan are copied from the minimal failing input of
/// [run 35079377163], not regenerated from a seed: the shrinker's vector values
/// are what reproduce the bootstrap topology, and rebuilding them from the RNG
/// seed would silently change the regression.
///
/// [run 35079377163]: https://github.com/leynos/chutoro/actions/runs/35079377163
#[derive(Deserialize)]
pub(super) struct Issue269Fixture {
    /// Exact forty-vector manifold fixture from the shrunk counterexample.
    pub(super) vectors: Vec<Vec<f32>>,
    /// Construction parameters that produced the failing bootstrap.
    pub(super) params: Issue269Params,
    /// Initial-population hint and operations retained for provenance.
    pub(super) plan: Issue269Plan,
}

/// HNSW parameters recorded in the issue #269 counterexample.
#[derive(Deserialize)]
pub(super) struct Issue269Params {
    pub(super) max_connections: usize,
    pub(super) ef_construction: usize,
    pub(super) level_multiplier: f64,
    pub(super) max_level: usize,
    pub(super) rng_seed: u64,
}

impl Issue269Params {
    /// Converts the recorded parameters into the property suite's seed type.
    pub(super) fn to_seed(&self) -> HnswParamsSeed {
        HnswParamsSeed {
            max_connections: self.max_connections,
            ef_construction: self.ef_construction,
            level_multiplier: self.level_multiplier,
            max_level: self.max_level,
            rng_seed: self.rng_seed,
        }
    }
}

/// Mutation plan recorded alongside the issue #269 fixture.
#[derive(Deserialize)]
pub(super) struct Issue269Plan {
    /// Hint that selects the bootstrap population size.
    pub(super) initial_population_hint: u16,
    /// Operations the property run would have applied after bootstrap.
    pub(super) operations: Vec<Issue269Operation>,
}

/// One recorded mutation operation.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Issue269Operation {
    /// Insert the next available node selected by `slot_hint`.
    Add {
        /// Selection hint recorded by the shrinker.
        slot_hint: u16,
    },
    /// Delete an inserted node selected by `slot_hint`.
    Delete {
        /// Selection hint recorded by the shrinker.
        slot_hint: u16,
    },
    /// Replace the active parameters with the recorded seed.
    Reconfigure {
        /// Parameters recorded for the reconfiguration step.
        params: Issue269Params,
    },
}

/// Loads the exact issue #269 counterexample.
pub(super) fn load_issue_269_fixture() -> Result<Issue269Fixture, serde_json::Error> {
    const RAW: &str = include_str!("issue_269_manifold_bootstrap.json");
    serde_json::from_str(RAW)
}

#[cfg(test)]
mod tests {
    //! Provenance checks for the recorded issue #269 counterexample.

    use super::{Issue269Operation, Issue269Params, load_issue_269_fixture};

    /// Keeps the fixture's mutation plan tied to the recorded run.
    ///
    /// The bootstrap failure happens before the plan is applied, but the plan
    /// is part of the shrunk counterexample. Regenerating it from a seed would
    /// let it drift silently; this test fails if the recorded operations change.
    #[test]
    fn issue_269_fixture_preserves_the_recorded_plan() {
        let fixture = load_issue_269_fixture().expect("issue #269 fixture should parse");
        assert_eq!(
            fixture.plan.operations.len(),
            11,
            "the fixture should retain every operation from the shrunk plan",
        );
        assert!(
            matches!(
                fixture.plan.operations.first(),
                Some(Issue269Operation::Delete { slot_hint: 25413 })
            ),
            "the first recorded operation should remain the shrunk deletion",
        );
        assert!(
            matches!(
                fixture.plan.operations.get(1),
                Some(Issue269Operation::Reconfigure {
                    params: Issue269Params {
                        max_connections: 32,
                        ef_construction: 128,
                        max_level: 11,
                        rng_seed: 1_131_765_490_576_706_353,
                        ..
                    },
                })
            ),
            "the first recorded reconfiguration should remain unchanged",
        );
        assert!(
            matches!(
                fixture.plan.operations.get(2),
                Some(Issue269Operation::Add { slot_hint: 39141 })
            ),
            "the first recorded addition should remain unchanged",
        );
    }
}
