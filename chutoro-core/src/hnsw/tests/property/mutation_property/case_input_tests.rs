//! Tests for the recorded case format.

use proptest::prelude::*;

use super::super::case_record::tests::{Scratch, bits, case};
use super::*;
use crate::hnsw::tests::property::types::MutationOperationSeed;

fn any_params() -> impl Strategy<Value = HnswParamsSeed> {
    any::<(usize, usize, u64, usize, u64)>().prop_map(
        |(max_connections, ef_construction, multiplier, max_level, rng_seed)| HnswParamsSeed {
            max_connections,
            ef_construction,
            level_multiplier: f64::from_bits(multiplier),
            max_level,
            rng_seed,
        },
    )
}

fn any_operation() -> impl Strategy<Value = MutationOperationSeed> {
    prop_oneof![
        any::<u16>().prop_map(|slot_hint| MutationOperationSeed::Add { slot_hint }),
        any::<u16>().prop_map(|slot_hint| MutationOperationSeed::Delete { slot_hint }),
        any_params().prop_map(|params| MutationOperationSeed::Reconfigure { params }),
    ]
}

/// Any case the format can hold, including rows of unequal length and every
/// float bit pattern. The evaluator accepts fewer.
fn any_case() -> impl Strategy<Value = (HnswFixture, MutationPlan)> {
    let any_rows = prop::collection::vec(prop::collection::vec(any::<u32>(), 0..5), 0..5);
    let any_operations = prop::collection::vec(any_operation(), 0..5);
    (any_rows, any_params(), any::<u16>(), any_operations).prop_map(
        |(rows, params, initial_population_hint, operations)| {
            let (mut fixture, _) = case();
            fixture.vectors = rows
                .into_iter()
                .map(|row| row.into_iter().map(f32::from_bits).collect())
                .collect();
            fixture.params = params;
            let plan = MutationPlan {
                initial_population_hint,
                operations,
            };
            (fixture, plan)
        },
    )
}

proptest! {
    #[test]
    fn any_recorded_case_reloads_exactly((fixture, plan) in any_case()) {
        let scratch = Scratch::new().expect("scratch");
        scratch.recorder().begin(&fixture, &plan)?;
        let (loaded, loaded_plan) = load(&scratch.open().expect("open")).expect("reload");
        prop_assert_eq!(bits(&loaded.vectors), bits(&fixture.vectors));
        // `Debug` shows every field. The encoding also shows NaN payloads,
        // which `Debug` and `==` do not.
        prop_assert_eq!(
            format!("{:?}{loaded_plan:?}", loaded.params),
            format!("{:?}{plan:?}", fixture.params)
        );
        prop_assert_eq!(
            encode(&loaded, &loaded_plan).expect("encode"),
            encode(&fixture, &plan).expect("encode")
        );
    }
}
