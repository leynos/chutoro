//! Property coverage for the normative base-layer reachability contract.
//!
//! Generates small uniform datasets and inserts every node through the public
//! insertion path. After each insert it checks the requirements in
//! `docs/chutoro-design.md` §6.5.1 and ADR 0012: the test-only base-layer
//! oracle reports no unreachable node, every populated node beyond the first
//! has a non-empty level-0 list, and level-0 edges are reciprocal. Empty
//! upper-layer lists are permitted, so they are deliberately not asserted.
//!
//! The generator stays inside the reachable regime this property covers:
//! small uniform fixtures with generous fan-out and construction width. That
//! restriction is documented in `docs/property-testing-design.md` §2.2 so a
//! future widening does not mistake the scope for universal coverage.

use proptest::{
    prelude::{Strategy, any},
    prop_assert, proptest,
    test_runner::TestCaseError,
};
use rand::{Rng, SeedableRng, distributions::Uniform, rngs::SmallRng};

use super::{support::DenseVectorSource, types::HnswParamsSeed};
use crate::{
    CpuHnsw, DataSource,
    hnsw::{
        graph::Graph,
        tests::base_layer_reachability::{BaseLayerOracleError, unreachable_base_layer_nodes},
    },
    test_utils::suite_proptest_config,
};

/// Builds small uniform fixtures with parameters that keep the base layer
/// well connected.
fn sequential_insertion_strategy() -> impl Strategy<Value = (Vec<Vec<f32>>, HnswParamsSeed)> {
    (
        2_usize..=20,
        1_usize..=4,
        3_usize..=16,
        0.2_f64..=0.6,
        any::<u64>(),
    )
        .prop_map(
            |(len, dimension, max_connections, level_multiplier, rng_seed)| {
                let mut rng = SmallRng::seed_from_u64(rng_seed);
                let distribution = Uniform::new_inclusive(-1.0_f32, 1.0_f32);
                let vectors: Vec<Vec<f32>> = (0..len)
                    .map(|_| (0..dimension).map(|_| rng.sample(distribution)).collect())
                    .collect();
                let params = HnswParamsSeed {
                    max_connections,
                    ef_construction: max_connections * 2,
                    level_multiplier,
                    max_level: 3,
                    rng_seed,
                };
                (vectors, params)
            },
        )
}

/// Structural facts checked after each sequential insertion.
struct BaseLayerReport {
    /// Populated nodes the oracle cannot reach through level-0 edges.
    unreachable: Vec<usize>,
    /// Populated nodes with an empty level-0 list once the graph has two nodes.
    empty_level_zero: Vec<usize>,
    /// Level-0 edges whose target does not link back.
    asymmetric: Vec<(usize, usize)>,
}

/// Collects the base-layer facts from one graph snapshot.
fn inspect_base_layer(graph: &Graph) -> Result<BaseLayerReport, BaseLayerOracleError> {
    let unreachable = unreachable_base_layer_nodes(graph)?;
    let populated: Vec<usize> = graph.nodes_iter().map(|(id, _)| id).collect();
    let has_multiple_nodes = populated.len() > 1;
    let mut empty_level_zero = Vec::new();
    let mut asymmetric = Vec::new();
    for &origin in &populated {
        let Some(node) = graph.node(origin) else {
            continue;
        };
        if has_multiple_nodes && node.neighbours(0).is_empty() {
            empty_level_zero.push(origin);
        }
        for &target in node.neighbours(0) {
            let reciprocal = graph
                .node(target)
                .is_some_and(|target_node| target_node.neighbours(0).contains(&origin));
            if !reciprocal {
                asymmetric.push((origin, target));
            }
        }
    }
    Ok(BaseLayerReport {
        unreachable,
        empty_level_zero,
        asymmetric,
    })
}

proptest! {
    #![proptest_config(suite_proptest_config(64))]

    /// Sequential public insertion must preserve the base-layer contract.
    #[test]
    fn sequential_insertions_preserve_base_layer_invariants(
        (vectors, params_seed) in sequential_insertion_strategy()
    ) {
        let params = params_seed
            .build()
            .map_err(|err| TestCaseError::fail(format!("params: {err}")))?;
        let source = DenseVectorSource::new("sequential-insertion", vectors)
            .map_err(|err| TestCaseError::fail(format!("source: {err}")))?;
        let len = source.len();
        let index = CpuHnsw::with_capacity(params, len)
            .map_err(|err| TestCaseError::fail(format!("capacity: {err}")))?;

        for node in 0..len {
            index
                .insert(node, &source)
                .map_err(|err| TestCaseError::fail(format!("insert {node}: {err}")))?;
            index.invariants().check_all().map_err(|err| {
                TestCaseError::fail(format!("invariants after insert {node}: {err}"))
            })?;
            let report = index
                .inspect_graph(inspect_base_layer)
                .map_err(|err| TestCaseError::fail(format!("inspect after {node}: {err}")))?
                .map_err(|err| TestCaseError::fail(format!("oracle after {node}: {err}")))?;

            prop_assert!(
                report.unreachable.is_empty(),
                "insert {node} left base-layer-unreachable nodes {:?}",
                report.unreachable,
            );
            prop_assert!(
                report.empty_level_zero.is_empty(),
                "insert {node} left nodes with an empty level-0 list: {:?}",
                report.empty_level_zero,
            );
            prop_assert!(
                report.asymmetric.is_empty(),
                "insert {node} left non-reciprocal level-0 edges: {:?}",
                report.asymmetric,
            );
        }
    }
}
