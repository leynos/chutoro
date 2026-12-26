//! Tests for HNSW invariant validation helpers.
//!
//! This module exercises the invariant checks exported by `degree_bounds.rs`
//! and `layer_consistency.rs`, using local graph fixtures to cover valid
//! indices and representative violations. It sits beside those implementation
//! modules so invariant behaviour and regression coverage stay close together.

mod integrity;

use super::{
    EvaluationMode, GraphContext, HnswInvariant, HnswInvariantViolation, check_degree_bounds,
    check_reachability, helpers,
};
use crate::{
    datasource::DataSource,
    error::DataSourceError,
    hnsw::{
        CpuHnsw,
        error::HnswError,
        graph::{Graph, NodeContext},
        insert::test_helpers::add_edge_if_missing,
        params::HnswParams,
        tests::base_layer_reachability::unreachable_base_layer_nodes,
    },
};
use rstest::{fixture, rstest};

#[derive(Clone)]
struct Dummy(Vec<f32>);

impl DataSource for Dummy {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn name(&self) -> &'static str {
        "dummy"
    }
    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let left = self
            .0
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let right = self
            .0
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok(left.mul_add(1.0, std::ops::Neg::neg(*right)).abs())
    }
}

/// Index built over four evenly spaced points, paired with its data source.
type IndexAndSource = (CpuHnsw, Dummy);

/// Builds a small, valid index for invariant checks.
///
/// Fallible so construction errors surface in the consuming test rather than
/// as a panic inside shared setup.
#[fixture]
fn valid_index() -> Result<IndexAndSource, HnswError> {
    let data = Dummy(vec![0.0, 1.0, 2.0, 3.0]);
    let params = HnswParams::new(4, 8)?.with_rng_seed(7);
    let index = CpuHnsw::build(&data, params)?;
    Ok((index, data))
}

#[rstest]
fn check_all_succeeds_for_valid_index(
    #[from(valid_index)] index_res: Result<IndexAndSource, HnswError>,
) {
    let (index, _data) = index_res.expect("index should build");
    index.invariants().check_all().expect("graph valid");
}

/// Permitted upper-layer isolation must not weaken the base-layer contract.
///
/// The fixture's entry node occupies level 1 with an empty upper-layer list,
/// while the base layer forms the reciprocal chain `0 <-> 1 <-> 2`. The public
/// invariant suite is cross-layer, so this test also runs the test-only
/// base-layer oracle. See `docs/chutoro-design.md` §6.5.1 and ADR 0012.
#[test]
fn upper_layer_isolation_preserves_base_layer_reachability() {
    let params = HnswParams::new(2, 4).expect("params");
    let index = CpuHnsw::with_capacity(params, 3).expect("capacity");
    index
        .write_graph(|graph| {
            graph.insert_first(NodeContext {
                node: 0,
                level: 1,
                sequence: 0,
            })?;
            graph.attach_node(NodeContext {
                node: 1,
                level: 0,
                sequence: 1,
            })?;
            graph.attach_node(NodeContext {
                node: 2,
                level: 0,
                sequence: 2,
            })?;
            add_edge_if_missing(graph, 0, 1, 0);
            add_edge_if_missing(graph, 1, 0, 0);
            add_edge_if_missing(graph, 1, 2, 0);
            add_edge_if_missing(graph, 2, 1, 0);
            Ok(())
        })
        .expect("test graph must be writable");

    index
        .invariants()
        .check_all()
        .expect("permitted upper-layer isolation must satisfy every invariant");
    index
        .invariants()
        .reachability()
        .expect("cross-layer reachability must hold");

    index
        .inspect_graph(|graph| {
            let entry = graph.entry().expect("entry must exist");
            assert_eq!(entry.level, 1, "fixture entry must occupy level 1");
            assert!(
                graph
                    .node(entry.node)
                    .expect("entry node must exist")
                    .neighbours(1)
                    .is_empty(),
                "the entry's upper-layer list must remain empty",
            );
            let unreachable =
                unreachable_base_layer_nodes(graph).expect("oracle must evaluate a valid graph");
            assert!(
                unreachable.is_empty(),
                "base-layer reachability must hold; unreachable: {unreachable:?}",
            );
        })
        .expect("graph inspection must succeed");
}

#[rstest]
#[case::missing_node(|graph: &mut Graph| {
    graph
        .node_mut(0)
        .expect("node 0")
        .neighbours_mut(0)
        .expect("node 0 must expose level 0")
        .push(3);
})]
fn layer_consistency_reports_invalid_reference(#[case] mutate: fn(&mut Graph)) {
    let params = HnswParams::new(4, 8).expect("params").with_max_level(2);
    let mut graph = Graph::with_capacity(params.clone(), 4);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 1,
            sequence: 0,
        })
        .expect("insert entry");
    graph
        .attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })
        .expect("attach node");
    mutate(&mut graph);

    let validator = helpers::LayerValidator::new(&graph);
    let err = validator.ensure(0, 1, 1).expect_err("invariant must fail");
    matches!(err, HnswInvariantViolation::LayerConsistency { .. })
        .then_some(())
        .expect("layer consistency violation expected");
}

#[rstest]
#[case(0, 9)]
#[case(1, 5)]
fn degree_bounds_detects_overflow(#[case] level: usize, #[case] degree: usize) {
    let params = HnswParams::new(4, 8).expect("params").with_max_level(2);
    let mut graph = Graph::with_capacity(params.clone(), 10);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: level.max(1),
            sequence: 0,
        })
        .expect("insert entry");

    for id in 1..=degree {
        graph
            .attach_node(NodeContext {
                node: id,
                level,
                sequence: id as u64,
            })
            .expect("attach neighbour");
        graph
            .node_mut(id)
            .expect("reverse")
            .neighbours_mut(level)
            .expect("reverse node must expose level")
            .push(0);
    }

    let node = graph
        .node_mut(0)
        .expect("entry")
        .neighbours_mut(level)
        .expect("entry must expose level");
    node.clear();
    node.extend(1..=degree);

    let ctx = GraphContext {
        graph: &graph,
        params: &params,
    };
    let mut mode = EvaluationMode::FailFast;
    let err = check_degree_bounds(ctx, &mut mode).expect_err("must overflow");
    if let HnswInvariantViolation::DegreeBounds {
        layer,
        degree: actual,
        ..
    } = err
    {
        assert_eq!(layer, level);
        assert_eq!(actual, degree);
    } else {
        panic!("expected degree bounds violation, got {err:?}");
    }
}

#[test]
fn reachability_collects_all_unreachable_nodes() {
    let params = HnswParams::new(4, 8).expect("params");
    let mut graph = Graph::with_capacity(params.clone(), 4);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert entry");
    graph
        .attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })
        .expect("attach node 1");
    graph
        .attach_node(NodeContext {
            node: 2,
            level: 0,
            sequence: 2,
        })
        .expect("attach node 2");
    graph
        .attach_node(NodeContext {
            node: 3,
            level: 0,
            sequence: 3,
        })
        .expect("attach node 3");
    graph
        .node_mut(0)
        .expect("entry")
        .neighbours_mut(0)
        .expect("entry must expose level 0")
        .push(1);
    graph
        .node_mut(1)
        .expect("one")
        .neighbours_mut(0)
        .expect("node one must expose level 0")
        .push(0);

    let ctx = GraphContext {
        graph: &graph,
        params: &params,
    };
    let mut violations = Vec::new();
    let mut mode = EvaluationMode::Collect {
        sink: &mut violations,
        log: false,
    };
    check_reachability(ctx, &mut mode).expect("collect mode never errors");
    assert!(violations.iter().any(|violation| matches!(
        violation,
        HnswInvariantViolation::UnreachableNode { node: 2 }
    )));
    assert!(violations.iter().any(|violation| matches!(
        violation,
        HnswInvariantViolation::UnreachableNode { node: 3 }
    )));
}

#[rstest]
fn collect_all_reports_multiple_violations(
    #[from(valid_index)] index_res: Result<IndexAndSource, HnswError>,
) {
    let (index, _data) = index_res.expect("index should build");
    assert_collects_unreachable_nodes(
        &index,
        |hnsw| hnsw.invariants().collect_all(),
        "collect_all",
    );
}

mod collection;
mod poison_recovery;
use collection::assert_collects_unreachable_nodes;
