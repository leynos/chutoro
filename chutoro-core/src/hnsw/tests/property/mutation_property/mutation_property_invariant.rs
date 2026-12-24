//! Regression checks for mutation property invariant handling.

use super::*;
use crate::HnswInvariantViolation;
use crate::hnsw::graph::NodeContext;
use crate::hnsw::insert::test_helpers::add_edge_if_missing;
use crate::hnsw::tests::property::support::DenseVectorSource;

#[test]
fn graph_invariant_violation_on_delete_is_reported_as_skipped() {
    let params = HnswParams::new(1, 1).expect("params must be valid");
    let mut index = CpuHnsw::with_capacity(params.clone(), 3).expect("index must allocate");

    // Build a graph where deleting the entry node strands an isolated vertex,
    // forcing delete_node_for_test to surface a GraphInvariantViolation.
    index
        .write_graph(|graph| {
            graph.insert_first(NodeContext {
                node: 0,
                level: 0,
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
            graph
                .node_mut(0)
                .expect("node 0")
                .neighbours_mut(0)
                .expect("node 0 must expose level 0")
                .push(1);
            graph
                .node_mut(1)
                .expect("node 1")
                .neighbours_mut(0)
                .expect("node 1 must expose level 0")
                .push(0);
            Ok(())
        })
        .expect("graph construction must succeed");

    let source = DenseVectorSource::new("stub", vec![vec![0.0_f32]]).expect("source");
    let mut pools = MutationPools::new(3);
    pools.mark_inserted(0);
    let mut active_params = params;

    let mut runner = MutationRunner {
        index: &mut index,
        pools: &mut pools,
        source: &source,
        active_params: &mut active_params,
    };

    let outcome = runner
        .apply(&MutationOperationSeed::Delete { slot_hint: 0 })
        .expect("delete should not hard-fail");

    assert!(
        !outcome.applied,
        "GraphInvariantViolation should yield a skipped mutation, not applied"
    );
    assert!(
        outcome.summary.starts_with("delete aborted:"),
        "expected skip summary to start with 'delete aborted:', got {}",
        outcome.summary
    );
}

/// Pins why mutation steps after a deletion omit `BaseReachability`.
///
/// Node 1 is the only base-layer link to node 3. Deleting it reconnects its
/// former neighbours in turn (0 to 2, then 2 to 3), but node 2 is full after
/// the first pair. The level-1 edge 0 to 3 keeps node 3 reachable across
/// layers, so neither deletion nor healing repairs the base layer.
#[test]
fn delete_then_healing_can_leave_a_bridged_base_split() {
    let params = HnswParams::new(2, 4).expect("params must be valid");
    let mut index = CpuHnsw::with_capacity(params, 7).expect("index must allocate");
    index
        .write_graph(|graph| {
            graph.insert_first(NodeContext {
                node: 0,
                level: 1,
                sequence: 0,
            })?;
            for (node, sequence) in (1..7).zip(1..) {
                graph.attach_node(NodeContext {
                    node,
                    level: usize::from(node == 3),
                    sequence,
                })?;
            }
            for (a, b) in [(1, 0), (1, 2), (1, 3), (2, 4), (2, 5), (2, 6)] {
                add_edge_if_missing(graph, a, b, 0);
                add_edge_if_missing(graph, b, a, 0);
            }
            add_edge_if_missing(graph, 0, 3, 1);
            add_edge_if_missing(graph, 3, 0, 1);
            Ok(())
        })
        .expect("graph construction must succeed");
    index
        .invariants()
        .check_all()
        .expect("the graph must be valid before deletion");

    assert!(index.delete_node_for_test(1).expect("delete must succeed"));
    index.heal_for_test();

    assert_eq!(
        index.invariants().check_all(),
        Err(HnswInvariantViolation::BaseUnreachable { node: 3 })
    );
    index
        .invariants()
        .check_many(checks::step_invariants(true))
        .expect("every other invariant must survive deletion and healing");
}
