//! Commit-level regression for base-layer repair after a trim.
//!
//! Two reciprocal base triangles are joined by one base bridge and one
//! upper-layer bridge. A trim drops the base bridge while both triangles keep
//! their own neighbours, exactly the split the local empty-list healer cannot
//! see. The real insertion commit must restore level-0 reachability without
//! changing the upper-layer bridge.

use super::*;
use crate::hnsw::params::connection_limit_for_level;
use crate::hnsw::tests::base_layer_reachability::unreachable_base_layer_nodes;

/// Builds the two-triangle graph with one base and one upper bridge.
///
/// Node 2 is saturated at the level-0 limit so adding node 7 creates a trim
/// job for it.
fn build_bridged_triangle_graph() -> Graph {
    let mut graph = setup_basic_graph(2, 4, 8).expect("parameters must be valid");
    insert_entry_node(&mut graph, 1).expect("insert entry");
    for node in 1..7 {
        attach_test_node(&mut graph, node, 1, node as u64).expect("attach node");
    }

    for (left, right) in [
        (0, 1),
        (1, 2),
        (2, 0),
        (3, 4),
        (4, 5),
        (5, 3),
        (2, 6),
        (6, 0),
        (2, 3),
    ] {
        add_edge_if_missing(&mut graph, left, right, 0);
        add_edge_if_missing(&mut graph, right, left, 0);
    }
    add_edge_if_missing(&mut graph, 0, 3, 1);
    add_edge_if_missing(&mut graph, 3, 0, 1);
    graph
}

/// Stages and commits the insertion whose trim drops the base bridge.
fn commit_trimming_insertion(graph: &mut Graph, params: &HnswParams) {
    let mut executor = InsertionExecutor::new(graph);
    let plan = InsertionPlan {
        layers: vec![LayerPlan {
            level: 0,
            neighbours: vec![Neighbour {
                id: 2,
                distance: 0.0,
            }],
        }],
    };
    let (prepared, trim_jobs) = executor
        .apply(
            NodeContext {
                node: 7,
                level: 0,
                sequence: 7,
            },
            ApplyContext { params, plan },
        )
        .expect("insertion must stage");
    let trim = trim_jobs
        .into_iter()
        .find(|job| job.node == 2 && job.ctx.level == 0)
        .expect("saturated node 2 must need a trim");
    let trims = vec![TrimResult {
        node: trim.node,
        ctx: trim.ctx,
        neighbours: vec![7, 0, 1, 6],
    }];
    executor
        .commit(prepared, trims)
        .expect("commit must succeed");
}

/// Asserts the base split was repaired and the upper bridge was preserved.
fn assert_bridge_repair(graph: &mut Graph, upper_before: &[usize]) {
    assert!(
        unreachable_base_layer_nodes(graph)
            .expect("the base-layer oracle must evaluate the graph")
            .is_empty(),
        "commit repair must leave every node reachable through level 0",
    );
    assert_bidirectional_edge!(graph, 0, 3, 0);
    assert_no_edge(graph, 2, 3, 0);
    assert_bidirectional_edge!(graph, 0, 3, 1);
    assert_eq!(
        graph.node(0).expect("node 0").neighbours(1),
        upper_before,
        "the upper-layer bridge must be unchanged",
    );
    assert_eq!(
        graph.entry().map(|entry| (entry.node, entry.level)),
        Some((0, 1)),
        "the entry point must not change",
    );

    {
        let helpers = TestHelpers::new(graph);
        assert_eq!(helpers.find_reciprocity_violation(2), None);
    }
    for (node, data) in graph.nodes_iter() {
        for level in 0..data.level_count() {
            assert!(
                data.neighbours(level).len() <= connection_limit_for_level(level, 2),
                "node {node} exceeds the degree boundary at level {level}",
            );
        }
    }
}

#[test]
fn commit_repairs_a_trimmed_base_bridge_and_preserves_the_upper_bridge() {
    let mut graph = build_bridged_triangle_graph();
    let upper_before = graph.node(0).expect("node 0").neighbours(1).to_vec();
    let params = graph.params().clone();

    commit_trimming_insertion(&mut graph, &params);
    assert_bridge_repair(&mut graph, &upper_before);
}
