//! Tests the insertion executor's edge reconciliation: reverse-edge eviction,
//! inline reciprocity after trimming, fallback linking, and bidirectional
//! healing. Scenarios build tiny graphs manually with deterministic sequences
//! to validate post-commit graph state and degree limits without concurrency.

mod entry_promotion;
mod fallback_retention;
mod finalization;
mod reachability_repair;
mod staging_preconditions;
mod trimming_fixtures;

use super::*;
use crate::hnsw::insert::{
    reconciliation::EdgeReconciler,
    test_helpers::{TestHelpers, add_edge_if_missing, assert_bidirectional_edge, assert_no_edge},
    types,
};
use crate::hnsw::{
    error::HnswError,
    graph::{ApplyContext, Graph, NodeContext},
    params::HnswParams,
    types::{InsertionPlan, LayerPlan, Neighbour},
};
use rstest::rstest;
use trimming_fixtures::{
    TrimmingFixtureError, apply_insertion_with_trim, build_trimming_test_graph,
    setup_reciprocal_edges_with_reserve, verify_post_trim_reciprocity,
};

/// Builds a graph with test-controlled capacity and neighbour limits.
fn setup_basic_graph(
    max_connections: usize,
    ef_construction: usize,
    capacity: usize,
) -> Result<Graph, HnswError> {
    let params = HnswParams::new(max_connections, ef_construction)?;
    Ok(Graph::with_capacity(params, capacity))
}

/// Inserts the deterministic node-zero entry used by executor scenarios.
fn insert_entry_node(graph: &mut Graph, level: usize) -> Result<(), HnswError> {
    graph.insert_first(NodeContext {
        node: 0,
        level,
        sequence: 0,
    })
}

/// Attaches one deterministic non-entry node for an executor scenario.
fn attach_test_node(
    graph: &mut Graph,
    node: usize,
    level: usize,
    sequence: u64,
) -> Result<(), HnswError> {
    graph.attach_node(NodeContext {
        node,
        level,
        sequence,
    })
}

/// Runs the full test-only sweep and asserts that it leaves no one-way edge.
fn enforce_and_assert_bidirectional(graph: &mut Graph) {
    let mut helpers = TestHelpers::new(graph);
    helpers.enforce_bidirectional_all(2);
    let violation = helpers.find_reciprocity_violation(2);

    assert_eq!(violation, None, "healing must leave every edge reciprocal");
}

/// Builds a saturated target whose reciprocal insertion must evict an old edge.
fn reverse_edge_eviction_fixture() -> Graph {
    let Ok(mut graph) = setup_basic_graph(1, 4, 3) else {
        panic!("params must be valid");
    };

    assert!(insert_entry_node(&mut graph, 1).is_ok(), "insert entry");
    assert!(
        attach_test_node(&mut graph, 1, 1, 1).is_ok(),
        "attach node 1"
    );
    assert!(
        attach_test_node(&mut graph, 2, 1, 2).is_ok(),
        "attach node 2"
    );

    // Forward edges: 0 -> 1, 2 -> 1; target (1) is at capacity and prefers 2.
    add_edge_if_missing(&mut graph, 0, 1, 1);
    add_edge_if_missing(&mut graph, 1, 2, 1);
    add_edge_if_missing(&mut graph, 2, 1, 1);

    graph
}

#[test]
/// Verifies reverse-edge eviction removes the stale forward edge after scrubbing.
fn ensure_reverse_edge_evicts_and_scrubs_forward_link() {
    let mut graph = reverse_edge_eviction_fixture();

    let mut reconciler = EdgeReconciler::new(&mut graph);
    let ensured = reconciler.ensure_reverse_edge(
        &types::UpdateContext {
            origin: 0,
            level: 1,
            max_connections: 1,
        },
        1,
    );

    assert!(ensured, "reverse edge should be ensured even when evicting");

    // Apply deferred scrubs to remove the evicted node's forward edge.
    reconciler.apply_deferred_scrubs(1);

    let target = reconciler
        .graph
        .node(1)
        .expect("target node must be present");
    assert_eq!(target.neighbours(1), &[0]);

    let evicted = reconciler
        .graph
        .node(2)
        .expect("evicted node must be present");
    assert!(
        !evicted.neighbours(1).contains(&1),
        "evicted neighbour should lose its forward edge to maintain reciprocity",
    );

    let origin = reconciler
        .graph
        .node(0)
        .expect("entry node must be present");
    assert!(origin.neighbours(1).contains(&1));
}

/// Verifies commit-time reconciliation preserves reciprocity across trim cases.
#[rstest]
#[case::repairs_base_layer_one_way_edge(2, 0, None, 0)]
#[case::removes_invalid_upper_layer_edge(1, 1, Some(vec![1]), 1)]
fn commit_inlines_reciprocity(
    #[case] max_connections: usize,
    #[case] seed_edge_level: usize,
    #[case] trim_override: Option<Vec<usize>>,
    #[case] new_node_level: usize,
) {
    let params = HnswParams::new(max_connections, 4).expect("params must be valid");
    let entry_level = new_node_level.max(seed_edge_level);
    let mut graph = setup_basic_graph(max_connections, 4, 4).expect("graph must build");
    insert_entry_node(&mut graph, entry_level).expect("insert entry");

    attach_test_node(&mut graph, 1, 0, 1).expect("attach node 1");

    add_edge_if_missing(&mut graph, 0, 1, seed_edge_level);

    let mut layers = vec![LayerPlan {
        level: 0,
        neighbours: vec![Neighbour {
            id: 0,
            distance: 0.0,
        }],
    }];
    if new_node_level > 0 {
        layers.push(LayerPlan {
            level: new_node_level,
            neighbours: vec![Neighbour {
                id: 0,
                distance: 0.0,
            }],
        });
    }

    let mut executor = InsertionExecutor::new(&mut graph);
    let (prepared, trim_jobs) = executor
        .apply(
            NodeContext {
                node: 2,
                level: new_node_level,
                sequence: 2,
            },
            ApplyContext {
                params: &params,
                plan: InsertionPlan { layers },
            },
        )
        .expect("apply insertion plan");

    let trims: Vec<TrimResult> = trim_jobs
        .iter()
        .map(|job| TrimResult {
            node: job.node,
            ctx: job.ctx,
            neighbours: trim_override
                .clone()
                .unwrap_or_else(|| job.candidates.clone()),
        })
        .collect();

    executor.commit(prepared, trims).expect("commit insertion");

    assert_bidirectional_edge!(&graph, 0, 2, 0);
    if new_node_level > 0 {
        assert_bidirectional_edge!(&graph, 0, 2, new_node_level);
        assert_no_edge(&graph, 0, 1, seed_edge_level);
        assert_no_edge(&graph, 1, 0, seed_edge_level);
    } else {
        assert_bidirectional_edge!(&graph, 0, 1, 0);
    }
}

#[test]
/// Verifies full healing adds a reciprocal edge at an existing upper layer.
fn enforce_bidirectional_all_adds_upper_layer_backlink() {
    let mut graph = setup_basic_graph(2, 4, 2).expect("params should be valid in tests");
    insert_entry_node(&mut graph, 1).expect("insert entry");
    attach_test_node(&mut graph, 1, 1, 1).expect("attach node");

    add_edge_if_missing(&mut graph, 0, 1, 1);

    enforce_and_assert_bidirectional(&mut graph);
    assert_bidirectional_edge!(&graph, 0, 1, 1);
}

#[test]
/// Verifies full healing removes an edge whose target lacks the referenced layer.
fn enforce_bidirectional_all_removes_invalid_upper_edge() {
    let mut graph = setup_basic_graph(2, 4, 2).expect("params should be valid in tests");
    insert_entry_node(&mut graph, 1).expect("insert entry");
    attach_test_node(&mut graph, 1, 0, 1).expect("attach node");

    // One-way edge exists at level 1, but target only has level 0.
    add_edge_if_missing(&mut graph, 0, 1, 1);

    enforce_and_assert_bidirectional(&mut graph);
    assert_no_edge(&graph, 0, 1, 1);
    assert_no_edge(&graph, 1, 0, 1);
}

#[test]
/// Confirms localized healing leaves asymmetric edges outside its queue untouched.
fn enforce_bidirectional_for_touched_leaves_unrelated_edges_unchanged() {
    let mut graph = setup_basic_graph(2, 4, 3).expect("params should be valid in tests");
    insert_entry_node(&mut graph, 0).expect("insert entry");
    attach_test_node(&mut graph, 1, 0, 1).expect("attach first node");
    attach_test_node(&mut graph, 2, 0, 2).expect("attach second node");

    add_edge_if_missing(&mut graph, 0, 1, 0);
    add_edge_if_missing(&mut graph, 2, 0, 0);

    TestHelpers::new(&mut graph).enforce_bidirectional_for_touched(&[(0, 0)], 2);

    assert_bidirectional_edge!(&graph, 0, 1, 0);
    assert_no_edge(&graph, 0, 2, 0);
    assert!(
        graph
            .node(2)
            .expect("untracked node must remain")
            .neighbours(0)
            .contains(&0),
        "untracked edge must not be processed",
    );
}
/// Verifies trim results restore reciprocal links across each supplied neighbour set.
#[rstest]
#[case::evicts_tail(vec![1, 3], 1)]
#[case::evicts_tail_wider(vec![1, 3, 4, 5], 2)]
fn trimming_eviction_restores_reciprocity(
    #[case] trimmed_neighbours: Vec<usize>,
    #[case] max_connections: usize,
) -> Result<(), TrimmingFixtureError> {
    if trimmed_neighbours.is_empty() {
        return Err(TrimmingFixtureError::EmptyTrimmedNeighbours);
    }

    let params = HnswParams::new(max_connections, max_connections * 4)?;
    let new_node_id = trimmed_neighbours
        .iter()
        .copied()
        .max()
        .ok_or(TrimmingFixtureError::EmptyTrimmedNeighbours)?
        .saturating_add(1);
    let reserve_id = new_node_id.saturating_add(1);
    let evicted = trimmed_neighbours
        .last()
        .copied()
        .ok_or(TrimmingFixtureError::EmptyTrimmedNeighbours)?;

    let mut graph = build_trimming_test_graph(&params, &trimmed_neighbours, reserve_id)?;
    setup_reciprocal_edges_with_reserve(&mut graph, &trimmed_neighbours, evicted, reserve_id)?;

    apply_insertion_with_trim(&mut graph, &params, new_node_id, trimmed_neighbours)?;

    verify_post_trim_reciprocity(&graph, &params, new_node_id, evicted)?;

    Ok(())
}
