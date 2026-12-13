//! Tests reverse-edge removal and self-target rejection during reconciliation.

use super::{DeferredScrub, EdgeReconciler, UpdateContext};
use crate::hnsw::{
    error::HnswError,
    graph::{Graph, NodeContext},
    insert::test_helpers::{add_edge_if_missing, assert_bidirectional_edge},
    params::HnswParams,
};
use rstest::rstest;

/// Complete reconciler state used to prove rejected calls leave no trace.
type ReconciliationSnapshot = (Vec<(usize, Vec<Vec<usize>>)>, Vec<(usize, usize, usize)>);

/// Failure to construct a reconciliation fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The graph constructor rejected a fixture node.
    #[error("graph construction failed: {0}")]
    Graph(#[from] HnswError),
    /// Node 0 was absent from the constructed graph.
    #[error("origin node 0 is missing")]
    MissingOrigin,
    /// Node 0 did not expose the requested level.
    #[error("origin node 0 does not expose level {0}")]
    MissingOriginLevel(usize),
}

fn graph_with_nodes(level: usize, node_count: usize) -> Result<Graph, HnswError> {
    let params = HnswParams::new(2, 4)?;
    let mut graph = Graph::with_capacity(params, node_count);
    graph.insert_first(NodeContext {
        node: 0,
        level,
        sequence: 0,
    })?;
    for (node, sequence) in (1..node_count).zip(1_u64..) {
        graph.attach_node(NodeContext {
            node,
            level,
            sequence,
        })?;
    }
    Ok(graph)
}

fn update_context(level: usize) -> UpdateContext {
    UpdateContext {
        origin: 0,
        level,
        max_connections: 2,
    }
}

/// Builds the three-node self-target fixture and its seeded scrub queue.
fn self_target_fixture(
    neighbours: &[usize],
    seeded_scrubs: &[(usize, usize, usize)],
) -> Result<(Graph, Vec<DeferredScrub>), FixtureError> {
    let level = 1;
    let mut graph = graph_with_nodes(level, 3)?;
    let origin = graph.node_mut(0).ok_or(FixtureError::MissingOrigin)?;
    let origin_neighbours = origin
        .neighbours_mut(level)
        .ok_or(FixtureError::MissingOriginLevel(level))?;
    origin_neighbours.extend_from_slice(neighbours);

    let scrubs = seeded_scrubs
        .iter()
        .map(|&(scrub_origin, scrub_target, scrub_level)| DeferredScrub {
            origin: scrub_origin,
            target: scrub_target,
            level: scrub_level,
        })
        .collect();
    Ok((graph, scrubs))
}

/// Captures every node's neighbour lists and the deferred scrub queue.
fn snapshot_state(graph: &Graph, scrubs: &[DeferredScrub]) -> ReconciliationSnapshot {
    let node_lists = graph
        .nodes_iter()
        .map(|(node_id, node)| {
            let levels = (0..node.level_count())
                .map(|level| node.neighbours(level).to_vec())
                .collect();
            (node_id, levels)
        })
        .collect();
    let queue = scrubs
        .iter()
        .map(|scrub| (scrub.origin, scrub.target, scrub.level))
        .collect();
    (node_lists, queue)
}

#[rstest]
#[case::base_layer(0, true)]
#[case::upper_layer(1, false)]
fn remove_reverse_edge_reports_isolation_only_at_the_base_layer(
    #[case] level: usize,
    #[case] is_isolated: bool,
) {
    let mut graph = graph_with_nodes(level, 2).expect("test graph must be valid");
    graph
        .node_mut(1)
        .expect("target node must be present")
        .neighbours_mut(level)
        .expect("target must expose the level")
        .push(0);

    let mut reconciler = EdgeReconciler::new(&mut graph);

    assert_eq!(
        reconciler.remove_reverse_edge(&update_context(level), 1),
        is_isolated,
    );
    assert_eq!(
        reconciler
            .graph
            .node(1)
            .expect("target node must be present")
            .neighbours(level),
        [] as [usize; 0]
    );
}

/// Upper-layer isolation is permitted, but only for the upper layer.
///
/// Removing the target's last level-1 reverse edge leaves it isolated there,
/// as design §6.5.1 and ADR 0012 allow. The reciprocal base-layer edges are not
/// part of the removal and must survive unchanged.
#[test]
fn upper_layer_reverse_edge_removal_keeps_base_edges() {
    let mut graph = graph_with_nodes(1, 2).expect("test graph must be valid");
    add_edge_if_missing(&mut graph, 0, 1, 0);
    add_edge_if_missing(&mut graph, 1, 0, 0);
    graph
        .node_mut(1)
        .expect("target node must be present")
        .neighbours_mut(1)
        .expect("target must expose level 1")
        .push(0);

    let mut reconciler = EdgeReconciler::new(&mut graph);

    assert!(!reconciler.remove_reverse_edge(&update_context(1), 1));
    assert_eq!(
        reconciler
            .graph
            .node(1)
            .expect("target node must be present")
            .neighbours(1),
        [] as [usize; 0]
    );
    assert_bidirectional_edge!(reconciler.graph, 0, 1, 0);
}

#[test]
fn remove_reverse_edge_returns_false_when_the_reverse_edge_is_missing() {
    let mut graph = graph_with_nodes(0, 2).expect("test graph must be valid");
    let mut reconciler = EdgeReconciler::new(&mut graph);

    assert!(!reconciler.remove_reverse_edge(&update_context(0), 1));
}

#[test]
fn remove_reverse_edge_returns_false_when_target_or_level_is_missing() {
    let mut graph = graph_with_nodes(0, 2).expect("test graph must be valid");
    let mut reconciler = EdgeReconciler::new(&mut graph);

    assert!(!reconciler.remove_reverse_edge(&update_context(0), 2));
    assert!(!reconciler.remove_reverse_edge(&update_context(1), 1));
}

#[rstest]
#[case(0)]
#[case(1)]
fn ensure_reverse_edge_links_a_valid_target_back_to_the_origin(#[case] level: usize) {
    let mut graph = graph_with_nodes(level, 2).expect("test graph must be valid");
    add_edge_if_missing(&mut graph, 0, 1, level);

    let mut reconciler = EdgeReconciler::new(&mut graph);

    assert!(reconciler.ensure_reverse_edge(&update_context(level), 1));
    assert_bidirectional_edge!(reconciler.graph, 0, 1, level);
    assert_eq!(
        reconciler
            .graph
            .node(1)
            .expect("target node must be present")
            .neighbours(level),
        [0].as_slice(),
    );
}

#[cfg(debug_assertions)]
#[rstest]
#[case::spare_capacity(&[1], &[])]
#[case::at_capacity(&[1, 2], &[(2, 1, 1)])]
#[case::existing_self_loop(&[0, 1], &[])]
fn ensure_reverse_edge_asserts_on_a_self_target(
    #[case] neighbours: &[usize],
    #[case] seeded_scrubs: &[(usize, usize, usize)],
) {
    let (mut graph, scrubs) =
        self_target_fixture(neighbours, seeded_scrubs).expect("self-target fixture must be valid");
    let before = snapshot_state(&graph, &scrubs);
    let mut reconciler = EdgeReconciler::new(&mut graph);
    reconciler.deferred_scrubs = scrubs;
    let ctx = update_context(1);

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reconciler.ensure_reverse_edge(&ctx, 0)
    }))
    .expect_err("a self-target must trigger the debug assertion");

    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied());
    assert!(
        message.is_some_and(|text| text.contains(
            "ensure_reverse_edge requires target != origin; target 0, origin 0, level 1"
        )),
        "unexpected panic message: {message:?}",
    );
    assert_eq!(
        snapshot_state(reconciler.graph, &reconciler.deferred_scrubs),
        before,
        "a rejected self-target must not mutate graph state",
    );
}

#[cfg(not(debug_assertions))]
#[rstest]
#[case::spare_capacity(&[1], &[])]
#[case::at_capacity(&[1, 2], &[(2, 1, 1)])]
#[case::existing_self_loop(&[0, 1], &[])]
fn ensure_reverse_edge_rejects_a_self_target_without_mutation(
    #[case] neighbours: &[usize],
    #[case] seeded_scrubs: &[(usize, usize, usize)],
) {
    let (mut graph, scrubs) =
        self_target_fixture(neighbours, seeded_scrubs).expect("self-target fixture must be valid");
    let before = snapshot_state(&graph, &scrubs);
    let mut reconciler = EdgeReconciler::new(&mut graph);
    reconciler.deferred_scrubs = scrubs;

    assert!(
        !reconciler.ensure_reverse_edge(&update_context(1), 0),
        "a self-target must be rejected",
    );
    assert_eq!(
        snapshot_state(reconciler.graph, &reconciler.deferred_scrubs),
        before,
        "a rejected self-target must not mutate graph state",
    );
}

/// Records a base-layer forward edge removed during reconciliation.
#[test]
fn forward_removal_records_the_level_zero_pair() {
    let mut graph = graph_with_nodes(0, 4).expect("graph must build");
    add_edge_if_missing(&mut graph, 0, 1, 0);
    add_edge_if_missing(&mut graph, 0, 2, 0);
    let mut reconciler = EdgeReconciler::new(&mut graph);

    reconciler.remove_forward_edge_from(&update_context(0), 1);

    let removals = reconciler.take_base_removals();
    assert_eq!(removals.iter().collect::<Vec<_>>(), vec![(0, 1)]);
}

/// Records a deferred scrub that removes an orphaned base-layer forward edge.
#[test]
fn deferred_scrub_records_the_level_zero_pair() {
    let mut graph = graph_with_nodes(0, 3).expect("graph must build");
    add_edge_if_missing(&mut graph, 2, 1, 0);
    add_edge_if_missing(&mut graph, 2, 0, 0);
    let mut reconciler = EdgeReconciler::new(&mut graph);
    reconciler.deferred_scrubs = vec![DeferredScrub {
        origin: 2,
        target: 1,
        level: 0,
    }];

    reconciler.apply_deferred_scrubs(2);

    let removals = reconciler.take_base_removals();
    assert_eq!(removals.iter().collect::<Vec<_>>(), vec![(1, 2)]);
}

/// Carries the eviction seen while healing an isolated node into the
/// commit-level removal set.
///
/// Removing the reverse edge `(0, 1)` empties node 1 and isolates it. Healing
/// then links the saturated entry (node 0) to node 1, evicting node 3 from the
/// entry's full level-0 list. The pair `(0, 3)` exists only in the healer's
/// record and reaches `take_base_removals` solely through the merge, so this
/// test fails if that merge is dropped.
#[test]
fn reconciler_records_a_removal_evicted_by_healing() {
    // `max_connections = 1` gives a level-0 limit of two, so the entry with
    // neighbours `[2, 3]` must evict one of them to accept the healed node 1.
    let params = HnswParams::new(1, 2).expect("parameters");
    let mut graph = Graph::with_capacity(params, 4);
    for node in 0..4 {
        let context = NodeContext {
            node,
            level: 0,
            sequence: node as u64,
        };
        if node == 0 {
            graph.insert_first(context).expect("insert entry");
        } else {
            graph.attach_node(context).expect("attach node");
        }
    }
    // The entry is full at the level-0 limit with `[2, 3]`, and node 1 holds
    // only the reverse edge to the entry. Removing that reverse edge isolates
    // node 1, so healing must add the entry -> node 1 link and evict one of the
    // entry's two neighbours.
    graph
        .node_mut(0)
        .expect("entry")
        .neighbours_mut(0)
        .expect("entry layer")
        .extend([2, 3]);
    for (node, neighbour) in [(1usize, 0usize), (2, 0), (3, 0)] {
        graph
            .node_mut(node)
            .expect("node")
            .neighbours_mut(0)
            .expect("node layer")
            .push(neighbour);
    }

    let mut reconciler = EdgeReconciler::new(&mut graph);
    let ctx = UpdateContext {
        origin: 0,
        level: 0,
        max_connections: 1,
    };
    reconciler.reconcile_removed_edges(&ctx, &[1], &[]);

    let removals = reconciler.take_base_removals();
    let pairs: Vec<(usize, usize)> = removals.iter().collect();
    assert!(
        pairs.contains(&(0, 3)),
        "the entry evicted (0, 3) while healing node 1; that pair exists only \
         in the healer record and must reach the reconciler through the merge; \
         got {pairs:?}",
    );
}
