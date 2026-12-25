//! Invariant-model Kani harnesses for bounded HNSW graph state.

use crate::hnsw::{
    graph::{Graph, NodeContext},
    insert::{KaniUpdateContext, ensure_reverse_edge_for_kani, test_helpers::add_edge_if_missing},
    invariants::{has_no_self_loops, is_above_entry, repeats_earlier_entry},
    params::HnswParams,
    types::EntryPoint,
};

/// Builds the bounded two-node graph used by the invariant proofs.
///
/// Both nodes expose levels 0 and 1, and construction is asserted
/// non-vacuous: nodes, level counts, and the entry point are checked
/// so a no-op constructor cannot satisfy the proofs trivially.
fn setup_two_node_graph(params: HnswParams) -> Option<Graph> {
    let mut graph = Graph::with_capacity(params, 2);
    if graph
        .insert_first_for_kani(NodeContext {
            node: 0,
            level: 1,
            sequence: 0,
        })
        .is_err()
    {
        kani::assert(false, "failed to insert node 0");
        return None;
    }
    if graph
        .attach_node_for_kani(NodeContext {
            node: 1,
            level: 1,
            sequence: 1,
        })
        .is_err()
    {
        kani::assert(false, "failed to attach node 1");
        return None;
    }

    // Guard against vacuous proofs: a no-op constructor would leave the
    // graph empty and every downstream invariant trivially satisfied.
    kani::assert(
        graph.node(0).is_some_and(|node| node.level_count() == 2),
        "node 0 must exist with two levels after construction",
    );
    kani::assert(
        graph.node(1).is_some_and(|node| node.level_count() == 2),
        "node 1 must exist with two levels after construction",
    );
    kani::assert(
        graph.entry().is_some_and(|entry| entry.node == 0),
        "entry point must reference node 0 after construction",
    );
    Some(graph)
}

/// Reports whether every neighbour list at every level is duplicate-free.
fn graph_neighbours_are_unique(graph: &Graph) -> bool {
    for (_node_id, node) in graph.nodes_iter() {
        for level in 0..node.level_count() {
            let neighbours = node.neighbours(level);
            if (0..neighbours.len()).any(|offset| repeats_earlier_entry(neighbours, offset)) {
                return false;
            }
        }
    }
    true
}

/// Prepares the bounded two-node graph and update context shared by the
/// per-level reverse-edge proofs.
///
/// Constructs bounded parameters, builds the two-node graph, seeds the
/// forward edge from node 0 to node 1 nondeterministically, and returns the
/// graph together with the origin's update context. Returns `None` when
/// construction fails, after asserting the failure.
///
/// This helper is private to this module and serves the bounded two-node
/// Kani reconciliation proofs only. It must not become a general
/// graph-construction abstraction: widening it beyond two nodes, a concrete
/// level, or this seeding pattern would reintroduce the state-space growth
/// recorded in the developers' guide, "Kani CI policy".
fn setup_reverse_edge_proof(level: usize) -> Option<(Graph, KaniUpdateContext)> {
    let Ok(params) = HnswParams::new_for_kani(2, 2) else {
        kani::assert(false, "failed to construct bounded HNSW params");
        return None;
    };
    let max_connections = params.max_connections();
    let mut graph = setup_two_node_graph(params)?;

    if kani::any::<bool>() {
        add_edge_if_missing(&mut graph, 0, 1, level);
    }
    let ctx = KaniUpdateContext::new(0, level, max_connections);
    Some((graph, ctx))
}

/// Verifies that no node has itself as a neighbour (no self-loops).
///
/// This harness drives the production `EdgeReconciler::ensure_reverse_edge`
/// path on a bounded 2-node graph, with nondeterministic choices of whether
/// the forward edge is seeded first and whether the target is the origin or
/// node 1. A self-target must be rejected without mutation; a valid target
/// must gain its reverse edge. Both branches assert the no-self-loop
/// invariant.
///
/// The graph is bounded at two nodes and the level is a concrete argument:
/// the full reconciled-update helper and symbolic level indices push the
/// solver past the tractable CBMC state space (see the developers' guide,
/// "Kani CI policy"). Broader configurations are covered by the
/// graph-topology property suites.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0, 1), both exposing levels 0 and 1
/// - **Levels**: One concrete level per proof entry point
/// - **Edges**: Nondeterministic forward-edge seeding
/// - **Targets**: Origin (rejected) or node 1 (reconciled)
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(4)]
fn verify_no_self_loops_2_nodes_base_layer() {
    check_no_self_loops_at_level(0);
}

/// Level-1 sibling of [`verify_no_self_loops_2_nodes_base_layer`].
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(4)]
fn verify_no_self_loops_2_nodes_upper_layer() {
    check_no_self_loops_at_level(1);
}

/// Snapshot of one node's selected-level neighbour list.
///
/// Absence is distinct from emptiness, so a node or level that disappears
/// cannot compare equal to a present but empty list. Comparing the length also
/// rejects a duplicate entry; a first-entry-only snapshot would miss one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelSnapshot {
    /// The node is absent, or does not expose the selected level.
    Absent,
    /// The level exists with the recorded number of entries and first entry.
    Present {
        /// Number of entries in the selected-level list.
        len: usize,
        /// First entry of the list, or `None` when it is empty.
        first: Option<usize>,
    },
}

/// Captures a node's selected-level list without allocating.
///
/// The bounded two-node fixture gives each list at most one entry before the
/// call, so the length and first entry describe the whole pre-call list. A
/// fixed-size value keeps the symbolic state free of heap vectors and array
/// constants, whose allocation identity is expensive for the solver.
fn selected_level_snapshot(graph: &Graph, node_id: usize, level: usize) -> LevelSnapshot {
    graph.node(node_id).map_or(LevelSnapshot::Absent, |node| {
        if level >= node.level_count() {
            return LevelSnapshot::Absent;
        }
        let neighbours = node.neighbours(level);
        LevelSnapshot::Present {
            len: neighbours.len(),
            first: neighbours.first().copied(),
        }
    })
}

/// Shared body for the per-level no-self-loop proofs.
fn check_no_self_loops_at_level(level: usize) {
    let Some((mut graph, ctx)) = setup_reverse_edge_proof(level) else {
        return;
    };

    // Branch before the call so each target reaches the reconciler as a
    // literal index. A symbolic node id multiplies solver aliasing through
    // every `node_mut` and `neighbours(level)` access (see the developers'
    // guide, "Kani CI policy").
    if kani::any::<bool>() {
        check_self_target_rejected(&mut graph, ctx, level);
    } else {
        check_valid_target_reconciled(&mut graph, ctx, level);
    }
}

/// Proves that a self-target is rejected without mutating either node.
fn check_self_target_rejected(graph: &mut Graph, ctx: KaniUpdateContext, level: usize) {
    kani::cover!(true, "self-target branch is reachable");
    let origin_before = selected_level_snapshot(graph, 0, level);
    let target_before = selected_level_snapshot(graph, 1, level);

    let added = ensure_reverse_edge_for_kani(graph, ctx, 0);

    kani::assert(!added, "self-target reconciliation must be rejected");
    kani::assert(
        selected_level_snapshot(graph, 0, level) == origin_before,
        "rejected self-target must not change the origin's neighbours",
    );
    kani::assert(
        selected_level_snapshot(graph, 1, level) == target_before,
        "rejected self-target must not change the target's neighbours",
    );
    kani::assert(has_no_self_loops(graph), "no self-loops invariant violated");
    kani::cover!(true, "self-target rejection completes");
}

/// Proves that a valid target gains its reverse edge without a self-loop.
fn check_valid_target_reconciled(graph: &mut Graph, ctx: KaniUpdateContext, level: usize) {
    kani::cover!(true, "valid-target branch is reachable");
    let added = ensure_reverse_edge_for_kani(graph, ctx, 1);

    kani::assert(added, "reverse edge must be ensured");
    kani::assert(
        selected_level_snapshot(graph, 1, level)
            == LevelSnapshot::Present {
                len: 1,
                first: Some(0),
            },
        "valid reconciliation must link the target back to the origin exactly once",
    );
    kani::assert(has_no_self_loops(graph), "no self-loops invariant violated");
    kani::cover!(true, "valid-target reconciliation completes");
}

/// Verifies that neighbour lists contain no duplicates.
///
/// This harness drives `EdgeReconciler::ensure_reverse_edge` twice for the
/// same `(origin, target, level)` tuple, with nondeterministic forward-edge
/// seeding, and asserts that the repeated reconciliation never duplicates a
/// neighbour entry.
///
/// The bounds are chosen for the same tractability reason as
/// [`verify_no_self_loops_2_nodes_base_layer`].
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0, 1), both exposing levels 0 and 1
/// - **Levels**: One concrete level per proof entry point
/// - **Updates**: Two reconciliations of the same edge
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(4)]
fn verify_neighbour_uniqueness_2_nodes_base_layer() {
    check_neighbour_uniqueness_at_level(0);
}

/// Level-1 sibling of [`verify_neighbour_uniqueness_2_nodes_base_layer`].
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(4)]
fn verify_neighbour_uniqueness_2_nodes_upper_layer() {
    check_neighbour_uniqueness_at_level(1);
}

/// Shared body for the per-level neighbour-uniqueness proofs.
fn check_neighbour_uniqueness_at_level(level: usize) {
    let Some((mut graph, ctx)) = setup_reverse_edge_proof(level) else {
        return;
    };
    let origin_before = selected_level_snapshot(&graph, 0, level);

    let first = ensure_reverse_edge_for_kani(&mut graph, ctx, 1);
    kani::assert(first, "first reconciliation must succeed");
    // The wrapper assumes deduplicated lists, so assert that here: a duplicate
    // left by the first call would otherwise make the second call vacuous.
    assert_single_reverse_edge(&graph, level, origin_before);

    let second = ensure_reverse_edge_for_kani(&mut graph, ctx, 1);
    kani::assert(second, "repeated reconciliation must succeed");
    assert_single_reverse_edge(&graph, level, origin_before);
    kani::cover!(true, "repeated reconciliation completes");
}

/// Asserts that the target links back exactly once and nothing else changed.
///
/// The exact lists are written out, so the proof does not rest on the shared
/// duplicate predicate alone.
fn assert_single_reverse_edge(graph: &Graph, level: usize, origin_before: LevelSnapshot) {
    kani::assert(
        graph_neighbours_are_unique(graph),
        "neighbour uniqueness invariant violated",
    );
    kani::assert(
        selected_level_snapshot(graph, 1, level)
            == LevelSnapshot::Present {
                len: 1,
                first: Some(0),
            },
        "the target must link back to the origin exactly once",
    );
    kani::assert(
        selected_level_snapshot(graph, 0, level) == origin_before,
        "reconciliation must not change the origin's neighbours",
    );
}

/// Models strict entry promotion as a four-value maximum selection.
///
/// This harness applies the shared production predicate
/// [`Graph::should_promote_entry`] to a standalone [`EntryPoint`] and four
/// nondeterministic levels bounded to `0..=2`. It proves that the resulting
/// model entry names one of the four values at a maximal level, and that the
/// modelled value is the node's own level.
///
/// It is deliberately *not* a graph or executor proof: it constructs no
/// `Graph`, calls no insertion path, and does not show that production applies
/// its own predicate or writes the entry. Those obligations belong to
/// [`super::entry_transition`], whose harnesses drive real `insert_first` and
/// `attach_node` plus the extracted `InsertionExecutor::prepares_entry_promotion`
/// and `InsertionExecutor::apply_prepared_promotion` methods. The ordinary
/// executor twins cover the `apply` and `commit` call sites.
///
/// # Verification Bounds
///
/// - **Values**: 4 modelled nodes (IDs 0, 1, 2, 3)
/// - **Levels**: `0..=2` for every value
/// - **Updates**: Three modelled promotions through the shared predicate
///
/// # Invariant Under Test
///
/// The model entry references one of the four values, reports that value's
/// level, and its level is at least every modelled level.
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(12)]
fn verify_entry_point_validity_4_nodes() {
    let levels = [
        bounded_entry_level_for_kani(),
        bounded_entry_level_for_kani(),
        bounded_entry_level_for_kani(),
        bounded_entry_level_for_kani(),
    ];
    let mut entry = EntryPoint {
        node: 0,
        level: levels[0],
    };
    promote_entry_model_for_kani(&mut entry, 1, levels[1]);
    promote_entry_model_for_kani(&mut entry, 2, levels[2]);
    promote_entry_model_for_kani(&mut entry, 3, levels[3]);
    kani::assert(
        entry_is_valid_for_kani(entry, &levels),
        "entry-point validity invariant violated",
    );
}

/// Draws a nondeterministic node level bounded to the proof domain.
fn bounded_entry_level_for_kani() -> usize {
    let level: usize = kani::any();
    kani::assume(level <= 2);
    level
}

/// Applies the shared production entry-promotion predicate to the model entry.
fn promote_entry_model_for_kani(entry: &mut EntryPoint, node: usize, level: usize) {
    if Graph::should_promote_entry(Some(*entry), level) {
        *entry = EntryPoint { node, level };
    }
}

/// Reports whether the entry references a valid node at the maximum level.
///
/// Maximality uses the runtime checker's `is_above_entry`, not the promotion
/// predicate that the model applies.
fn entry_is_valid_for_kani(entry: EntryPoint, levels: &[usize; 4]) -> bool {
    entry.node < levels.len()
        && entry.level == levels[entry.node]
        && !levels
            .iter()
            .any(|&level| is_above_entry(entry.level, level))
}
