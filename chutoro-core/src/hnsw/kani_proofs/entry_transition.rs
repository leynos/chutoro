//! Kani harnesses for the production entry-point transition.
//!
//! A first attempt drove the full `InsertionExecutor::apply` and `commit` path
//! on a concrete two-node graph. It did not conclude within the practical
//! budget: at `#[kani::unwind(16)]` it exceeded 8 GiB after 25 minutes, and at
//! unwind 8 with the debug-only reciprocity audit removed, kissat did not
//! conclude within 21 minutes at 2.27 GiB. The cadical retry was stopped
//! during formula construction. The issue's plan therefore permits the
//! narrowest production bridge that preserves the state write.
//!
//! These harnesses call the real [`Graph::insert_first`] and
//! [`Graph::attach_node`], then drive the extracted production methods
//! [`InsertionExecutor::prepares_entry_promotion`] and
//! [`InsertionExecutor::apply_prepared_promotion`]. Those are the methods
//! `apply` and `commit` call. The ordinary twins
//! `hnsw::insert::executor::tests::entry_promotion` drive the full
//! `apply`/`commit` path and assert the same prepared flag, entry, and level
//! counts, covering the two call sites this bridge does not enter. Removing
//! the executor's promotion call therefore does not fail these harnesses; the
//! ordinary twins are the detection point for that mutation. The proof ledger
//! records the substitution and the lost coverage.

use crate::hnsw::{
    graph::{Graph, NodeContext},
    insert::InsertionExecutor,
    params::HnswParams,
    types::EntryPoint,
};

/// Returns the bounded fixture parameters, or `None` after asserting failure.
fn bounded_params() -> Option<HnswParams> {
    let Ok(params) = HnswParams::new(2, 4) else {
        kani::assert(false, "bounded HNSW parameters must be valid");
        return None;
    };
    Some(params.with_max_level(1))
}

/// Builds the first node and asserts the whole initial entry point.
fn two_node_graph(entry_level: usize) -> Option<Graph> {
    let params = bounded_params()?;
    let mut graph = Graph::with_capacity(params, 2);
    let Ok(()) = graph.insert_first(NodeContext {
        node: 0,
        level: entry_level,
        sequence: 0,
    }) else {
        kani::assert(false, "insert_first must succeed");
        return None;
    };

    kani::assert(
        graph.entry()
            == Some(EntryPoint {
                node: 0,
                level: entry_level,
            }),
        "insert_first must write the whole entry point",
    );
    kani::assert(
        graph
            .node(0)
            .is_some_and(|node| node.level_count() == entry_level + 1),
        "insert_first must give node 0 the exact level count",
    );
    Some(graph)
}

/// Attaches node 1 at `level` and asserts its exact level count.
fn attach_second_node(graph: &mut Graph, level: usize) -> bool {
    let Ok(()) = graph.attach_node(NodeContext {
        node: 1,
        level,
        sequence: 1,
    }) else {
        kani::assert(false, "attach_node must succeed");
        return false;
    };
    kani::assert(
        graph
            .node(1)
            .is_some_and(|node| node.level_count() == level + 1),
        "the attached node must expose the exact level count",
    );
    true
}

/// Returns whether the entry is exactly `node` at `level`.
fn entry_is(graph: &Graph, node: usize, level: usize) -> bool {
    graph.entry() == Some(EntryPoint { node, level })
}

/// Returns whether node `id` exposes exactly `levels` levels.
fn node_has_levels(graph: &Graph, id: usize, levels: usize) -> bool {
    graph
        .node(id)
        .is_some_and(|node| node.level_count() == levels)
}

/// Computes the production prepared flag and applies the production write.
fn apply_promotion(graph: &mut Graph, node: usize, level: usize) -> bool {
    let is_prepared = InsertionExecutor::prepares_entry_promotion(graph.entry(), level);
    InsertionExecutor::apply_prepared_promotion(graph, node, level, is_prepared);
    is_prepared
}

/// Verifies that a level-1 insertion promotes the entry from node 0 to node 1.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1)
/// - **Levels**: Node 0 at level 0; node 1 attached at level 1
/// - **Updates**: One production prepared-flag computation and state write
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(9)]
fn verify_entry_transition_promotes_to_level_one() {
    let Some(mut graph) = two_node_graph(0) else {
        return;
    };
    if !attach_second_node(&mut graph, 1) {
        return;
    }

    let is_prepared = apply_promotion(&mut graph, 1, 1);

    kani::assert(
        is_prepared,
        "a level-1 insertion above a level-0 entry must prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 1, 1),
        "the production write must store the whole promoted entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 2),
        "the promoted node must expose levels 0 and 1",
    );
    kani::assert(
        node_has_levels(&graph, 0, 1),
        "the former entry must keep its single level",
    );
    kani::cover!(
        entry_is(&graph, 1, 1),
        "promotion witness: the production write stored node 1 at level 1"
    );
}

/// Verifies that a level-1 insertion tied with the entry does not promote.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1), both at level 1
/// - **Updates**: One production prepared-flag computation and state write
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(9)]
fn verify_entry_transition_level_one_tie_retains_entry() {
    let Some(mut graph) = two_node_graph(1) else {
        return;
    };
    if !attach_second_node(&mut graph, 1) {
        return;
    }

    let is_prepared = apply_promotion(&mut graph, 1, 1);

    kani::assert(
        !is_prepared,
        "an equal-level insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 1),
        "the state write must retain the complete tied entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 2),
        "the tied node must still expose both levels",
    );
    kani::assert(
        node_has_levels(&graph, 0, 2),
        "the retained entry must keep both levels",
    );
    kani::cover!(
        entry_is(&graph, 0, 1),
        "tie witness: the production rule retained node 0 at level 1"
    );
}

/// Verifies that a level-0 insertion tied with a level-0 entry does not promote.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1), both at level 0
/// - **Updates**: One production prepared-flag computation and state write
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(9)]
fn verify_entry_transition_level_zero_tie_retains_entry() {
    let Some(mut graph) = two_node_graph(0) else {
        return;
    };
    if !attach_second_node(&mut graph, 0) {
        return;
    }

    let is_prepared = apply_promotion(&mut graph, 1, 0);

    kani::assert(
        !is_prepared,
        "an equal-level base insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 0),
        "the state write must retain the complete level-zero entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 1),
        "the tied base node must expose one level",
    );
    kani::assert(
        node_has_levels(&graph, 0, 1),
        "the retained base entry must keep one level",
    );
    kani::cover!(
        entry_is(&graph, 0, 0),
        "base tie witness: the production rule retained node 0 at level 0"
    );
}

/// Verifies that a lower-level insertion never demotes the entry.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1)
/// - **Levels**: Node 0 at level 1; node 1 attached at level 0
/// - **Updates**: One production prepared-flag computation and state write
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(9)]
fn verify_entry_transition_lower_level_retains_entry() {
    let Some(mut graph) = two_node_graph(1) else {
        return;
    };
    if !attach_second_node(&mut graph, 0) {
        return;
    }

    let is_prepared = apply_promotion(&mut graph, 1, 0);

    kani::assert(
        !is_prepared,
        "a lower-level insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 1),
        "the state write must retain the complete higher entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 1),
        "the lower-level node must expose one level",
    );
    kani::assert(
        node_has_levels(&graph, 0, 2),
        "the retained entry must keep both levels",
    );
    kani::cover!(
        entry_is(&graph, 0, 1),
        "lower-level witness: the entry stayed at level 1"
    );
}

/// Verifies the direct graph-level tie against `Graph::promote_entry`.
///
/// Node 0 is inserted at level 0 and node 1 is attached at level 0 before the
/// same-level promotion call. The harness asserts that the whole entry point
/// is unchanged and that the shared strict predicate rejects the tie.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1), both at level 0
/// - **Updates**: One direct `Graph::promote_entry` call at the entry's level
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(9)]
fn verify_promote_entry_tie_retains_entry() {
    let Some(mut graph) = two_node_graph(0) else {
        return;
    };
    if !attach_second_node(&mut graph, 0) {
        return;
    }

    let before = graph.entry();
    kani::assert(
        !Graph::should_promote_entry(before, 0),
        "the shared predicate must reject an equal level",
    );
    graph.promote_entry(1, 0);

    kani::assert(
        entry_is(&graph, 0, 0),
        "a same-level promotion call must retain the whole entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 1),
        "the directly attached node must keep its single level",
    );
    kani::assert(
        node_has_levels(&graph, 0, 1),
        "the retained entry must keep its single level",
    );
    kani::cover!(
        entry_is(&graph, 0, 0),
        "direct tie witness: promote_entry rejected the equal level"
    );
}
