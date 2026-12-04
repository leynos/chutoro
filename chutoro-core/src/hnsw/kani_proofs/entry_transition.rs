//! Kani harnesses for the production entry-point transition.
//!
//! Each harness builds a concrete two-node graph, calls the real
//! [`Graph::insert_first`], [`InsertionExecutor::apply`], and
//! [`InsertionExecutor::commit`], and asserts the whole resulting entry point
//! and both node level counts. The graph-level tie harness calls
//! [`Graph::promote_entry`] directly.
//!
//! The fixtures are concrete because the obligation is a state-write
//! obligation, not a symbolic-graph invariant: CBMC must see the production
//! writes that a model would hide. `kani::cover!` witnesses show that the
//! promotion and tie conclusions are reachable rather than vacuous.
//!
//! The staging and commit paths allocate vectors and consult hash-keyed
//! staging lists. Under Kani those collections resolve to the bounded
//! linear-scan substitutes in `insert::bounded_collections`, which preserve
//! the operations production calls. Ordinary tests pin the substitutes, and
//! the proof ledger records the substitution.

use crate::hnsw::{
    graph::{ApplyContext, Graph, NodeContext},
    insert::{InsertionExecutor, TrimResult},
    params::HnswParams,
    types::{EntryPoint, InsertionPlan, LayerPlan, Neighbour},
};

/// Returns the bounded fixture parameters, or `None` after asserting failure.
fn bounded_params() -> Option<HnswParams> {
    let Ok(params) = HnswParams::new(2, 4) else {
        kani::assert(false, "bounded HNSW parameters must be valid");
        return None;
    };
    Some(params.with_max_level(1))
}

/// Builds the two-node graph with node 0 inserted at `entry_level`.
///
/// Asserts the complete initial entry point and node 0's exact level count so
/// a broken `insert_first` cannot satisfy a later assertion vacuously.
fn two_node_graph(entry_level: usize) -> Option<(Graph, HnswParams)> {
    let params = bounded_params()?;
    let mut graph = Graph::with_capacity(params.clone(), 2);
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
        "insert_first must give node 0 exactly entry_level + 1 levels",
    );
    Some((graph, params))
}

/// Applies and commits node 1 at `level`, returning the prepared flag.
///
/// The single base-layer plan names node 0. With the bounded connection limit
/// the staged list has spare capacity, so the fixture expects no trim jobs; a
/// production change that starts trimming this fixture fails the explicit
/// assertion instead of silently discarding a result.
fn insert_second_node(graph: &mut Graph, params: &HnswParams, level: usize) -> Option<bool> {
    let plan = InsertionPlan {
        layers: vec![LayerPlan {
            level: 0,
            neighbours: vec![Neighbour {
                id: 0,
                distance: 0.0,
            }],
        }],
    };

    let (prepared, trim_jobs) = {
        let mut executor = InsertionExecutor::new(graph);
        let Ok(result) = executor.apply(
            NodeContext {
                node: 1,
                level,
                sequence: 1,
            },
            ApplyContext { params, plan },
        ) else {
            kani::assert(false, "apply must succeed for the bounded fixture");
            return None;
        };
        result
    };
    let promote_entry = prepared.promote_entry;
    kani::assert(
        trim_jobs.is_empty(),
        "the bounded fixture must not produce trim jobs",
    );

    let trims: Vec<TrimResult> = trim_jobs
        .into_iter()
        .map(|job| TrimResult {
            node: job.node,
            ctx: job.ctx,
            neighbours: job.candidates,
        })
        .collect();

    let mut executor = InsertionExecutor::new(graph);
    let Ok(()) = executor.commit(prepared, trims) else {
        kani::assert(false, "commit must succeed for the bounded fixture");
        return None;
    };
    Some(promote_entry)
}

/// Reports whether the entry is exactly `node` at `level`.
fn entry_is(graph: &Graph, node: usize, level: usize) -> bool {
    graph.entry() == Some(EntryPoint { node, level })
}

/// Reports whether node `id` exposes exactly `levels` levels.
fn node_has_levels(graph: &Graph, id: usize, levels: usize) -> bool {
    graph
        .node(id)
        .is_some_and(|node| node.level_count() == levels)
}

/// Reports whether nodes 0 and 1 retain reciprocal base-layer links.
fn base_lists_are_reciprocal(graph: &Graph) -> bool {
    graph
        .node(0)
        .is_some_and(|node| node.neighbours(0).contains(&1))
        && graph
            .node(1)
            .is_some_and(|node| node.neighbours(0).contains(&0))
}

/// Verifies that a level-1 insertion promotes the entry from node 0 to node 1.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1)
/// - **Levels**: Node 0 at level 0; node 1 inserted at level 1
/// - **Updates**: One real `apply` and `commit`, no trim jobs
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn verify_entry_transition_promotes_to_level_one() {
    let Some((mut graph, params)) = two_node_graph(0) else {
        return;
    };
    let Some(prepared_promote) = insert_second_node(&mut graph, &params, 1) else {
        return;
    };

    kani::assert(
        prepared_promote,
        "a level-1 insertion above a level-0 entry must prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 1, 1),
        "commit must write the whole promoted entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 2),
        "the promoted node must expose levels 0 and 1",
    );
    kani::assert(
        node_has_levels(&graph, 0, 1),
        "the former entry must keep its single level",
    );
    kani::assert(
        base_lists_are_reciprocal(&graph),
        "the former entry must remain attached at the base layer",
    );
    kani::cover!(
        entry_is(&graph, 1, 1),
        "promotion witness: the executor wrote node 1 at level 1"
    );
}

/// Verifies that a level-1 insertion tied with the entry does not promote.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1), both at level 1
/// - **Updates**: One real `apply` and `commit`, no trim jobs
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn verify_entry_transition_level_one_tie_retains_entry() {
    let Some((mut graph, params)) = two_node_graph(1) else {
        return;
    };
    let Some(prepared_promote) = insert_second_node(&mut graph, &params, 1) else {
        return;
    };

    kani::assert(
        !prepared_promote,
        "an equal-level insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 1),
        "commit must retain the complete tied entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 2),
        "the tied node must still expose both levels",
    );
    kani::assert(
        node_has_levels(&graph, 0, 2),
        "the retained entry must keep both levels",
    );
    kani::assert(
        base_lists_are_reciprocal(&graph),
        "the retained entry must remain attached at the base layer",
    );
    kani::cover!(
        entry_is(&graph, 0, 1),
        "tie witness: the executor retained node 0 at level 1"
    );
}

/// Verifies that a level-0 insertion tied with a level-0 entry does not promote.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1), both at level 0
/// - **Updates**: One real `apply` and `commit`, no trim jobs
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn verify_entry_transition_level_zero_tie_retains_entry() {
    let Some((mut graph, params)) = two_node_graph(0) else {
        return;
    };
    let Some(prepared_promote) = insert_second_node(&mut graph, &params, 0) else {
        return;
    };

    kani::assert(
        !prepared_promote,
        "an equal-level base insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 0),
        "commit must retain the complete level-zero entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 1),
        "the tied base node must expose one level",
    );
    kani::assert(
        node_has_levels(&graph, 0, 1),
        "the retained base entry must keep one level",
    );
    kani::assert(
        base_lists_are_reciprocal(&graph),
        "the retained base entry must remain attached",
    );
    kani::cover!(
        entry_is(&graph, 0, 0),
        "base tie witness: the executor retained node 0 at level 0"
    );
}

/// Verifies that a lower-level insertion never demotes the entry.
///
/// # Verification Bounds
///
/// - **Nodes**: 2 (IDs 0 and 1)
/// - **Levels**: Node 0 at level 1; node 1 inserted at level 0
/// - **Updates**: One real `apply` and `commit`, no trim jobs
#[kani::proof]
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn verify_entry_transition_lower_level_retains_entry() {
    let Some((mut graph, params)) = two_node_graph(1) else {
        return;
    };
    let Some(prepared_promote) = insert_second_node(&mut graph, &params, 0) else {
        return;
    };

    kani::assert(
        !prepared_promote,
        "a lower-level insertion must not prepare promotion",
    );
    kani::assert(
        entry_is(&graph, 0, 1),
        "commit must retain the complete higher entry point",
    );
    kani::assert(
        node_has_levels(&graph, 1, 1),
        "the lower-level node must expose one level",
    );
    kani::assert(
        node_has_levels(&graph, 0, 2),
        "the retained entry must keep both levels",
    );
    kani::assert(
        base_lists_are_reciprocal(&graph),
        "the retained entry must remain attached at the base layer",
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
#[kani::solver(cadical)]
#[kani::unwind(8)]
fn verify_promote_entry_tie_retains_entry() {
    let Some((mut graph, _params)) = two_node_graph(0) else {
        return;
    };
    let Ok(()) = graph.attach_node(NodeContext {
        node: 1,
        level: 0,
        sequence: 1,
    }) else {
        kani::assert(false, "direct attach must succeed");
        return;
    };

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
