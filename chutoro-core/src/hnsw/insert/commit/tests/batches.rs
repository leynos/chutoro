//! Generated batches that remove base-layer neighbours while forcing an
//! upper-layer eviction.

use super::*;
use crate::hnsw::CpuHnsw;
use proptest::{
    prelude::*,
    strategy::ValueTree as _,
    test_runner::{TestCaseError, TestRunner},
};

/// Entry node, and the origin of the generated base-layer update.
const ENTRY: usize = 0;
/// Node inserted by every batch.
const NEW_NODE: usize = 4;
/// Node whose only base-layer neighbour is the entry.
const LEAF: usize = 5;
/// Slots for the path, the new node and the leaf.
const NODE_COUNT: usize = 6;

/// How the batch rewrites the entry's base list, seeded as `[1, LEAF]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryBaseUpdate {
    /// The entry is not a base-layer update origin.
    Keep,
    /// Remove the leaf and retain the path neighbour.
    DropLeaf,
    /// Remove both neighbours in favour of the new node.
    ReplaceWithNewNode,
}

impl EntryBaseUpdate {
    /// Returns the entry's replacement base list, if the batch rewrites it.
    fn neighbours(self) -> Option<Vec<usize>> {
        match self {
            Self::Keep => None,
            Self::DropLeaf => Some(vec![1]),
            Self::ReplaceWithNewNode => Some(vec![NEW_NODE]),
        }
    }

    /// Reports whether the update removes the leaf's only base-layer edge, so
    /// the leaf stays isolated unless the commit path repairs it.
    fn isolates_leaf(self) -> bool {
        self.neighbours().is_some_and(|list| !list.contains(&LEAF))
    }
}

/// One generated batch shape.
#[derive(Clone, Copy, Debug)]
struct BatchCase {
    /// Level-1 roles: update owner, saturated node, its victim and a spare.
    order: [usize; 4],
    /// Whether a later update reconnects the evicted victim.
    reconnect: bool,
    /// Whether the owner's update also removes a level-1 neighbour.
    replace_first: bool,
    /// Base-layer rewrite applied to the entry.
    entry_base: EntryBaseUpdate,
    /// Whether that rewrite precedes the other updates.
    entry_first: bool,
}

/// Generates the batch shapes.
fn batch_case() -> impl Strategy<Value = BatchCase> {
    (
        Just([0_usize, 1, 2, 3]).prop_shuffle(),
        any::<bool>(),
        any::<bool>(),
        prop_oneof![
            Just(EntryBaseUpdate::Keep),
            Just(EntryBaseUpdate::DropLeaf),
            Just(EntryBaseUpdate::ReplaceWithNewNode),
        ],
        any::<bool>(),
    )
        .prop_map(
            |(order, reconnect, replace_first, entry_base, entry_first)| BatchCase {
                order,
                reconnect,
                replace_first,
                entry_base,
                entry_first,
            },
        )
}

/// Builds a saturated upper layer over a connected base path with one leaf.
fn seeded_batch(case: BatchCase) -> Result<EvictionTestContext, HnswError> {
    let [owner, full, victim, spare] = case.order;
    let new_node = NewNodeContext {
        id: NEW_NODE,
        level: 1,
    };
    let params = params_one_connection()?;
    let mut batch = EvictionTestContext::seeded(params, NODE_COUNT, (full, victim), new_node)?;
    // The base limit is two, so the entry starts full.
    for (left, right) in [(ENTRY, 1), (1, 2), (2, 3), (ENTRY, LEAF)] {
        add_edge_if_missing(&mut batch.graph, left, right, 0);
        add_edge_if_missing(&mut batch.graph, right, left, 0);
    }
    if case.replace_first {
        add_edge_if_missing(&mut batch.graph, owner, spare, 1);
        add_edge_if_missing(&mut batch.graph, spare, owner, 1);
    }
    Ok(batch)
}

/// Builds the ordered staged updates for one case.
fn batch_updates(case: BatchCase) -> Vec<(StagedUpdate, Vec<usize>)> {
    let [owner, full, victim, spare] = case.order;
    let mut updates = vec![
        build_update(3, 0, vec![2, NEW_NODE], 1),
        build_update(owner, 1, vec![full], 1),
    ];
    if case.reconnect {
        updates.push(build_update(victim, 1, vec![spare], 1));
    }
    if let Some(neighbours) = case.entry_base.neighbours() {
        let position = if case.entry_first { 0 } else { updates.len() };
        updates.insert(position, build_update(ENTRY, 0, neighbours, 1));
    }
    updates
}

/// Lists every node's adjacency, one level list per bracket.
fn topology(graph: &Graph) -> String {
    graph
        .nodes_iter()
        .map(|(id, node)| {
            let levels = (0..node.level_count())
                .map(|level| node.neighbours(level))
                .collect::<Vec<_>>();
            format!(" {id}:{levels:?}")
        })
        .collect::<Vec<_>>()
        .concat()
}

/// Commits one generated batch and checks the resulting topology.
fn check_batch(case: BatchCase) -> Result<(), TestCaseError> {
    let [owner, full, victim, _] = case.order;
    let params = params_one_connection().map_err(|err| TestCaseError::fail(err.to_string()))?;
    let index = CpuHnsw::with_capacity(params, NODE_COUNT)
        .map_err(|err| TestCaseError::fail(err.to_string()))?;
    let batch = seeded_batch(case).map_err(|err| TestCaseError::fail(err.to_string()))?;
    let updates = batch_updates(case);
    let context = format!(
        "{case:?}\nupdates (node, level, neighbours): {:?}\nseeded topology:{}",
        updates
            .iter()
            .map(|(update, list)| (update.node, update.ctx.level, list))
            .collect::<Vec<_>>(),
        topology(&batch.graph),
    );

    let graph = batch
        .apply_updates(updates)
        .map_err(|err| TestCaseError::fail(format!("commit failed: {err}\n{context}")))?;
    let report = format!("{context}\ncommitted topology:{}", topology(&graph));

    let node = graph
        .node(victim)
        .ok_or_else(|| TestCaseError::fail(format!("victim missing\n{report}")))?;
    prop_assert_eq!(node.neighbours(1).is_empty(), !case.reconnect, "{}", report);
    assert_no_edge(&graph, victim, full, 1);
    assert_bidirectional_edge!(&graph, owner, full, 1);
    *index
        .graph
        .write()
        .map_err(|err| TestCaseError::fail(err.to_string()))? = graph;
    let verdict = index.invariants().check_all();
    prop_assert!(verdict.is_ok(), "{verdict:?}\n{report}");
    Ok(())
}

proptest! {
    #[test]
    fn commit_batches_preserve_invariants(case in batch_case()) {
        check_batch(case)?;
    }
}

/// Guards the generator: it must reach batches that would strand a base node
/// without repair, as well as batches that leave the base layer alone.
#[test]
fn batch_strategy_reaches_both_base_isolation_classes() {
    let mut runner = TestRunner::deterministic();
    let strategy = batch_case();
    let classes = (0..64)
        .map(|_| {
            strategy
                .new_tree(&mut runner)
                .expect("the strategy has no rejection filters")
                .current()
                .entry_base
                .isolates_leaf()
        })
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(classes.len(), 2, "both classes must be generated");
}

/// Pins the premise of `isolates_leaf`: the entry is the leaf's only base
/// neighbour before the commit, and the commit links them again.
#[rstest]
#[case::drop_leaf(EntryBaseUpdate::DropLeaf)]
#[case::replace_with_new_node(EntryBaseUpdate::ReplaceWithNewNode)]
fn entry_base_update_strands_the_leaf_until_repaired(#[case] entry_base: EntryBaseUpdate) {
    let case = BatchCase {
        order: [0, 1, 2, 3],
        reconnect: false,
        replace_first: false,
        entry_base,
        entry_first: true,
    };
    let batch = seeded_batch(case).expect("seeded batch");
    let leaf = batch.graph.node(LEAF).expect("leaf exists");
    assert_eq!(leaf.neighbours(0), [ENTRY]);
    assert!(entry_base.isolates_leaf());

    let graph = batch
        .apply_updates(batch_updates(case))
        .expect("production commit");
    assert_bidirectional_edge!(&graph, ENTRY, LEAF, 0);
}
