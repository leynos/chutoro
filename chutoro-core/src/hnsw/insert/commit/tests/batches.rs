//! Generated insertions that remove base-layer neighbours while forcing an
//! upper-layer eviction.
//!
//! Each batch goes through [`InsertionExecutor::commit`], so the properties
//! hold for the finished graph, after deferred scrubs, new-node healing and
//! base-layer repair. Batches are staged by hand because the planner would
//! rarely choose lists that isolate a node.

use std::{
    any::Any,
    collections::HashSet,
    panic::{AssertUnwindSafe, catch_unwind},
};

use super::*;
use crate::hnsw::{
    CpuHnsw,
    insert::{
        executor::InsertionExecutor,
        types::{PreparedInsertion, StagedUpdate},
    },
    tests::base_layer_reachability::unreachable_base_layer_nodes,
};
use proptest::{
    prelude::*,
    strategy::ValueTree as _,
    test_runner::{TestCaseError, TestRunner},
};

/// Entry node, and the origin of the generated base-layer update.
const ENTRY: usize = 0;
/// Node whose only base-layer neighbour is the entry.
const LEAF: usize = 4;
/// Node inserted by every batch.
const NEW_NODE: usize = 5;
/// Slots for the path, the new node and the leaf.
const NODE_COUNT: usize = 6;

/// How the batch rewrites the entry's base list, seeded as `[1, LEAF]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum EntryBaseUpdate {
    /// The entry is not a base-layer update origin.
    Keep,
    /// Remove the leaf and retain the path neighbour.
    DropLeaf,
    /// Remove the path neighbour and retain the leaf. Every node keeps a
    /// neighbour, so only a reachability check can find the split.
    DropPath,
    /// Remove both neighbours in favour of the new node.
    ReplaceWithNewNode,
}

impl EntryBaseUpdate {
    /// Returns the entry's replacement base list, if the batch rewrites it.
    fn neighbours(self) -> Option<Vec<usize>> {
        match self {
            Self::Keep => None,
            Self::DropLeaf => Some(vec![1]),
            Self::DropPath => Some(vec![LEAF]),
            Self::ReplaceWithNewNode => Some(vec![NEW_NODE]),
        }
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
    /// Level of the inserted node. Healing links it at level 1 only when it
    /// reaches that level.
    new_level: usize,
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
            Just(EntryBaseUpdate::DropPath),
            Just(EntryBaseUpdate::ReplaceWithNewNode),
        ],
        any::<bool>(),
        0_usize..=1,
    )
        .prop_map(
            |(order, reconnect, replace_first, entry_base, entry_first, new_level)| BatchCase {
                order,
                reconnect,
                replace_first,
                entry_base,
                entry_first,
                new_level,
            },
        )
}

/// Seeds a saturated upper layer over a connected base path with one leaf.
fn seed_graph(graph: &mut Graph, case: BatchCase) -> Result<(), HnswError> {
    let [owner, full, victim, spare] = case.order;
    for (node, sequence) in (0..NEW_NODE).zip(0..) {
        insert_node(graph, node, 1, sequence)?;
    }
    let mut edges = vec![
        (full, victim, 1),
        // The base limit is two, so the entry starts full.
        (ENTRY, 1, 0),
        (1, 2, 0),
        (2, 3, 0),
        (ENTRY, LEAF, 0),
    ];
    if case.replace_first {
        edges.push((owner, spare, 1));
    }
    for (left, right, level) in edges {
        add_edge_if_missing(graph, left, right, level);
        add_edge_if_missing(graph, right, left, level);
    }
    Ok(())
}

/// Stages the insertion for one case, with its updates in commit order.
fn staged_insertion(case: BatchCase) -> PreparedInsertion {
    let [owner, full, victim, spare] = case.order;
    // The commit writes each update's candidates, since no trims are supplied.
    let mut staged = vec![
        build_update(3, 0, vec![2, NEW_NODE], 1),
        build_update(owner, 1, vec![full], 1),
    ];
    if case.reconnect {
        staged.push(build_update(victim, 1, vec![spare], 1));
    }
    if let Some(neighbours) = case.entry_base.neighbours() {
        let position = if case.entry_first { 0 } else { staged.len() };
        staged.insert(position, build_update(ENTRY, 0, neighbours, 1));
    }
    let updates: Vec<_> = staged
        .into_iter()
        .map(|update| StagedUpdate {
            node: update.node,
            ctx: update.ctx,
            candidates: update.neighbours,
        })
        .collect();
    let mut new_node_neighbours = vec![Vec::new(); case.new_level + 1];
    if let Some(base) = new_node_neighbours.first_mut() {
        base.extend(
            updates
                .iter()
                .filter(|update| update.ctx.level == 0 && update.candidates.contains(&NEW_NODE))
                .map(|update| update.node),
        );
    }
    PreparedInsertion {
        node: NodeContext {
            node: NEW_NODE,
            level: case.new_level,
            sequence: 5,
        },
        // The entry already reaches level 1, the highest generated level.
        promote_entry: false,
        new_node_neighbours,
        updates,
        max_connections: 1,
    }
}

/// Reads one adjacency list; a missing node or level has no neighbours.
fn neighbours_at(graph: &Graph, node: usize, level: usize) -> &[usize] {
    graph
        .node(node)
        .filter(|found| level < found.level_count())
        .map_or(&[], |found| found.neighbours(level))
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

/// Reads the message of a caught panic.
fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("no panic message")
}

/// Runs a commit and reports the topology it left.
///
/// The commit audits itself and panics on a violation, which would otherwise
/// skip the report. Turning the panic into a failed case keeps both the report
/// and shrinking.
fn commit_with_report(
    graph: &mut Graph,
    context: &str,
    commit: impl FnOnce(&mut Graph) -> Result<(), HnswError>,
) -> Result<String, TestCaseError> {
    let outcome = catch_unwind(AssertUnwindSafe(|| commit(&mut *graph)));
    let report = format!("{context}\ntopology after commit:{}", topology(graph));
    match outcome {
        Ok(Ok(())) => Ok(report),
        Ok(Err(err)) => Err(TestCaseError::fail(format!(
            "commit failed: {err}\n{report}"
        ))),
        Err(payload) => Err(TestCaseError::fail(format!(
            "commit panicked: {}\n{report}",
            panic_message(payload.as_ref())
        ))),
    }
}

/// Commits one generated insertion and checks the finished graph.
fn check_batch(case: BatchCase) -> Result<(), TestCaseError> {
    let [owner, full, victim, spare] = case.order;
    let fail = |err: HnswError| TestCaseError::fail(err.to_string());
    let index =
        CpuHnsw::with_capacity(params_one_connection().map_err(fail)?, NODE_COUNT).map_err(fail)?;
    let report = {
        let mut graph = index
            .graph
            .write()
            .map_err(|err| TestCaseError::fail(err.to_string()))?;
        seed_graph(&mut graph, case).map_err(fail)?;
        let insertion = staged_insertion(case);
        let context = format!(
            "{case:?}\nupdates (node, level, neighbours): {:?}\nseeded topology:{}",
            insertion
                .updates
                .iter()
                .map(|update| (update.node, update.ctx.level, &update.candidates))
                .collect::<Vec<_>>(),
            topology(&graph),
        );
        let report = commit_with_report(&mut graph, &context, |target| {
            InsertionExecutor::new(target).commit(insertion, Vec::new())
        })?;

        // `check_all()` accepts a path through any level, so an upper-layer link
        // can hide a base-layer split.
        let unreachable = unreachable_base_layer_nodes(&graph)
            .map_err(|err| TestCaseError::fail(format!("{err:?}\n{report}")))?;
        prop_assert!(unreachable.is_empty(), "split at {unreachable:?}\n{report}");
        let victim_links = neighbours_at(&graph, victim, 1);
        let full_links = neighbours_at(&graph, full, 1);
        prop_assert!(!victim_links.contains(&full), "victim kept\n{}", report);
        prop_assert!(!full_links.contains(&victim), "victim kept\n{}", report);
        if case.new_level == 0 {
            // Healing a level-1 node may displace these links; a base-only
            // node must leave them as the batch wrote them.
            let rejoined = if case.reconnect {
                vec![spare]
            } else {
                Vec::new()
            };
            prop_assert_eq!(full_links, &[owner], "owner lost\n{}", report);
            prop_assert_eq!(victim_links, rejoined, "victim links\n{}", report);
        }
        report
    };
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

/// Guards the generator: every entry rewrite must occur at both levels.
#[test]
fn batch_strategy_reaches_every_entry_rewrite_and_level() {
    let mut runner = TestRunner::deterministic();
    let strategy = batch_case();
    let reached = (0..128)
        .map(|_| {
            let case = strategy
                .new_tree(&mut runner)
                .expect("the strategy has no rejection filters")
                .current();
            (case.entry_base, case.new_level)
        })
        .collect::<HashSet<_>>();
    assert_eq!(reached.len(), 8, "reached only {reached:?}");
}

/// Pins the premise of the rewrites: each one strands base nodes by itself, so
/// the property passes only if the commit repairs them.
#[rstest]
#[case::drop_leaf(EntryBaseUpdate::DropLeaf, &[LEAF])]
#[case::drop_path(EntryBaseUpdate::DropPath, &[1, 2, 3])]
#[case::replace_with_new_node(EntryBaseUpdate::ReplaceWithNewNode, &[1, 2, 3, LEAF])]
fn entry_rewrites_strand_base_nodes_without_repair(
    #[case] entry_base: EntryBaseUpdate,
    #[case] stranded: &[usize],
) {
    let case = BatchCase {
        order: [0, 1, 2, 3],
        reconnect: false,
        replace_first: false,
        entry_base,
        entry_first: true,
        new_level: 0,
    };
    let params = params_one_connection().expect("test parameters must be valid");
    let mut graph = Graph::with_capacity(params, NODE_COUNT);
    seed_graph(&mut graph, case).expect("seeded graph");
    let seeded = unreachable_base_layer_nodes(&graph).expect("the oracle must read the graph");
    assert!(seeded.is_empty(), "the seed must be connected");

    let kept = entry_base.neighbours().expect("the rewrite has a list");
    graph
        .node_mut(ENTRY)
        .and_then(|node| node.neighbours_mut(0))
        .expect("entry base list")
        .retain(|neighbour| kept.contains(neighbour));
    assert_eq!(
        unreachable_base_layer_nodes(&graph).expect("the oracle must read the graph"),
        stranded
    );
}

/// How a commit can stop before the property reaches its own checks.
#[derive(Clone, Copy, Debug)]
enum CommitFailure {
    /// The commit returns an error.
    Error,
    /// The commit's own audit panics.
    Panic,
}

#[rstest]
#[case::error(CommitFailure::Error, "commit failed")]
#[case::panic(CommitFailure::Panic, "commit panicked: audit failed")]
fn stopped_commits_report_updates_and_topology(
    #[case] failure: CommitFailure,
    #[case] reason: &str,
) {
    let params = params_one_connection().expect("test parameters must be valid");
    let mut graph = Graph::with_capacity(params, NODE_COUNT);
    let error = commit_with_report(&mut graph, "ordered updates", |target| {
        insert_node(target, ENTRY, 0, 0)?;
        match failure {
            CommitFailure::Error => insert_node(target, NODE_COUNT, 0, 1),
            CommitFailure::Panic => panic!("audit failed"),
        }
    })
    .expect_err("the commit stops early")
    .to_string();
    for part in [reason, "ordered updates", "topology after commit: 0:[[]]"] {
        assert!(error.contains(part), "missing {part:?} in {error}");
    }
}
