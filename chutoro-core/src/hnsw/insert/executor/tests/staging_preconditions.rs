//! Property evidence that production staging and commit match the model in
//! `verus/insertion_commit.rs`.
//!
//! The generator supplies one layer plan per level up to the lower of the new
//! node's and the entry's, as the planner does, over a reciprocal graph within its
//! degree bounds. Staging does not fix the order of
//! the updates (it drains a `HashMap`), so no staged order is asserted. Commit
//! writes in the order it receives, so each case also generates that order.

use std::{collections::HashSet, fmt::Display};

use proptest::{
    prelude::*,
    strategy::ValueTree as _,
    test_runner::{TestCaseError, TestRunner},
};

use super::*;
use crate::{hnsw::CpuHnsw, test_utils::NumericTestSource};

/// Largest number of existing nodes in a generated graph.
const MAX_EXISTING: usize = 8;

/// Level of the entry node, which is the tallest existing node.
const ENTRY_LEVEL: usize = 1;

/// One generated graph and insertion plan.
#[derive(Clone, Debug)]
struct StagingCase {
    max_connections: usize,
    /// Number of nodes already in the graph.
    existing: usize,
    /// Level of each node slot. The first existing node is the entry instead.
    levels: Vec<usize>,
    /// Slot taken by the new node, which moves it through the sorted order.
    new_node: usize,
    new_level: usize,
    /// Reciprocal edges to attempt, as `(left, right, level)`.
    edges: Vec<(usize, usize, usize)>,
    /// Planned neighbour order and count for levels 0 and 1.
    plans: [(Vec<usize>, usize); 2],
    /// Node slots in the order that commit writes their updates.
    commit_order: Vec<usize>,
}

/// Generates a plan order over every possible node slot.
fn plan_order() -> impl Strategy<Value = (Vec<usize>, usize)> {
    let slots = (0..=MAX_EXISTING).collect::<Vec<_>>();
    (Just(slots).prop_shuffle(), 1..=MAX_EXISTING)
}

/// Generates graph and plan shapes.
fn staging_case() -> impl Strategy<Value = StagingCase> {
    let slot = 0..=MAX_EXISTING;
    (
        (1_usize..=2, 1..=MAX_EXISTING, 0..=ENTRY_LEVEL + 2),
        prop::collection::vec(0..=ENTRY_LEVEL, MAX_EXISTING + 1),
        any::<prop::sample::Index>(),
        prop::collection::vec((slot.clone(), slot, 0_usize..=1), 0..64),
        [plan_order(), plan_order()],
        plan_order(),
    )
        .prop_map(
            |(
                (max_connections, existing, new_level),
                levels,
                new_node,
                edges,
                plans,
                (commit_order, _),
            )| StagingCase {
                max_connections,
                existing,
                levels,
                new_node: new_node.index(existing + 1),
                new_level,
                edges,
                plans,
                commit_order,
            },
        )
}

/// Converts any setup or production error into a proptest failure.
fn fail(error: impl Display) -> TestCaseError {
    TestCaseError::fail(error.to_string())
}

impl StagingCase {
    /// Identifiers of the nodes present before the insertion.
    fn existing_ids(&self) -> impl Iterator<Item = usize> {
        let new_node = self.new_node;
        (0..=self.existing).filter(move |&id| id != new_node)
    }

    /// Highest level that the planner would search for neighbours.
    fn planned_top(&self) -> usize {
        self.new_level.min(ENTRY_LEVEL)
    }

    /// Whether an existing node reaches `level`.
    fn reaches(&self, id: usize, level: usize) -> bool {
        self.existing_ids().any(|existing| existing == id)
            && (level == 0
                || self.existing_ids().next() == Some(id)
                || self.levels.get(id).is_some_and(|&top| level <= top))
    }

    /// Builds the reciprocal, degree-bounded graph.
    fn graph(&self, params: &HnswParams) -> Result<Graph, HnswError> {
        let mut graph = Graph::with_capacity(params.clone(), self.existing + 1);
        for (index, node) in self.existing_ids().enumerate() {
            let sequence = node as u64;
            if index == 0 {
                graph.insert_first(NodeContext {
                    node,
                    level: ENTRY_LEVEL,
                    sequence,
                })?;
            } else {
                let level = usize::from(self.reaches(node, ENTRY_LEVEL));
                attach_test_node(&mut graph, node, level, sequence)?;
            }
        }
        for &(left, right, level) in &self.edges {
            let limit = compute_connection_limit(level, self.max_connections);
            let has_room = |id| {
                graph
                    .node(id)
                    .filter(|_| self.reaches(id, level))
                    .is_some_and(|node| node.neighbours(level).len() < limit)
            };
            if left != right && [left, right].into_iter().all(has_room) {
                add_edge_if_missing(&mut graph, left, right, level);
                add_edge_if_missing(&mut graph, right, left, level);
            }
        }
        Ok(graph)
    }

    /// Planned neighbours of one level, before staging applies its limit.
    fn planned(&self, level: usize) -> Vec<usize> {
        let Some((order, count)) = self.plans.get(level) else {
            return Vec::new();
        };
        order
            .iter()
            .copied()
            .filter(|&id| self.reaches(id, level))
            .take(*count)
            .collect()
    }

    /// Builds the one-plan-per-level insertion plan.
    fn plan(&self) -> InsertionPlan {
        let layers = (0..=self.planned_top())
            .map(|level| LayerPlan {
                level,
                neighbours: self
                    .planned(level)
                    .into_iter()
                    .map(|id| Neighbour { id, distance: 0.0 })
                    .collect(),
            })
            .collect();
        InsertionPlan { layers }
    }
}

/// Checks ownership, candidate capacity and candidate order after staging.
fn check_staged(
    case: &StagingCase,
    prepared: &PreparedInsertion,
    jobs: &[TrimJob],
) -> Result<(), TestCaseError> {
    let keys = prepared
        .updates
        .iter()
        .map(|update| (update.node, update.ctx.level))
        .collect::<HashSet<_>>();
    prop_assert_eq!(keys.len(), prepared.updates.len(), "duplicate owner");
    prop_assert_eq!(prepared.new_node_neighbours.len(), case.new_level + 1);
    for (level, staged) in prepared.new_node_neighbours.iter().enumerate() {
        let limit = compute_connection_limit(level, case.max_connections);
        let taken = case.planned(level).into_iter().take(limit);
        let expected = taken.collect::<Vec<_>>();
        prop_assert_eq!(staged, &expected);
        let owners = keys
            .iter()
            .filter_map(|&(node, at)| (at == level).then_some(node))
            .collect::<HashSet<_>>();
        prop_assert_eq!(owners, expected.into_iter().collect::<HashSet<_>>());
    }
    for update in &prepared.updates {
        let limit = compute_connection_limit(update.ctx.level, case.max_connections);
        let distinct = update.candidates.iter().collect::<HashSet<_>>();
        prop_assert_eq!(distinct.len(), update.candidates.len());
        prop_assert_eq!(update.candidates.first(), Some(&case.new_node));
        prop_assert!(update.candidates.len() <= limit + 1);
        let found = jobs
            .iter()
            .find(|trim| (trim.node, trim.ctx.level) == (update.node, update.ctx.level));
        prop_assert_eq!(found.is_some(), update.candidates.len() > limit);
        if let Some(job) = found {
            prop_assert_eq!(&job.candidates, &update.candidates);
        }
    }
    Ok(())
}

/// Checks the final lists handed to commit, and returns how many levels needed
/// the workspace fallback.
fn check_finalized(
    case: &StagingCase,
    prepared: PreparedInsertion,
    trims: Vec<TrimResult>,
) -> Result<usize, TestCaseError> {
    let original = prepared.new_node_neighbours;
    let mut updates = InsertionExecutor::prepare_final_updates(prepared.updates, trims);
    let holders = |finalized: &[types::FinalizedUpdate], level| {
        finalized
            .iter()
            .filter(|update| {
                update.ctx.level == level && update.neighbours.contains(&case.new_node)
            })
            .count()
    };
    let needs_fallback = original
        .iter()
        .enumerate()
        .filter(|&(level, planned)| !planned.is_empty() && holders(&updates, level) == 0)
        .map(|(level, _)| level)
        .collect::<Vec<_>>();
    ReciprocityWorkspace {
        filtered: &mut original.clone(),
        original: &original,
        final_updates: &mut updates,
        new_node: case.new_node,
        max_connections: case.max_connections,
    }
    .apply();
    for update in &updates {
        let list = &update.neighbours;
        let limit = compute_connection_limit(update.ctx.level, case.max_connections);
        prop_assert!(list.len() <= limit, "owner {} over capacity", update.node);
    }
    for &level in &needs_fallback {
        prop_assert_eq!(holders(&updates, level), 1);
        let is_at_tail = updates.iter().any(|update| {
            update.ctx.level == level && update.neighbours.last() == Some(&case.new_node)
        });
        prop_assert!(is_at_tail, "fallback at level {} is not at the tail", level);
    }
    Ok(needs_fallback.len())
}

/// One staged insertion with its graph and trim results.
struct StagedCase {
    graph: Graph,
    prepared: PreparedInsertion,
    trims: Vec<TrimResult>,
}

/// Stages and trims one case through production code.
fn stage(case: &StagingCase) -> Result<StagedCase, TestCaseError> {
    let params = HnswParams::new(case.max_connections, 4).map_err(fail)?;
    let mut graph = case.graph(&params).map_err(fail)?;
    let index = CpuHnsw::with_capacity(params.clone(), case.existing + 1).map_err(fail)?;
    let source = NumericTestSource::with_len("staging", case.existing + 1);
    let node = NodeContext {
        node: case.new_node,
        level: case.new_level,
        sequence: MAX_EXISTING as u64 + 1,
    };
    let (prepared, jobs) = InsertionExecutor::new(&mut graph)
        .apply(
            node,
            ApplyContext {
                params: &params,
                plan: case.plan(),
            },
        )
        .map_err(fail)?;
    check_staged(case, &prepared, &jobs)?;
    let trims = index.score_trim_jobs(jobs, &source).map_err(fail)?;
    Ok(StagedCase {
        graph,
        prepared,
        trims,
    })
}

/// Stages, trims and finalizes one case through production code.
fn check_staging(case: &StagingCase) -> Result<usize, TestCaseError> {
    let staged = stage(case)?;
    check_finalized(case, staged.prepared, staged.trims)
}

/// Requires the new node to link to exactly the nodes that link to it, with at
/// least one at each planned level and none above, where it is the only node.
///
/// A link that only an existing node holds would mean that cutting the new
/// node's list to its limit had dropped a node that still links to it.
fn check_new_node_links(
    case: &StagingCase,
    graph: &Graph,
    level: usize,
) -> Result<(), TestCaseError> {
    let added = graph
        .node(case.new_node)
        .ok_or_else(|| fail("the new node is missing"))?;
    prop_assert_eq!(added.level_count(), case.new_level + 1);
    let links = added.neighbours(level);
    let is_planned = level <= case.planned_top();
    prop_assert_eq!(!links.is_empty(), is_planned, "links at level {}", level);
    prop_assert!(links.len() <= compute_connection_limit(level, case.max_connections));
    let mut listed = links.to_vec();
    listed.sort_unstable();
    let mut linking: Vec<usize> = graph
        .nodes_iter()
        .filter(|(_, node)| {
            level < node.level_count() && node.neighbours(level).contains(&case.new_node)
        })
        .map(|(id, _)| id)
        .collect();
    linking.sort_unstable();
    prop_assert_eq!(listed, linking, "links differ at level {}", level);
    Ok(())
}

/// Commits one case and checks its slots and the new node's links.
///
/// Returns how many existing nodes lost every earlier level-0 link and ended
/// linked to the entry node instead, which only healing or repair can do.
fn check_commit(case: &StagingCase) -> Result<usize, TestCaseError> {
    let StagedCase {
        mut graph,
        mut prepared,
        trims,
    } = stage(case)?;
    let entry = graph.entry().map(|point| point.node);
    let before = graph.clone();
    prepared.updates.sort_by_key(|update| {
        let position = case.commit_order.iter().position(|&id| id == update.node);
        (update.ctx.level, position)
    });
    InsertionExecutor::new(&mut graph)
        .commit(prepared, trims)
        .map_err(fail)?;

    prop_assert_eq!(graph.nodes_iter().count(), before.nodes_iter().count() + 1);
    let mut relinked = 0;
    for (id, old) in before.nodes_iter() {
        let node = graph.node(id).ok_or_else(|| fail("an old node vanished"))?;
        prop_assert_eq!(node.level_count(), old.level_count());
        let links = node.neighbours(0);
        let lost_all = !old.neighbours(0).is_empty()
            && old.neighbours(0).iter().all(|link| !links.contains(link));
        relinked += usize::from(lost_all && entry.is_some_and(|point| links.contains(&point)));
    }
    for level in 0..=case.new_level {
        check_new_node_links(case, &graph, level)?;
    }
    let is_promoted = graph.entry().map(|point| point.node) == Some(case.new_node);
    prop_assert_eq!(is_promoted, case.new_level > ENTRY_LEVEL);
    Ok(relinked)
}

proptest! {
    #[test]
    fn staging_establishes_fallback_retention_preconditions(case in staging_case()) {
        check_staging(&case)?;
    }

    #[test]
    fn generated_commits_keep_every_slot_and_link_the_new_node(case in staging_case()) {
        check_commit(&case)?;
    }
}

/// Guards against vacuous properties: some generated cases must need the
/// workspace fallback, and some commits must relink an isolated node.
#[rstest]
#[case::workspace_fallback(check_staging)]
#[case::relinked_node(check_commit)]
fn strategy_reaches(#[case] check: fn(&StagingCase) -> Result<usize, TestCaseError>) {
    let mut runner = TestRunner::deterministic();
    let strategy = staging_case();
    let reached = (0..256)
        .map(|_| {
            let tree = strategy
                .new_tree(&mut runner)
                .expect("the strategy has no rejection filters");
            check(&tree.current()).expect("the property holds")
        })
        .sum::<usize>();
    assert!(reached > 0, "no generated case reached this path");
}
