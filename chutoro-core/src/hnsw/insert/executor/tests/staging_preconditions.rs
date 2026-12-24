//! Property evidence that production staging establishes the preconditions of
//! the fallback-retention lemma in `verus/insertion_commit.rs`.
//!
//! The generator supplies one layer plan per level, as the planner does, over a
//! reciprocal graph within its degree bounds. Staging does not fix the order of
//! the updates (it drains a `HashMap`), so no order is asserted.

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

/// One generated graph and insertion plan.
#[derive(Clone, Debug)]
struct StagingCase {
    max_connections: usize,
    /// Number of nodes already in the graph, all reaching level 1.
    existing: usize,
    /// Slot taken by the new node, which moves it through the sorted order.
    new_node: usize,
    new_level: usize,
    /// Reciprocal edges to attempt, as `(left, right, level)`.
    edges: Vec<(usize, usize, usize)>,
    /// Planned neighbour order and count for levels 0 and 1.
    plans: [(Vec<usize>, usize); 2],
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
        (1_usize..=2, 1..=MAX_EXISTING, 0_usize..=1),
        any::<prop::sample::Index>(),
        prop::collection::vec((slot.clone(), slot, 0_usize..=1), 0..64),
        [plan_order(), plan_order()],
    )
        .prop_map(
            |((max_connections, existing, new_level), new_node, edges, plans)| StagingCase {
                max_connections,
                existing,
                new_node: new_node.index(existing + 1),
                new_level,
                edges,
                plans,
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

    /// Builds the reciprocal, degree-bounded graph.
    fn graph(&self, params: &HnswParams) -> Result<Graph, HnswError> {
        let mut graph = Graph::with_capacity(params.clone(), self.existing + 1);
        for (index, node) in self.existing_ids().enumerate() {
            let sequence = node as u64;
            if index == 0 {
                graph.insert_first(NodeContext {
                    node,
                    level: 1,
                    sequence,
                })?;
            } else {
                attach_test_node(&mut graph, node, 1, sequence)?;
            }
        }
        for &(left, right, level) in &self.edges {
            let limit = compute_connection_limit(level, self.max_connections);
            let has_room = |id| {
                graph
                    .node(id)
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
            .filter(|&id| id <= self.existing && id != self.new_node)
            .take(*count)
            .collect()
    }

    /// Builds the one-plan-per-level insertion plan.
    fn plan(&self) -> InsertionPlan {
        let layers = (0..=self.new_level)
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
            .filter(|(update, list)| update.ctx.level == level && list.contains(&case.new_node))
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
    for (update, list) in &updates {
        let limit = compute_connection_limit(update.ctx.level, case.max_connections);
        prop_assert!(list.len() <= limit, "owner {} over capacity", update.node);
    }
    for &level in &needs_fallback {
        prop_assert_eq!(holders(&updates, level), 1);
        let is_at_tail = updates
            .iter()
            .any(|(update, list)| update.ctx.level == level && list.last() == Some(&case.new_node));
        prop_assert!(is_at_tail, "fallback at level {} is not at the tail", level);
    }
    Ok(needs_fallback.len())
}

/// Stages, trims and finalizes one case through production code.
fn check_staging(case: &StagingCase) -> Result<usize, TestCaseError> {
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
    check_finalized(case, prepared, trims)
}

proptest! {
    #[test]
    fn staging_establishes_fallback_retention_preconditions(case in staging_case()) {
        check_staging(&case)?;
    }
}

/// Guards against a vacuous tail assertion: some generated cases must need the
/// workspace fallback.
#[test]
fn staging_strategy_reaches_the_workspace_fallback() {
    let mut runner = TestRunner::deterministic();
    let strategy = staging_case();
    let fallback_levels = (0..256)
        .map(|_| {
            let tree = strategy
                .new_tree(&mut runner)
                .expect("the strategy has no rejection filters");
            check_staging(&tree.current()).expect("preconditions hold")
        })
        .sum::<usize>();
    assert!(fallback_levels > 0, "no generated case needed a fallback");
}
