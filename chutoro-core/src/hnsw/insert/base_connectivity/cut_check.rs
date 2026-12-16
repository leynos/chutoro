//! Bounded cut check for level-0 edges removed by one insertion.
//!
//! Removing a non-cut edge cannot disconnect a connected graph. The commit
//! records the level-0 edges it removed; this module checks whether each pair's
//! endpoints still have an alternate path. The search is bounded so ordinary
//! insertions stay local. A path longer than the budget is treated as
//! suspicious, not absent: the caller then runs the full reachability pass.

use std::collections::VecDeque;

use crate::hnsw::{error::HnswError, graph::Graph};

use super::{BaseLayerRemovals, support::invariant};

/// Nodes visited by one bounded cut check before it defers to a full scan.
///
/// Most removed edges have a short alternate path. A path longer than this
/// budget costs one full reachability pass, which either confirms the graph is
/// connected and changes nothing or finds the split and repairs it.
pub(super) const CUT_CHECK_NODE_BUDGET: usize = 256;

/// Checks whether any removed edge may have lost its alternate path.
///
/// Returns `false` when every recorded edge's endpoints are still connected in
/// the final graph. In that case no removal was a cut, so a connected graph
/// stayed connected.
///
/// # Errors
///
/// Returns [`HnswError::GraphInvariantViolation`] when a followed level-0 edge
/// names an unpopulated slot.
pub(super) fn removals_are_suspicious(
    graph: &Graph,
    removals: &BaseLayerRemovals,
) -> Result<bool, HnswError> {
    for (left, right) in removals.iter() {
        if graph.node(left).is_none() || graph.node(right).is_none() {
            continue;
        }
        if !connected_within_budget(graph, left, right)?
            && !connected_within_budget(graph, right, left)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Reports whether `goal` is reachable from `start` within the cut budget.
fn connected_within_budget(graph: &Graph, start: usize, goal: usize) -> Result<bool, HnswError> {
    if start == goal {
        return Ok(true);
    }
    CutSearch::new(graph, start, goal).run()
}

/// Bounded breadth-first state for one endpoint pair.
struct CutSearch<'graph> {
    /// Graph whose level-0 edges are followed.
    graph: &'graph Graph,
    /// Node the search is trying to reach.
    goal: usize,
    /// Nodes already queued.
    visited: Vec<usize>,
    /// Nodes awaiting expansion.
    queue: VecDeque<usize>,
}

impl<'graph> CutSearch<'graph> {
    /// Seeds the search at `start`.
    fn new(graph: &'graph Graph, start: usize, goal: usize) -> Self {
        Self {
            graph,
            goal,
            visited: vec![start],
            queue: VecDeque::from([start]),
        }
    }

    /// Drains the queue, returning whether the goal was reached.
    fn run(&mut self) -> Result<bool, HnswError> {
        while let Some(current) = self.queue.pop_front() {
            if let Some(reached) = self.expand(current)? {
                return Ok(reached);
            }
        }
        Ok(false)
    }

    /// Expands one node's level-0 neighbours.
    ///
    /// Returns `Some(true)` on reaching the goal, `Some(false)` when the
    /// budget is exhausted, and `None` when the search must continue.
    fn expand(&mut self, current: usize) -> Result<Option<bool>, HnswError> {
        let node = node_or_error(self.graph, current)?;
        for &target in node.neighbours(0) {
            if let Some(outcome) = self.visit(current, target)? {
                return Ok(Some(outcome));
            }
        }
        Ok(None)
    }

    /// Visits one neighbour and classifies the search outcome.
    fn visit(&mut self, current: usize, target: usize) -> Result<Option<bool>, HnswError> {
        if target == self.goal {
            return Ok(Some(true));
        }
        if target >= self.graph.capacity() || self.graph.node(target).is_none() {
            return Err(invariant(format!(
                "level-0 edge {current}->{target} names an unpopulated slot"
            )));
        }
        if self.visited.contains(&target) {
            return Ok(None);
        }
        if self.visited.len() >= CUT_CHECK_NODE_BUDGET {
            return Ok(Some(false));
        }
        self.visited.push(target);
        self.queue.push_back(target);
        Ok(None)
    }
}

/// Returns one populated node or an invariant violation.
fn node_or_error(graph: &Graph, node: usize) -> Result<&crate::hnsw::node::Node, HnswError> {
    graph.node(node).ok_or_else(|| {
        invariant(format!(
            "node {node} is not populated during the level-0 cut check"
        ))
    })
}
