//! Reachability invariant enforcement for the CPU HNSW graph.
//!
//! Validates that every node remains reachable from the entry point across all
//! layers, reusing the shared `EvaluationMode` to either fail fast or collect
//! every missing edge and unreachable vertex.
//!
//! This is a cross-layer check, not the normative base-layer requirement: an
//! upper-layer edge can bridge two separate level-0 components and still pass.
//! The normative requirement and its known gap are recorded in
//! `docs/chutoro-design.md` §6.5.1 and ADR 0012; tests that need the stronger
//! check use the test-only base-layer oracle.
use std::collections::VecDeque;

use super::{EvaluationMode, GraphContext, HnswInvariantViolation, helpers::LayerValidator};

/// Verifies that every node in the graph remains reachable from the declared
/// entry point by validating each layer and traversing the structure via BFS.
///
/// Neighbours at every layer are followed, so a base-layer split bridged by an
/// upper-layer edge is accepted. That divergence from the normative base-layer
/// requirement is deliberate and documented in `docs/chutoro-design.md` §6.5.1.
///
/// Records violations through `mode` so callers that aggregate failures can
/// continue collecting issues even when the function returns `Ok(())`.
///
/// # Parameters
/// - `ctx`: [`GraphContext`] supplying the HNSW graph and associated metadata
///   used by the layer validator and traversal logic.
/// - `mode`: [`EvaluationMode`] used to record or surface violations detected
///   during validation and traversal.
///
/// # Returns
/// [`Result::Ok`] when all nodes are reachable; otherwise returns
/// [`HnswInvariantViolation`] immediately if `mode` is fail-fast or after it
/// records the violation when `mode` is collecting.
///
/// # Errors
/// - Returns early with `Ok(())` when the graph is empty.
/// - Records `MissingEntryPoint` when the graph lacks an entry node.
/// - Propagates `LayerValidator::ensure` failures (e.g., broken layering) via
///   `mode` before returning.
/// - Surfaces violations encountered during `bfs_traverse`, such as invalid
///   neighbours discovered through `process_neighbour`.
/// - Emits unreachable-node violations from `check_all_nodes_visited` when BFS
///   fails to visit every node.
pub(super) fn check_reachability(
    ctx: GraphContext<'_>,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    check_paths(ctx, mode, false)
}

/// Use the same validated traversal for the two reachability contracts.
pub(super) fn check_paths(
    ctx: GraphContext<'_>,
    mode: &mut EvaluationMode<'_>,
    base_only: bool,
) -> Result<(), HnswInvariantViolation> {
    if ctx.graph.nodes_iter().next().is_none() {
        return Ok(());
    }

    let Some(entry) = ctx.graph.entry() else {
        return mode.record(HnswInvariantViolation::MissingEntryPoint);
    };

    let validator = LayerValidator::new(ctx.graph);
    if let Err(err) = validator.ensure(entry.node, entry.node, entry.level) {
        return mode.record(err);
    }

    let mut context = BfsContext::new(validator.capacity());
    context.base_only = base_only;
    context.visit(entry.node);

    bfs_traverse(ctx.graph, &validator, &mut context, mode)?;
    check_all_nodes_visited(ctx.graph, &context, mode)
}

/// Performs the breadth-first traversal by draining `context.queue`, invoking
/// `process_single_node` for each dequeued vertex, and letting `mode` decide
/// whether violations should stop the walk. Accepts the HNSW `graph`, the
/// layer `validator`, the mutable BFS `context`, and the `mode` governing
/// violation handling, returning `Ok(())` when traversal finishes or
/// propagating any `Err(HnswInvariantViolation)` emitted by
/// `process_single_node`.
fn bfs_traverse(
    graph: &crate::hnsw::graph::Graph,
    validator: &LayerValidator<'_>,
    context: &mut BfsContext,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    let traversal = TraversalContext { graph, validator };
    while let Some(node_id) = context.queue.pop_front() {
        process_single_node(&traversal, node_id, context, mode)?;
    }
    Ok(())
}

/// Processes a dequeued node by loading it from the graph, recording a
/// `LayerConsistency::MissingNode` violation (via `mode`) and returning
/// `Ok(())` when the node no longer exists. Accepts the traversal context,
/// the `node_id`, the mutable BFS context, and the current evaluation mode,
/// and iterates the node's neighbours, delegating each to `process_neighbour`.
fn process_single_node(
    traversal: &TraversalContext<'_>,
    node_id: usize,
    context: &mut BfsContext,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    let Some(node) = traversal.graph.node(node_id) else {
        mode.record(HnswInvariantViolation::LayerConsistency {
            origin: node_id,
            target: node_id,
            layer: 0,
            detail: super::LayerConsistencyDetail::MissingNode,
        })?;
        return Ok(());
    };

    for (level, target) in node.iter_neighbours() {
        if context.base_only && level != 0 {
            continue;
        }
        let task = NeighbourTask {
            origin: node_id,
            level,
            target,
        };
        process_neighbour(traversal, &task, context, mode)?;
    }
    Ok(())
}

/// Validate one neighbour edge and enqueue a newly reachable target.
fn process_neighbour(
    traversal: &TraversalContext<'_>,
    task: &NeighbourTask,
    context: &mut BfsContext,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    match traversal
        .validator
        .ensure(task.origin, task.target, task.level)
    {
        Ok(_) if context.is_visited(task.target) => {}
        Ok(_) => context.visit(task.target),
        Err(err) => mode.record(err)?,
    }
    Ok(())
}

/// One directed edge awaiting reachability validation.
struct NeighbourTask {
    /// Node exposing the neighbour reference.
    origin: usize,
    /// Layer containing the neighbour reference.
    level: usize,
    /// Referenced neighbour node.
    target: usize,
}

/// Immutable dependencies shared while traversing reachable nodes.
struct TraversalContext<'a> {
    /// Graph whose nodes are traversed.
    graph: &'a crate::hnsw::graph::Graph,
    /// Layer validator used for every discovered edge.
    validator: &'a LayerValidator<'a>,
}

/// Walks every node in the graph, using the BFS `context` to detect vertices
/// that were never visited, and records `UnreachableNode` violations via
/// `mode`. Returns `Ok(())` when all nodes were reachable, or propagates any
/// `Err(HnswInvariantViolation)` surfaced by the evaluation mode.
fn check_all_nodes_visited(
    graph: &crate::hnsw::graph::Graph,
    context: &BfsContext,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    for (node_id, _) in graph.nodes_iter() {
        if !context.is_visited(node_id) {
            mode.record(if context.base_only {
                HnswInvariantViolation::BaseUnreachable { node: node_id }
            } else {
                HnswInvariantViolation::UnreachableNode { node: node_id }
            })?;
        }
    }
    Ok(())
}

/// Mutable breadth-first traversal state.
struct BfsContext {
    /// Restrict expansion to the layer used for final search.
    base_only: bool,
    /// Per-node reachability flags.
    visited: Vec<bool>,
    /// Nodes awaiting expansion.
    queue: VecDeque<usize>,
}

impl BfsContext {
    /// Allocate traversal state sized for the graph node capacity.
    fn new(capacity: usize) -> Self {
        Self {
            base_only: false,
            visited: vec![false; capacity],
            queue: VecDeque::new(),
        }
    }

    /// Mark a node reached and enqueue it for expansion.
    fn visit(&mut self, node: usize) {
        if let Some(is_visited) = self.visited.get_mut(node) {
            *is_visited = true;
            self.queue.push_back(node);
        }
    }

    /// Report whether breadth-first traversal has reached a node.
    fn is_visited(&self, node: usize) -> bool {
        self.visited.get(node).is_some_and(|is_visited| *is_visited)
    }
}

#[cfg(test)]
mod tests {
    //! Tests for the reachability helper functions and BFS context wiring.

    use super::*;
    use crate::hnsw::{
        error::HnswError,
        graph::{Graph, NodeContext},
        params::HnswParams,
    };
    use rstest::*;

    #[fixture]
    fn demo_graph() -> Result<Graph, HnswError> {
        let params = HnswParams::new(1, 4)?;
        let mut graph = Graph::with_capacity(params, 4);
        graph.insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })?;
        graph.attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })?;
        let node_zero = graph
            .node_mut(0)
            .ok_or_else(|| HnswError::GraphInvariantViolation {
                message: "node 0 should exist".to_owned(),
            })?;
        node_zero
            .neighbours_mut(0)
            .ok_or_else(|| HnswError::GraphInvariantViolation {
                message: "node 0 should expose level 0".to_owned(),
            })?
            .push(1);
        let node_one = graph
            .node_mut(1)
            .ok_or_else(|| HnswError::GraphInvariantViolation {
                message: "node 1 should exist".to_owned(),
            })?;
        node_one
            .neighbours_mut(0)
            .ok_or_else(|| HnswError::GraphInvariantViolation {
                message: "node 1 should expose level 0".to_owned(),
            })?
            .push(0);
        Ok(graph)
    }

    #[rstest]
    fn process_neighbour_visits_unseen_targets(
        demo_graph: Result<Graph, HnswError>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let graph = demo_graph?;
        let validator = LayerValidator::new(&graph);
        let traversal = TraversalContext {
            graph: &graph,
            validator: &validator,
        };
        let mut context = BfsContext::new(validator.capacity());
        let mut mode = EvaluationMode::FailFast;
        let task = NeighbourTask {
            origin: 0,
            level: 0,
            target: 1,
        };

        process_neighbour(&traversal, &task, &mut context, &mut mode)?;

        if !context.is_visited(1) {
            return Err(HnswError::GraphInvariantViolation {
                message: "expected node 1 to be marked visited".to_owned(),
            }
            .into());
        }
        if context.queue.pop_front() != Some(1) {
            return Err(HnswError::GraphInvariantViolation {
                message: "expected node 1 to be queued".to_owned(),
            }
            .into());
        }
        Ok(())
    }

    #[rstest]
    fn process_neighbour_skips_already_visited_targets(
        demo_graph: Result<Graph, HnswError>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let graph = demo_graph?;
        let validator = LayerValidator::new(&graph);
        let traversal = TraversalContext {
            graph: &graph,
            validator: &validator,
        };
        let mut context = BfsContext::new(validator.capacity());
        context.visit(1);
        context.queue.clear();
        let mut mode = EvaluationMode::FailFast;

        process_neighbour(
            &traversal,
            &NeighbourTask {
                origin: 0,
                level: 0,
                target: 1,
            },
            &mut context,
            &mut mode,
        )?;

        if !context.queue.is_empty() {
            return Err(HnswError::GraphInvariantViolation {
                message: "no duplicate visits should be queued".to_owned(),
            }
            .into());
        }
        Ok(())
    }

    #[rstest]
    fn process_neighbour_records_layer_consistency_violations(
        demo_graph: Result<Graph, HnswError>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let graph = demo_graph?;
        let validator = LayerValidator::new(&graph);
        let traversal = TraversalContext {
            graph: &graph,
            validator: &validator,
        };
        let mut context = BfsContext::new(validator.capacity());
        let mut violations = Vec::new();
        let mut mode = EvaluationMode::Collect {
            sink: &mut violations,
            log: false,
        };

        process_neighbour(
            &traversal,
            &NeighbourTask {
                origin: 0,
                level: 0,
                target: 3,
            },
            &mut context,
            &mut mode,
        )?;

        if !matches!(
            violations.as_slice(),
            [HnswInvariantViolation::LayerConsistency { target: 3, .. }]
        ) {
            return Err(HnswError::GraphInvariantViolation {
                message: "expected layer-consistency violation for node 3".to_owned(),
            }
            .into());
        }
        Ok(())
    }
}
