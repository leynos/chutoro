//! Helper predicates for HNSW graph invariant checking.
//!
//! This module provides utility functions for validating structural invariants
//! of HNSW graphs, including edge traversal helpers and layer validation. Under
//! the `kani` configuration, additional predicates are exposed for use in
//! formal verification harnesses.

use crate::hnsw::{graph::Graph, node::Node};

use super::{HnswInvariantViolation, LayerConsistencyDetail};

/// Visit every directed edge and propagate the first visitor violation.
pub(super) fn for_each_edge(
    graph: &Graph,
    mut visitor: impl FnMut(usize, usize, usize) -> Result<(), HnswInvariantViolation>,
) -> Result<(), HnswInvariantViolation> {
    for (source, node) in graph.nodes_iter() {
        for (level, target) in node.iter_neighbours() {
            visitor(source, target, level)?;
        }
    }
    Ok(())
}

/// Validates that graph nodes exist and expose referenced layers.
#[derive(Clone, Copy, Debug)]
pub(super) struct LayerValidator<'a> {
    /// Graph whose node references are checked.
    graph: &'a Graph,
    /// Maximum valid node identifier plus one.
    capacity: usize,
}

impl<'a> LayerValidator<'a> {
    /// Bind a validator to one graph and cache its node capacity.
    pub(super) const fn new(graph: &'a Graph) -> Self {
        Self {
            graph,
            capacity: graph.capacity(),
        }
    }

    /// Return a referenced node after verifying its identifier and level.
    pub(super) fn ensure(
        &self,
        origin: usize,
        target: usize,
        layer: usize,
    ) -> Result<&'a Node, HnswInvariantViolation> {
        if target >= self.capacity {
            return Err(HnswInvariantViolation::LayerConsistency {
                origin,
                target,
                layer,
                detail: LayerConsistencyDetail::MissingNode,
            });
        }
        let node = self
            .graph
            .node(target)
            .ok_or(HnswInvariantViolation::LayerConsistency {
                origin,
                target,
                layer,
                detail: LayerConsistencyDetail::MissingNode,
            })?;
        if node.level_count() <= layer {
            return Err(HnswInvariantViolation::LayerConsistency {
                origin,
                target,
                layer,
                detail: LayerConsistencyDetail::MissingLayer {
                    available: node.level_count(),
                },
            });
        }
        Ok(node)
    }

    /// Return the graph's node capacity.
    pub(super) const fn capacity(&self) -> usize {
        self.capacity
    }
}

/// Checks if all edges in the graph are bidirectional.
///
/// Returns `true` if the invariant holds (every edge has a reverse edge at
/// the same layer), `false` otherwise. This simplified predicate is suitable
/// for use in Kani harnesses where a boolean result is preferred over
/// detailed violation reporting.
///
/// This function mirrors the logic in [`super::bidirectional::check_bidirectional`]
/// but returns a simple boolean rather than recording violations, ensuring
/// the Kani harness uses the same invariant definition as production code.
#[cfg(kani)]
pub(crate) fn is_bidirectional(graph: &Graph) -> bool {
    for (source, node) in graph.nodes_iter() {
        for (level, target) in node.iter_neighbours() {
            let Some(target_node) = graph.node(target) else {
                return false;
            };
            if target_node.level_count() <= level {
                return false;
            }
            if !target_node.neighbours(level).contains(&source) {
                return false;
            }
        }
    }
    true
}

/// Reports whether an adjacency entry is a self-loop.
///
/// Shared by the runtime checker and the Kani predicates so both apply one
/// definition.
pub(crate) const fn is_self_loop(node: usize, target: usize) -> bool {
    node == target
}

/// Reports whether the entry at `offset` already occurs earlier in its list.
///
/// Comparing only earlier entries flags each extra occurrence exactly once. A
/// linear scan also avoids the symbolic hashing state that is intractable
/// under Kani.
pub(crate) fn repeats_earlier_entry(list: &[usize], offset: usize) -> bool {
    list.get(offset).is_some_and(|target| {
        list.get(..offset)
            .is_some_and(|earlier| earlier.iter().any(|entry| entry == target))
    })
}

/// Reports whether an occupied level is above the entry point's level.
///
/// Shared by the runtime checker and the Kani entry model. It stays separate
/// from `Graph::should_promote_entry`, so the model checks the production
/// promotion rule against the invariant and not against itself.
pub(crate) const fn is_above_entry(entry_level: usize, level: usize) -> bool {
    level > entry_level
}

/// Checks that no node has itself as a neighbour (no self-loops).
///
/// Returns `true` if the invariant holds (no node `u` has `u` in its neighbour
/// list at any layer), `false` otherwise. This simplified predicate is suitable
/// for use in Kani harnesses where a boolean result is preferred over detailed
/// violation reporting.
#[cfg(kani)]
pub(crate) fn has_no_self_loops(graph: &Graph) -> bool {
    for (node_id, node) in graph.nodes_iter() {
        for (_level, neighbour) in node.iter_neighbours() {
            if is_self_loop(node_id, neighbour) {
                return false;
            }
        }
    }
    true
}
