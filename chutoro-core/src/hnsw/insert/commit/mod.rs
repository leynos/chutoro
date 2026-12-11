//! Applies staged neighbour updates to the graph during insertion commit.
//!
//! This module is responsible for writing trimmed neighbour lists back to the
//! graph, both for the newly inserted node and for existing nodes touched by
//! the insertion. Reconciliation of forward and reverse edges is delegated to
//! [`EdgeReconciler`] to keep responsibilities focused.

use crate::hnsw::{error::HnswError, graph::Graph};

use super::{
    base_connectivity::BaseLayerRemovals,
    reconciliation::EdgeReconciler,
    types::{FinalizedUpdate, NewNodeContext, UpdateContext},
};

/// Final new-node neighbours, touched lists, and removed level-0 edges.
pub(super) type ApplyUpdatesOutcome = (Vec<Vec<usize>>, Vec<(usize, usize)>, BaseLayerRemovals);

/// Applies finalized insertion updates to a mutable graph.
#[derive(Debug)]
pub(super) struct CommitApplicator<'graph> {
    /// Graph that receives the committed adjacency-list changes.
    pub(super) graph: &'graph mut Graph,
}

impl<'graph> CommitApplicator<'graph> {
    /// Bind a commit applicator to the graph receiving insertion updates.
    pub(super) const fn new(graph: &'graph mut Graph) -> Self {
        Self { graph }
    }

    /// Writes the neighbour lists to the newly attached node.
    ///
    /// The new node's neighbours should reflect exactly the set of existing
    /// nodes that have a reciprocal edge to it. This is computed by checking
    /// which existing nodes currently have the new node in their neighbour
    /// lists.
    pub(super) fn apply_new_node_neighbours(
        &mut self,
        node_id: usize,
        node_level: usize,
        existing_nodes_with_new_node: Vec<Vec<usize>>,
    ) -> Result<(), HnswError> {
        let Some(node_ref) = self.graph.node_mut(node_id) else {
            return Err(HnswError::GraphInvariantViolation {
                message: format!("node {node_id} missing after attach during commit"),
            });
        };
        for (level, neighbours) in existing_nodes_with_new_node
            .into_iter()
            .enumerate()
            .take(node_level + 1)
        {
            let list = node_ref.neighbours_mut(level).ok_or_else(|| {
                HnswError::GraphInvariantViolation {
                    message: format!(
                        "node {node_id} lacks level {level} after attach during commit"
                    ),
                }
            })?;
            list.clear();
            list.extend(neighbours);
        }
        Ok(())
    }

    /// Applies the neighbour updates gathered during staging to the existing
    /// nodes now that their adjacency lists have been trimmed.
    pub(super) fn apply_neighbour_updates(
        &mut self,
        final_updates: Vec<FinalizedUpdate>,
        max_connections: usize,
        new_node: NewNodeContext,
    ) -> Result<ApplyUpdatesOutcome, HnswError> {
        let mut touched: Vec<(usize, usize)> = Vec::with_capacity(final_updates.len());
        let mut reconciler = EdgeReconciler::new(self.graph);

        for (update, neighbours) in final_updates {
            let level = update.ctx.level;
            let previous = reconciler
                .graph()
                .node(update.node)
                .map(|node| node.neighbours(level).to_vec())
                .ok_or_else(|| HnswError::GraphInvariantViolation {
                    message: format!("node {} missing during insertion commit", update.node),
                })?;

            let mut next = neighbours;
            let ctx = UpdateContext {
                origin: update.node,
                level,
                max_connections,
            };

            reconciler.reconcile_added_edges(&ctx, &mut next);

            let node_ref = reconciler
                .graph_mut()
                .node_mut(update.node)
                .ok_or_else(|| HnswError::GraphInvariantViolation {
                    message: format!("node {} missing during insertion commit", update.node),
                })?;
            let list = node_ref.neighbours_mut(level).ok_or_else(|| {
                HnswError::GraphInvariantViolation {
                    message: format!(
                        "node {} lacks level {level} during insertion commit",
                        update.node
                    ),
                }
            })?;
            list.clear();
            list.extend(next.iter().copied());

            // Removed-edge reconciliation must run after the origin's list is
            // written back. Removing a neighbour's only base-layer edge makes
            // the connectivity healer link it to the entry node; when the
            // entry is the origin, healing against the stale pre-write-back
            // list is clobbered by the write-back, leaving a dangling reverse
            // edge.
            reconciler.reconcile_removed_edges(&ctx, &previous, &next);

            touched.push((update.node, level));
        }

        // Apply deferred scrubs now that all updates have written their edges.
        // This filters out scrubs that would remove edges just added by other
        // updates in the same batch.
        reconciler.apply_deferred_scrubs(max_connections);

        let base_removals = reconciler.take_base_removals();
        drop(reconciler);

        // Compute which existing nodes have the new node in their final
        // neighbour lists. This is done AFTER scrubs are applied to ensure
        // we capture the accurate final state.
        let reciprocated = self.compute_reciprocated_edges(new_node);

        Ok((reciprocated, touched, base_removals))
    }

    /// Scans all populated nodes to find which ones have the new node in their
    /// neighbour lists.
    ///
    /// Uses the graph's node iterator to avoid scanning empty capacity slots,
    /// making this `O(populated_nodes)` × levels rather than O(capacity × levels).
    fn compute_reciprocated_edges(&self, new_node: NewNodeContext) -> Vec<Vec<usize>> {
        let mut reciprocated: Vec<Vec<usize>> = vec![Vec::new(); new_node.level + 1];
        for (node_id, node) in self.graph.nodes_iter() {
            if node_id == new_node.id {
                continue;
            }
            Self::collect_edges_to_new_node(node_id, node, &new_node, &mut reciprocated);
        }
        reciprocated
    }

    /// Collects edges from a single existing node that point to the new node.
    fn collect_edges_to_new_node(
        node_id: usize,
        node: &crate::hnsw::node::Node,
        new_node: &NewNodeContext,
        reciprocated: &mut [Vec<usize>],
    ) {
        for (level, reciprocated_nodes) in reciprocated.iter_mut().enumerate() {
            let has_edge =
                level < node.level_count() && node.neighbours(level).contains(&new_node.id);
            if has_edge {
                reciprocated_nodes.push(node_id);
            }
        }
    }
}

#[cfg(test)]
mod tests;
