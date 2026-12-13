//! Restores base-layer reachability after insertion reconciliation.
//!
//! Trimming, reverse-edge removal, and eviction scrubs can remove a level-0
//! edge that was the only path between two parts of the graph. The local
//! healer in [`super::connectivity`] reacts only when a neighbour list becomes
//! empty, so it cannot see a split in which every node keeps a neighbour
//! inside its own component. This module records the level-0 edges removed by
//! one insertion, runs a bounded cut check over them, and repairs any split by
//! linking each unreachable level-0 component back to the entry.
//!
//! The repair policy is the normative one recorded in `docs/chutoro-design.md`
//! §6.5.1 and ADR 0012: every populated node must remain reachable from the
//! entry through level-0 edges, while upper-layer isolation stays permitted.
//! Repair never touches an upper layer.

mod bridges;
mod cut_check;
#[cfg(test)]
mod edge_case_tests;
mod link;
#[cfg(all(test, feature = "metrics"))]
mod metrics_tests;
mod removals;
mod support;
#[cfg(test)]
mod tests;

use support::{
    UnreachableScan, invariant, is_reached, mark_reached, record_repair_failure,
    record_repair_link, record_repair_outcome,
};

use std::collections::VecDeque;

use crate::hnsw::{error::HnswError, graph::Graph};

use super::limits::compute_connection_limit;

use link::{RepairConnection, RepairEndpoint, connect, degree};
pub(super) use removals::BaseLayerRemovals;

/// Repairs base-layer reachability for one committed insertion.
#[derive(Debug)]
pub(super) struct BaseConnectivityRepair<'graph> {
    /// Graph whose level-0 adjacency is inspected and repaired.
    graph: &'graph mut Graph,
}

impl<'graph> BaseConnectivityRepair<'graph> {
    /// Binds the repair pass to the graph that received the insertion.
    pub(super) const fn new(graph: &'graph mut Graph) -> Self {
        Self { graph }
    }

    /// Restores level-0 reachability when the commit may have split the graph.
    ///
    /// The caller runs this after the entry-point promotion, because the final
    /// entry decides which component search starts in. Returns the level-0
    /// nodes whose adjacency the repair changed, so debug builds can audit
    /// reciprocity and degree bounds over exactly those lists.
    ///
    /// `force_scan` skips the bounded cut check and runs the full reachability
    /// pass. The caller sets it when the inserted node or the promoted entry
    /// has no level-0 neighbour: that state is a contract violation even if
    /// none of the removed edges alone looks like a cut.
    ///
    /// # Errors
    ///
    /// Returns [`HnswError::GraphInvariantViolation`] when the graph has no
    /// entry point, an edge names an unpopulated slot, or repair fails to
    /// converge within the graph's node capacity.
    pub(super) fn restore(
        &mut self,
        removals: &BaseLayerRemovals,
        max_connections: usize,
        force_scan: bool,
    ) -> Result<Vec<usize>, HnswError> {
        // The capacity is an O(1) upper bound for the repair loop. Counting
        // populated nodes here would walk the whole graph on every insertion
        // that removed an edge, which is exactly the cost this pass avoids.
        let node_bound = self.graph.capacity();
        if self.graph.nodes_iter().take(2).count() <= 1 {
            return Ok(Vec::new());
        }

        let entry = match self.graph.entry() {
            Some(entry) => entry,
            None => {
                // Route the defensive failure through the same recorder as the
                // other repair errors, so a missing entry is observable.
                let err = invariant("populated graph has no entry point");
                record_repair_failure(&err);
                return Err(err);
            }
        };
        let limit = compute_connection_limit(0, max_connections);
        let removed_edges = removals.len();
        let full_scan = match self.needs_full_scan(removals, force_scan) {
            Ok(full_scan) => full_scan,
            Err(err) => {
                record_repair_failure(&err);
                return Err(err);
            }
        };
        tracing::debug!(
            operation = "restore_base_connectivity",
            removed_edges,
            force_scan,
            full_scan,
            "checked base-layer reachability after insertion commit"
        );

        if !full_scan {
            record_repair_outcome("cut_check_clear");
            return Ok(Vec::new());
        }
        match self.repair_components(entry.node, limit, node_bound) {
            Ok(changed) => {
                record_repair_outcome("full_scan");
                Ok(changed)
            }
            Err(err) => {
                record_repair_failure(&err);
                Err(err)
            }
        }
    }

    /// Reports whether the final graph needs the full reachability pass.
    ///
    /// A forced scan covers an isolated new node or entry. Otherwise the
    /// bounded cut check decides: when every removed pair still has an
    /// alternate path, no removal was a cut and the graph stayed connected.
    fn needs_full_scan(
        &self,
        removals: &BaseLayerRemovals,
        force_scan: bool,
    ) -> Result<bool, HnswError> {
        if force_scan {
            return Ok(true);
        }
        if removals.is_empty() {
            return Ok(true);
        }
        cut_check::removals_are_suspicious(self.graph, removals)
    }

    /// Runs bounded reachability repair until every populated node is reached.
    fn repair_components(
        &mut self,
        entry: usize,
        limit: usize,
        node_bound: usize,
    ) -> Result<Vec<usize>, HnswError> {
        let mut changed = Vec::new();
        // Each pass connects at least one previously unreachable component to
        // the entry. Repair removes only non-bridge edges, so no pass can make
        // a reachable node unreachable and the loop is monotone.
        for _ in 0..=node_bound {
            let reachable = self.base_reachable(entry)?;
            let Some(seed) = self.first_unreachable(&reachable) else {
                return Ok(changed);
            };
            let component = self.unreachable_component(seed, &reachable)?;
            let endpoint = self.choose_endpoint(&component, limit)?;
            let target = self.choose_reachable_endpoint(&reachable, entry, limit)?;
            let evicted = endpoint.evicted.iter().count() + target.evicted.iter().count();
            connect(
                self.graph,
                RepairConnection {
                    endpoint,
                    target,
                    limit,
                },
                &mut changed,
            )?;
            tracing::debug!(
                operation = "repair_base_connectivity",
                component_size = component.len(),
                endpoint = endpoint.node,
                target = target.node,
                evicted,
                "linked an unreachable base-layer component to the reachable graph"
            );
            record_repair_link(evicted);
        }
        Err(invariant("base-layer connectivity repair did not converge"))
    }

    /// Returns the first populated but unreachable slot in ascending order.
    fn first_unreachable(&self, reachable: &[bool]) -> Option<usize> {
        self.graph.nodes_iter().find_map(|(node, _)| {
            if is_reached(reachable, node) {
                None
            } else {
                Some(node)
            }
        })
    }

    /// Computes the level-0 reachability set from `entry`.
    fn base_reachable(&self, entry: usize) -> Result<Vec<bool>, HnswError> {
        let capacity = self.graph.capacity();
        let mut reachable = vec![false; capacity];
        if entry >= capacity || self.graph.node(entry).is_none() {
            return Err(invariant(format!(
                "entry node {entry} is not a populated slot"
            )));
        }
        mark_reached(&mut reachable, entry)?;
        let mut queue = VecDeque::from([entry]);
        while let Some(current) = queue.pop_front() {
            self.expand_reachable(current, &mut reachable, &mut queue)?;
        }
        Ok(reachable)
    }

    /// Enqueues unvisited level-0 neighbours of one reachable node.
    fn expand_reachable(
        &self,
        current: usize,
        reachable: &mut [bool],
        queue: &mut VecDeque<usize>,
    ) -> Result<(), HnswError> {
        let node = self.require_node(current)?;
        for &target in node.neighbours(0) {
            self.require_edge_target(current, target)?;
            if mark_reached(reachable, target)? {
                queue.push_back(target);
            }
        }
        Ok(())
    }

    /// Collects one unreachable component in ascending identifier order.
    fn unreachable_component(
        &self,
        seed: usize,
        reachable: &[bool],
    ) -> Result<Vec<usize>, HnswError> {
        let mut component = Vec::new();
        let mut visited = vec![false; self.graph.capacity()];
        let mut scan = UnreachableScan {
            reachable,
            visited: &mut visited,
        };
        let mut queue = VecDeque::from([seed]);
        mark_reached(scan.visited, seed)?;
        while let Some(current) = queue.pop_front() {
            component.push(current);
            self.expand_unreachable(current, &mut scan, &mut queue)?;
        }
        component.sort_unstable();
        Ok(component)
    }

    /// Enqueues unvisited level-0 neighbours that are also unreachable.
    fn expand_unreachable(
        &self,
        current: usize,
        scan: &mut UnreachableScan<'_>,
        queue: &mut VecDeque<usize>,
    ) -> Result<(), HnswError> {
        let node = self.require_node(current)?;
        for &target in node.neighbours(0) {
            self.require_edge_target(current, target)?;
            if is_reached(scan.reachable, target) || is_reached(scan.visited, target) {
                continue;
            }
            if mark_reached(scan.visited, target)? {
                queue.push_back(target);
            }
        }
        Ok(())
    }

    /// Rejects a level-0 edge that names an unpopulated slot.
    fn require_edge_target(&self, origin: usize, target: usize) -> Result<(), HnswError> {
        if target >= self.graph.capacity() || self.graph.node(target).is_none() {
            return Err(invariant(format!(
                "level-0 edge {origin}->{target} names an unpopulated slot"
            )));
        }
        Ok(())
    }

    /// Chooses an endpoint in an unreachable component that can accept an edge
    /// without disconnecting the component.
    fn choose_endpoint(
        &self,
        component: &[usize],
        limit: usize,
    ) -> Result<RepairEndpoint, HnswError> {
        for &node in component {
            let node_degree = degree(self.graph, node)?;
            if node_degree < limit {
                return Ok(RepairEndpoint {
                    node,
                    evicted: None,
                });
            }
        }

        let Some((node, neighbour)) = self.first_non_bridge_edge(component)? else {
            return Err(invariant(
                "unreachable component has no capacity and no non-bridge edge",
            ));
        };
        Ok(RepairEndpoint {
            node,
            evicted: Some(neighbour),
        })
    }

    /// Chooses a reachable endpoint, preferring the entry point.
    fn choose_reachable_endpoint(
        &self,
        reachable: &[bool],
        entry: usize,
        limit: usize,
    ) -> Result<RepairEndpoint, HnswError> {
        if degree(self.graph, entry)? < limit {
            return Ok(RepairEndpoint {
                node: entry,
                evicted: None,
            });
        }

        let mut component = Vec::new();
        for (node, _) in self.graph.nodes_iter() {
            if !is_reached(reachable, node) {
                continue;
            }
            if degree(self.graph, node)? < limit {
                return Ok(RepairEndpoint {
                    node,
                    evicted: None,
                });
            }
            component.push(node);
        }

        let Some((node, neighbour)) = self.first_non_bridge_edge(&component)? else {
            return Err(invariant(
                "reachable component has no capacity and no non-bridge edge",
            ));
        };
        Ok(RepairEndpoint {
            node,
            evicted: Some(neighbour),
        })
    }

    /// Returns one populated node or an invariant violation.
    fn require_node(&self, node: usize) -> Result<&crate::hnsw::node::Node, HnswError> {
        self.graph.node(node).ok_or_else(|| {
            invariant(format!(
                "node {node} is not populated during connectivity repair"
            ))
        })
    }

    /// Returns the first non-bridge level-0 edge in a connected component.
    ///
    /// Bridge classification uses an iterative Tarjan walk, so a component
    /// whose nodes are all at the degree bound still yields a removable edge
    /// when it contains a cycle. A component with no cycle must contain a node
    /// below the degree bound, which the callers check first.
    fn first_non_bridge_edge(
        &self,
        component: &[usize],
    ) -> Result<Option<(usize, usize)>, HnswError> {
        bridges::first_non_bridge_edge(self.graph, component)
    }
}
