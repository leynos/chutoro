//! Maintains connectivity invariants when new edges are added or removed.
//!
//! Connectivity healing covers fallback linking for the newly inserted node,
//! base-layer reachability guarantees, and cleanup of evicted edges when
//! neighbour lists overflow.
//!
//! The healing process uses an iterative work queue to avoid deep recursion.

#[cfg(not(kani))]
use std::collections::HashSet;

use super::base_connectivity::BaseLayerRemovals;
use super::limits::compute_connection_limit;
use super::types::{LinkContext, UpdateContext};
use crate::hnsw::graph::Graph;

/// Visited-node set for the iterative healing queues.
///
/// Production builds use a `HashSet`. Under Kani the default hasher's
/// randomized `SipHash` state is symbolic whenever a harness lets a node, a
/// level, or a connection budget vary, so the linear-scan set below is
/// substituted; healing queues visit each node at most once, so the scan stays
/// bounded.
#[cfg(not(kani))]
type VisitedSet = HashSet<usize>;

#[cfg(kani)]
type VisitedSet = LinearVisitedSet;

/// Linear-scan visited set standing in for `HashSet` under Kani.
///
/// Compiled under `cfg(test)` as well so its equivalence to `HashSet`
/// semantics is asserted in normal CI. The concrete two-node, spare-capacity
/// healing path is proved by the `kani_proofs::connectivity` harness; eviction
/// cascades and wider graphs remain covered by the normal healing tests.
#[cfg(any(kani, test))]
#[derive(Debug, Default)]
struct LinearVisitedSet {
    seen: Vec<usize>,
}

#[cfg(any(kani, test))]
impl LinearVisitedSet {
    /// Creates an empty visited set.
    #[cfg(kani)]
    fn new() -> Self {
        Self::default()
    }

    /// Inserts `id`, returning `true` when it was not already present.
    fn insert(&mut self, id: usize) -> bool {
        if self.seen.contains(&id) {
            return false;
        }
        self.seen.push(id);
        true
    }
}

/// Repairs base-layer connectivity after insertion reconciliation.
#[derive(Debug)]
pub(super) struct ConnectivityHealer<'graph> {
    /// Graph whose adjacency lists are repaired during healing.
    pub(super) graph: &'graph mut Graph,
    /// Level-0 edges this healer removed while evicting neighbours.
    base_removals: BaseLayerRemovals,
}

/// Result of adding one directed neighbour relationship.
#[derive(Debug)]
enum DirectedLinkOutcome {
    /// The origin or level was unavailable, or the target was not retained.
    Rejected,
    /// The target was retained, with an optional displaced neighbour.
    Linked {
        /// Neighbour displaced to make room for the target, when at capacity.
        evicted: Option<usize>,
    },
}

/// Inputs for one directed neighbour insertion.
#[derive(Debug)]
struct DirectedLink {
    /// Node whose adjacency list is updated.
    origin: usize,
    /// Neighbour to retain in the origin's adjacency list.
    target: usize,
    /// Layer whose adjacency list is updated.
    level: usize,
    /// Maximum permitted neighbours at `level`.
    limit: usize,
}

impl<'graph> ConnectivityHealer<'graph> {
    /// Creates a healer over the graph.
    pub(super) const fn new(graph: &'graph mut Graph) -> Self {
        Self {
            graph,
            base_removals: BaseLayerRemovals::new(),
        }
    }

    /// Takes the level-0 edges this healer removed during evictions.
    pub(super) fn take_base_removals(&mut self) -> BaseLayerRemovals {
        std::mem::take(&mut self.base_removals)
    }

    /// Ensures a node has base connectivity by linking it to the entry node.
    ///
    /// Healing is deliberately limited to level 0. Upper-layer isolation is a
    /// permitted state after eviction: an upper-isolated node cannot guide
    /// greedy descent, but it stays structurally reachable through level-0
    /// edges when the base layer is connected, so bounded best-first search
    /// can still visit it. A bounded `ef` may stop before it does, which is
    /// the possible recall reduction a larger `ef` can offset. The policy,
    /// its layer rationale and the trade-off are recorded in
    /// `docs/chutoro-design.md` §6.5.1 and ADR 0012.
    ///
    /// Uses an iterative work queue to process any nodes that become isolated
    /// due to evictions, avoiding deep recursion that could cause stack overflow.
    pub(super) fn ensure_base_connectivity(&mut self, node: usize, max_connections: usize) {
        let mut work_queue: Vec<usize> = vec![node];
        let mut visited = VisitedSet::new();

        while let Some(current) = work_queue.pop() {
            if !visited.insert(current) {
                continue;
            }

            let Some(entry) = self.graph.entry() else {
                continue;
            };

            if entry.node == current {
                continue;
            }

            let ctx = UpdateContext {
                origin: entry.node,
                level: 0,
                max_connections,
            };

            if let Some(evicted) = self.link_new_node_inner(&ctx, current) {
                work_queue.push(evicted);
            }
        }
    }

    /// Links the new node to the origin, dispatching on layer semantics.
    pub(super) fn link_new_node(&mut self, ctx: &UpdateContext, new_node: usize) -> bool {
        if ctx.level == 0 {
            self.link_new_node_base_layer(ctx, new_node)
        } else {
            self.link_new_node_upper_layer(ctx, new_node)
        }
    }

    /// Handles base layer (level 0) linking with iterative eviction processing.
    fn link_new_node_base_layer(&mut self, ctx: &UpdateContext, new_node: usize) -> bool {
        let result = self.link_new_node_inner(ctx, new_node);
        if let Some(evicted) = result {
            self.process_eviction_queue(evicted, ctx.max_connections);
        }

        result.is_some() || self.node_has_link(new_node, ctx.origin, 0)
    }

    /// Handles upper layer linking.
    fn link_new_node_upper_layer(&mut self, ctx: &UpdateContext, new_node: usize) -> bool {
        self.link_new_node_inner(ctx, new_node).is_some()
            || self.node_has_link(new_node, ctx.origin, ctx.level)
    }

    /// Processes evicted nodes iteratively to restore their connectivity.
    fn process_eviction_queue(&mut self, initial: usize, max_connections: usize) {
        let mut work_queue: Vec<usize> = vec![initial];
        let mut visited = VisitedSet::new();

        while let Some(current) = work_queue.pop() {
            if let Some(evicted) = self.try_heal_node(&mut visited, current, max_connections) {
                work_queue.push(evicted);
            }
        }
    }

    /// Attempts to heal connectivity for a single node, returning any newly evicted node.
    fn try_heal_node(
        &mut self,
        visited: &mut VisitedSet,
        current: usize,
        max_connections: usize,
    ) -> Option<usize> {
        if !visited.insert(current) {
            return None;
        }

        let entry = self.graph.entry()?;
        if entry.node == current {
            return None;
        }

        let heal_ctx = UpdateContext {
            origin: entry.node,
            level: 0,
            max_connections,
        };

        self.link_new_node_inner(&heal_ctx, current)
    }

    /// Checks if a node has a link to a target at a given level.
    fn node_has_link(&self, node: usize, target: usize, level: usize) -> bool {
        self.graph
            .node(node)
            .is_some_and(|n| level < n.level_count() && n.neighbours(level).contains(&target))
    }

    /// Inner implementation of `link_new_node` that returns the evicted node (if any)
    /// instead of recursively handling it.
    fn link_new_node_inner(&mut self, ctx: &UpdateContext, new_node: usize) -> Option<usize> {
        let limit = compute_connection_limit(ctx.level, ctx.max_connections);
        let DirectedLinkOutcome::Linked {
            evicted: evicted_node,
        } = self.link_directed(&DirectedLink {
            origin: ctx.origin,
            target: new_node,
            level: ctx.level,
            limit,
        })
        else {
            return None;
        };
        if matches!(
            self.link_directed(&DirectedLink {
                origin: new_node,
                target: ctx.origin,
                level: ctx.level,
                limit,
            }),
            DirectedLinkOutcome::Rejected
        ) {
            return None;
        }

        // Return the evicted node that needs cleanup instead of recursing
        Some(evicted_node.map_or(new_node, |node_id| {
            self.clean_up_evicted_edge_inner(node_id, ctx)
        }))
    }

    /// Adds one directed edge and reports whether the target was retained.
    fn link_directed(&mut self, link: &DirectedLink) -> DirectedLinkOutcome {
        #[cfg(test)]
        let target_was_present;
        let (target_linked, evicted) = {
            let Some(origin_node) = self.graph.node_mut(link.origin) else {
                return DirectedLinkOutcome::Rejected;
            };
            let Some(neighbours) = origin_node.neighbours_mut(link.level) else {
                return DirectedLinkOutcome::Rejected;
            };
            #[cfg(test)]
            {
                target_was_present = neighbours.contains(&link.target);
            }
            let evicted = Self::add_to_neighbour_list(neighbours, link.target, link.limit);
            (neighbours.contains(&link.target), evicted)
        };

        if !target_linked {
            return DirectedLinkOutcome::Rejected;
        }

        if link.level == 0
            && let Some(evicted_node) = evicted
        {
            self.base_removals.record(link.origin, evicted_node);
        }

        #[cfg(test)]
        if !target_was_present {
            self.graph.record_touched_nodes([(link.origin, link.level)]);
        }

        DirectedLinkOutcome::Linked { evicted }
    }

    /// Cleans up a forward edge and returns the node to handle iteratively.
    fn clean_up_evicted_edge_inner(&mut self, evicted: usize, ctx: &UpdateContext) -> usize {
        let Some((removed, is_isolated)) = self.remove_origin_from_evicted(evicted, ctx) else {
            return ctx.origin; // Link succeeded to origin's perspective
        };
        self.record_evicted_cleanup(evicted, ctx, removed);
        if is_isolated {
            evicted // Return isolated node for caller to queue
        } else {
            ctx.origin // Link succeeded
        }
    }

    /// Removes `ctx.origin` from the evicted node's layer list when present.
    ///
    /// Returns the removal flag and whether the list is now empty at level 0.
    /// Returns `None` when the node or level is unavailable, where the link
    /// remains valid from the origin's perspective.
    fn remove_origin_from_evicted(
        &mut self,
        evicted: usize,
        ctx: &UpdateContext,
    ) -> Option<(bool, bool)> {
        let evicted_node = self.graph.node_mut(evicted)?;
        if ctx.level >= evicted_node.level_count() {
            return None;
        }

        let evicted_neighbours = evicted_node.neighbours_mut(ctx.level)?;
        let position = evicted_neighbours.iter().position(|&id| id == ctx.origin);
        if let Some(pos) = position {
            evicted_neighbours.remove(pos);
        }
        let removed = position.is_some();
        let is_isolated = ctx.level == 0 && evicted_neighbours.is_empty();
        Some((removed, is_isolated))
    }

    /// Records a removed reverse edge for the commit-level cut check.
    fn record_evicted_cleanup(&mut self, evicted: usize, ctx: &UpdateContext, removed: bool) {
        if !removed {
            return;
        }
        if ctx.level == 0 {
            self.base_removals.record(evicted, ctx.origin);
        }
        #[cfg(test)]
        self.graph.record_touched_nodes([(evicted, ctx.level)]);
    }

    /// Link a node to the entry point when other fallback candidates fail.
    pub(super) fn attach_entry_fallback(
        &mut self,
        level: usize,
        max_connections: usize,
        new_node: usize,
    ) -> Option<usize> {
        self.graph.entry().and_then(|entry| {
            let ctx = UpdateContext {
                origin: entry.node,
                level,
                max_connections,
            };
            self.link_new_node(&ctx, new_node).then_some(entry.node)
        })
    }

    /// Select the first fallback candidate that accepts a reciprocal link.
    pub(super) fn select_new_node_fallback(
        &mut self,
        ctx: LinkContext,
        fallback: Option<&[usize]>,
    ) -> Option<usize> {
        let linked = fallback
            .into_iter()
            .flat_map(|candidates| candidates.iter().copied())
            .find(|&candidate| {
                let link = UpdateContext {
                    origin: candidate,
                    level: ctx.level,
                    max_connections: ctx.max_connections,
                };
                self.link_new_node(&link, ctx.new_node)
            });

        linked.or_else(|| self.attach_entry_fallback(ctx.level, ctx.max_connections, ctx.new_node))
    }

    /// Insert a neighbour and return the displaced tail when capacity is full.
    fn add_to_neighbour_list(
        neighbours: &mut Vec<usize>,
        new_id: usize,
        limit: usize,
    ) -> Option<usize> {
        if neighbours.contains(&new_id) {
            return None;
        }
        if neighbours.len() < limit {
            neighbours.push(new_id);
            return None;
        }
        if let Some(evicted) = neighbours.pop() {
            neighbours.push(new_id);
            return Some(evicted);
        }
        None
    }
}

#[cfg(test)]
#[path = "connectivity/tests.rs"]
mod tests;
