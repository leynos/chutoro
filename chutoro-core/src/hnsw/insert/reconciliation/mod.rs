//! Reconciles forward and reverse edges during insertion commit.
//!
//! Trimming can remove or reorder neighbours for existing nodes. This module
//! ensures reciprocal edges are maintained, scrubs invalid forward edges, and
//! restores base connectivity when nodes become isolated at the base layer.
//!
//! Scrub requests are deferred to avoid conflicts when multiple updates in the
//! same batch touch overlapping edges. After all updates are processed, the
//! deferred scrubs are filtered against the final edge set to ensure we don't
//! remove edges that were added by later updates.
//!
//! Healing is base-only by design. An emptied neighbour list above level 0 is
//! a permitted state rather than a defect, because upper layers only guide
//! descent while level-0 best-first search produces the result set. See
//! `docs/chutoro-design.md` §6.5.1 and ADR 0012 for the policy and its recall
//! trade-off. Every `level == 0` condition below implements that boundary.

use crate::hnsw::graph::Graph;

use super::{
    base_connectivity::BaseLayerRemovals,
    connectivity::ConnectivityHealer,
    limits::compute_connection_limit,
    types::{DeferredScrub, UpdateContext},
};

/// One forward edge removal and its base-layer healing decision.
#[derive(Debug)]
struct ForwardRemoval {
    /// Neighbour removed from the origin's list.
    target: usize,
    /// Whether the edge was present and removed.
    removed: bool,
    /// Whether the origin is now isolated at level 0.
    should_heal: bool,
}

/// Reconciles forward and reverse edges while committing one insertion.
#[derive(Debug)]
pub(super) struct EdgeReconciler<'graph> {
    /// Graph mutated during insertion reconciliation.
    pub(super) graph: &'graph mut Graph,
    /// Edge removals deferred until all staged updates complete.
    deferred_scrubs: Vec<DeferredScrub>,
    /// Level-0 edges removed while reconciling this insertion.
    base_removals: BaseLayerRemovals,
}

impl<'graph> EdgeReconciler<'graph> {
    /// Creates a reconciler over the graph with no scrubs pending.
    pub(super) const fn new(graph: &'graph mut Graph) -> Self {
        Self {
            graph,
            deferred_scrubs: Vec::new(),
            base_removals: BaseLayerRemovals::new(),
        }
    }

    /// Takes the level-0 edges removed while reconciling this insertion.
    pub(super) fn take_base_removals(&mut self) -> BaseLayerRemovals {
        std::mem::take(&mut self.base_removals)
    }

    /// Returns mutable access to the underlying graph.
    pub(super) const fn graph_mut(&mut self) -> &mut Graph {
        self.graph
    }

    /// Returns shared access to the underlying graph.
    pub(super) const fn graph(&self) -> &Graph {
        self.graph
    }

    /// Removes reciprocal edges for neighbours dropped from the origin.
    ///
    /// Runs after the origin's list write-back so base-layer healing of any
    /// newly isolated node observes final state rather than the stale list.
    pub(super) fn reconcile_removed_edges(
        &mut self,
        ctx: &UpdateContext,
        previous: &[usize],
        next: &[usize],
    ) {
        let mut isolated: Vec<usize> = Vec::new();
        for &target in previous {
            if next.contains(&target) {
                continue;
            }
            if self.remove_reverse_edge(ctx, target) {
                isolated.push(target);
            }
        }

        if isolated.is_empty() {
            return;
        }

        tracing::debug!(
            operation = "reconcile_removed_edges",
            level = ctx.level,
            isolated_count = isolated.len(),
            "healing base connectivity for nodes isolated by removed edges"
        );
        #[cfg(feature = "metrics")]
        metrics::counter!("chutoro.hnsw.reconciliation.healed_nodes_total")
            .increment(isolated.len() as u64);
        let mut healer = ConnectivityHealer::new(self.graph);
        for node in isolated {
            healer.ensure_base_connectivity(node, ctx.max_connections);
        }
        let removals = healer.take_base_removals();
        drop(healer);
        self.base_removals.merge(removals);
    }

    /// Removes the target's reciprocal edge to the origin.
    ///
    /// Returns whether the removal leaves a base-layer target isolated, so the
    /// caller can defer healing until all removals are complete. An emptied
    /// upper-layer list is the permitted isolation state from design §6.5.1
    /// and does not request healing.
    fn remove_reverse_edge(&mut self, ctx: &UpdateContext, target: usize) -> bool {
        let is_isolated = {
            let Some(target_node) = self.graph.node_mut(target) else {
                return false;
            };
            if ctx.level >= target_node.level_count() {
                return false;
            }

            let Some(neighbours) = target_node.neighbours_mut(ctx.level) else {
                return false;
            };
            let Some(pos) = neighbours.iter().position(|&id| id == ctx.origin) else {
                return false;
            };

            neighbours.remove(pos);
            // Base-only by policy: an emptied upper-layer list is permitted
            // because the node stays level-0 reachable when the base layer is
            // connected (ADR 0012); bounded search may stop before visiting it.
            ctx.level == 0 && neighbours.is_empty()
        };

        if ctx.level == 0 {
            self.base_removals.record(ctx.origin, target);
        }
        is_isolated
    }

    /// Retains only targets whose reverse edge could be ensured.
    pub(super) fn reconcile_added_edges(&mut self, ctx: &UpdateContext, next: &mut Vec<usize>) {
        next.retain(|&target| self.ensure_reverse_edge(ctx, target));
    }

    /// Ensures `target` links back to the origin, evicting if at capacity.
    ///
    /// Returns `false` when the target is missing, lacks the level, or is the
    /// origin itself. A self-target is a caller bug: debug builds assert on it,
    /// and other builds reject the request before mutating the graph. An
    /// eviction defers a scrub for the orphaned forward edge.
    ///
    /// # Panics
    ///
    /// Debug builds panic when `target` equals `ctx.origin`, because a
    /// self-loop is never a valid reverse edge.
    pub(super) fn ensure_reverse_edge(&mut self, ctx: &UpdateContext, target: usize) -> bool {
        // Kani rewrites an active `debug_assert!` into `assert!`, so the
        // assertion is compiled out there: the two-node harnesses must explore
        // the self-target branch to prove the mutation-free fallback. Those
        // harnesses prove the fallback, while the debug-profile unit test
        // proves the assertion fires.
        #[cfg(not(kani))]
        debug_assert!(
            target != ctx.origin,
            "ensure_reverse_edge requires target != origin; target {target}, origin {}, level {}",
            ctx.origin,
            ctx.level,
        );
        if target == ctx.origin {
            return false;
        }

        let Some((neighbours, limit)) = Self::target_neighbours(&mut *self.graph, ctx, target)
        else {
            return false;
        };
        if neighbours.contains(&ctx.origin) {
            return true;
        }

        let mut evicted_origin: Option<usize> = None;
        if neighbours.len() < limit {
            neighbours.push(ctx.origin);
        } else if !neighbours.is_empty() {
            // Keep the committed length while making room: drop the front entry
            // and append the origin. A trimmed list is ordered nearest-first, so
            // a front entry there is not the furthest; the workspace fallback
            // instead evicts the tail. Neither choice is a distance judgement,
            // and design §6.8 documents both as local ordering choices rather
            // than a furthest-first policy.
            evicted_origin = Some(neighbours.remove(0));
            neighbours.push(ctx.origin);
        }

        #[cfg(test)]
        {
            assert!(
                neighbours.contains(&ctx.origin),
                "ensure_reverse_edge failed to insert {origin}->{target} at level {level}; degree {} (limit {limit})",
                neighbours.len(),
                origin = ctx.origin,
                target = target,
                level = ctx.level,
            );
        }

        if let Some(evicted) = evicted_origin {
            if ctx.level == 0 {
                self.base_removals.record(target, evicted);
            }
            self.deferred_scrubs.push(DeferredScrub {
                origin: evicted,
                target,
                level: ctx.level,
            });
        }

        true
    }

    /// Returns the target's neighbour list at the update level and its limit.
    ///
    /// Returns `None` when the target is missing or does not expose the level.
    /// Extracted from [`Self::ensure_reverse_edge`] so the entry point keeps a
    /// single lookup path and a tractable cyclomatic complexity.
    fn target_neighbours<'node>(
        graph: &'node mut Graph,
        ctx: &UpdateContext,
        target: usize,
    ) -> Option<(&'node mut Vec<usize>, usize)> {
        let target_node = graph.node_mut(target)?;
        if ctx.level >= target_node.level_count() {
            return None;
        }

        let limit = compute_connection_limit(ctx.level, ctx.max_connections);
        target_node
            .neighbours_mut(ctx.level)
            .map(|neighbours| (neighbours, limit))
    }

    /// Applies all deferred scrubs, removing one-way edges where the reverse
    /// edge was not restored by a later update.
    ///
    /// For each scrub (origin evicted from target), we check:
    /// 1. If target now links back to origin, reciprocity is intact - skip
    /// 2. If origin no longer links to target, the edge is already gone - skip
    /// 3. Otherwise, the forward edge is orphaned - remove it
    pub(super) fn apply_deferred_scrubs(&mut self, max_connections: usize) {
        let scrubs = std::mem::take(&mut self.deferred_scrubs);
        for scrub in scrubs {
            // Check if target now has a forward link back to origin (i.e.,
            // a later update re-added the reciprocal edge).
            let target_links_origin = self
                .graph
                .node(scrub.target)
                .and_then(|node| {
                    (scrub.level < node.level_count())
                        .then(|| node.neighbours(scrub.level).contains(&scrub.origin))
                })
                .unwrap_or(false);

            if target_links_origin {
                continue;
            }

            tracing::debug!(
                operation = "apply_deferred_scrubs",
                level = scrub.level,
                "scrubbing orphaned forward edge left by an eviction"
            );
            #[cfg(feature = "metrics")]
            metrics::counter!(
                "chutoro.hnsw.reconciliation.orphan_scrubs_total",
                "layer" => if scrub.level == 0 { "base" } else { "upper" }
            )
            .increment(1);
            let ctx = UpdateContext {
                origin: scrub.origin,
                level: scrub.level,
                max_connections,
            };
            self.remove_forward_edge_from(&ctx, scrub.target);
        }
    }

    /// Returns true if connectivity healing should be triggered after removing
    /// a neighbour. Healing is needed when a node becomes isolated at the base
    /// layer after a successful removal.
    ///
    /// The `level == 0` requirement is the policy boundary: upper-layer
    /// isolation is permitted, so a scrub that empties an upper-layer list is
    /// left alone. See design §6.5.1 and ADR 0012.
    const fn should_heal_connectivity(
        initial_len: usize,
        neighbours: &[usize],
        level: usize,
    ) -> bool {
        let neighbour_was_removed = initial_len != neighbours.len();
        let is_base_layer = level == 0;
        let is_now_isolated = neighbours.is_empty();

        neighbour_was_removed && is_base_layer && is_now_isolated
    }

    /// Removes the origin's forward edge to `target`, healing base-layer
    /// isolation the removal causes.
    pub(super) fn remove_forward_edge_from(&mut self, ctx: &UpdateContext, target: usize) {
        let Some(removal) = self.remove_forward_neighbour(ctx, target) else {
            return;
        };
        self.heal_after_forward_removal(ctx, &removal);
    }

    /// Removes one forward neighbour and reports the removal and healing need.
    ///
    /// Returns `None` when the origin or its level is unavailable, in which
    /// case there is no edge to remove.
    fn remove_forward_neighbour(
        &mut self,
        ctx: &UpdateContext,
        target: usize,
    ) -> Option<ForwardRemoval> {
        let origin_node = self.graph.node_mut(ctx.origin)?;
        if ctx.level >= origin_node.level_count() {
            return None;
        }

        let neighbours = origin_node.neighbours_mut(ctx.level)?;
        let initial_len = neighbours.len();
        let position = neighbours.iter().position(|&id| id == target);
        if let Some(pos) = position {
            neighbours.remove(pos);
        }
        let removed = position.is_some();
        let should_heal =
            removed && Self::should_heal_connectivity(initial_len, neighbours, ctx.level);
        Some(ForwardRemoval {
            target,
            removed,
            should_heal,
        })
    }

    /// Heals the base layer when the removal isolated the origin and records
    /// the removed level-0 pair for the commit-level cut check.
    fn heal_after_forward_removal(&mut self, ctx: &UpdateContext, removal: &ForwardRemoval) {
        if removal.should_heal {
            let mut healer = ConnectivityHealer::new(self.graph);
            healer.ensure_base_connectivity(ctx.origin, ctx.max_connections);
            let removals = healer.take_base_removals();
            drop(healer);
            self.base_removals.merge(removals);
        }
        if removal.removed && ctx.level == 0 {
            self.base_removals.record(ctx.origin, removal.target);
        }
    }
}

#[cfg(test)]
mod tests;
