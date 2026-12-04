//! Ensures reciprocal edges for nodes touched during insertion.
//!
//! Reciprocity enforcement cleans up one-way edges that can emerge after
//! trimming and fallback linking. It also provides a workspace to adjust the
//! new node's neighbour lists based on which connections were successfully
//! reciprocated.

#[cfg(kani)]
use super::bounded_collections::BoundedSet as HashSet;
#[cfg(not(kani))]
use std::collections::HashSet;

#[cfg(all(not(kani), any(test, debug_assertions)))]
use crate::hnsw::graph::Graph;

use super::{limits::compute_connection_limit, types::FinalizedUpdate};

/// Verifies reciprocity and degree bounds for insertion-touched nodes.
#[cfg(all(not(kani), any(test, debug_assertions)))]
#[derive(Debug)]
pub(super) struct ReciprocityAuditor<'graph> {
    /// Graph containing the committed adjacency lists under audit.
    graph: &'graph Graph,
}

/// Level-specific limits used while auditing reciprocal edges.
#[cfg(all(not(kani), any(test, debug_assertions)))]
#[derive(Debug, Clone, Copy)]
struct AuditContext {
    /// Graph level under inspection.
    level: usize,
    /// Base connection limit configured for the graph.
    max_connections: usize,
}

#[cfg(all(not(kani), any(test, debug_assertions)))]
impl<'graph> ReciprocityAuditor<'graph> {
    /// Bind an auditor to the graph whose insertion result is inspected.
    pub(super) const fn new(graph: &'graph Graph) -> Self {
        Self { graph }
    }

    /// Assert reciprocal links and degree bounds for every touched node-level pair.
    pub(super) fn assert_reciprocity_for_touched(
        &self,
        touched: &[(usize, usize)],
        max_connections: usize,
    ) {
        let mut seen = HashSet::new();
        for &(origin, level) in touched {
            if !seen.insert((origin, level)) {
                continue;
            }

            let ctx = AuditContext {
                level,
                max_connections,
            };
            self.assert_origin_state(origin, ctx);
        }
    }

    /// Assert the degree and reverse-edge state of one origin node.
    fn assert_origin_state(&self, origin: usize, ctx: AuditContext) {
        let level = ctx.level;
        let Some(origin_node) = self.graph.node(origin) else {
            panic!("reciprocity audit: node {origin} missing from graph");
        };
        if level >= origin_node.level_count() {
            return;
        }

        let origin_neighbours = origin_node.neighbours(level);
        let origin_limit = compute_connection_limit(level, ctx.max_connections);
        assert!(
            origin_neighbours.len() <= origin_limit,
            "reciprocity audit: node {origin} exceeds degree limit {origin_limit} at level \
             {level}; neighbours {origin_neighbours:?}",
        );

        for &target in origin_neighbours {
            self.assert_target_state(origin, target, ctx);
        }
    }

    /// Assert that one target retains the reverse edge from its origin.
    fn assert_target_state(&self, origin: usize, target: usize, ctx: AuditContext) {
        let level = ctx.level;
        let Some(target_node) = self.graph.node(target) else {
            panic!(
                "reciprocity audit: edge {origin}->{target} at level {level} targets missing node",
            );
        };

        let target_levels = target_node.level_count();
        assert!(
            ctx.level < target_levels,
            "reciprocity audit: edge {origin}->{target} points to absent level {level} \
             (target exposes {target_levels} levels)",
        );

        let neighbours = target_node.neighbours(ctx.level);
        let limit = compute_connection_limit(ctx.level, ctx.max_connections);
        assert!(
            neighbours.contains(&origin),
            "reciprocity audit: missing reverse edge {target}->{origin} at level {level}; \
             target degree {} (limit {limit})",
            neighbours.len(),
        );
        assert!(
            neighbours.len() <= limit,
            "reciprocity audit: node {target} exceeds degree limit {limit} at level {level}; \
             neighbours {neighbours:?}",
        );
    }
}

/// Mutable insertion workspace that removes unreciprocated neighbours.
pub(super) struct ReciprocityWorkspace<'a> {
    /// Candidate neighbours retained for the newly inserted node.
    pub(super) filtered: &'a mut [Vec<usize>],
    /// Pre-filter candidates used when a level needs a fallback link.
    pub(super) original: &'a [Vec<usize>],
    /// Final node updates whose reverse links may be adjusted.
    pub(super) final_updates: &'a mut [FinalizedUpdate],
    /// Identifier of the node receiving reciprocal links.
    pub(super) new_node: usize,
    /// Base connection limit used for fallback selection.
    pub(super) max_connections: usize,
}

impl ReciprocityWorkspace<'_> {
    /// Retain reciprocated candidates and restore one fallback when needed.
    pub(super) fn apply(self) {
        let ReciprocityWorkspace {
            filtered,
            original,
            final_updates,
            new_node,
            max_connections,
        } = self;

        let mut selector = FallbackSelector {
            original,
            final_updates,
            new_node,
            max_connections,
        };

        for (level, neighbours) in filtered.iter_mut().enumerate() {
            let reciprocated = selector.reciprocated(level);
            neighbours.retain(|candidate| reciprocated.contains(candidate));

            if !neighbours.is_empty() {
                continue;
            }

            if let Some(candidate) = selector.select(level) {
                neighbours.push(candidate);
            }
        }
    }
}

/// Chooses and updates a fallback reciprocal neighbour for one level.
struct FallbackSelector<'a> {
    /// Original candidates by graph level.
    original: &'a [Vec<usize>],
    /// Committed updates that may receive a reverse edge.
    final_updates: &'a mut [FinalizedUpdate],
    /// Newly inserted node requiring a reciprocal link.
    new_node: usize,
    /// Base connection limit for each candidate level.
    max_connections: usize,
}

impl FallbackSelector<'_> {
    /// Collect candidates that already retain a reverse edge at `level`.
    fn reciprocated(&self, level: usize) -> HashSet<usize> {
        self.final_updates
            .iter()
            .filter_map(|(update, neighbours)| {
                (update.ctx.level == level && neighbours.contains(&self.new_node))
                    .then_some(update.node)
            })
            .collect()
    }

    /// Select or create one reciprocal fallback link at `level`.
    fn select(&mut self, level: usize) -> Option<usize> {
        let fallback_candidates = self
            .original
            .get(level)
            .map_or(&[] as &[usize], Vec::as_slice);
        let limit = compute_connection_limit(level, self.max_connections);

        for &candidate in fallback_candidates {
            let Some((_, neighbour_list)) = self
                .final_updates
                .iter_mut()
                .find(|(update, _)| update.node == candidate && update.ctx.level == level)
            else {
                continue;
            };

            if neighbour_list.contains(&self.new_node) {
                return Some(candidate);
            }
            if neighbour_list.len() < limit {
                neighbour_list.push(self.new_node);
                return Some(candidate);
            }
            if !neighbour_list.is_empty() {
                // Fallback prioritizes connectivity over preserving any prior
                // ordering when no capacity remains; evict the tail entry to
                // guarantee a reciprocal link for the new node.
                neighbour_list.pop();
                neighbour_list.push(self.new_node);
                return Some(candidate);
            }
        }

        None
    }
}
