//! Entry-point initialization and promotion for the HNSW graph.
//!
//! The first node written into a graph becomes the entry point
//! unconditionally, because a level-zero first node must still be reachable.
//! Later nodes promote only when their top level is strictly greater than the
//! current entry level. Keeping the rule and the state write here gives the
//! executor and the bounded Kani harnesses one implementation to share.

use super::{Graph, NodeContext};
use crate::hnsw::{error::HnswError, types::EntryPoint};

impl Graph {
    /// Insert the first node and make it the graph entry point.
    pub(crate) fn insert_first(&mut self, ctx: NodeContext) -> Result<(), HnswError> {
        self.attach_node(ctx)?;
        self.promote_entry_to(ctx);
        Ok(())
    }

    /// Records the node as the graph entry point.
    pub(super) const fn promote_entry_to(&mut self, ctx: NodeContext) {
        self.entry = Some(EntryPoint {
            node: ctx.node,
            level: ctx.level,
        });
    }

    /// Reports whether `level` is strictly above the current entry level.
    ///
    /// A missing entry point is treated as level zero. The first node is not
    /// gated by this predicate: [`Graph::insert_first`] writes the entry
    /// unconditionally through `promote_entry_to`, because a first node at
    /// level zero must still become the graph's entry point.
    ///
    /// # Examples
    /// ```rust,ignore
    /// use crate::hnsw::{graph::Graph, types::EntryPoint};
    ///
    /// assert!(!Graph::should_promote_entry(None, 0));
    /// assert!(Graph::should_promote_entry(None, 1));
    /// let current = Some(EntryPoint { node: 0, level: 2 });
    /// assert!(!Graph::should_promote_entry(current, 2));
    /// assert!(Graph::should_promote_entry(current, 3));
    /// ```
    pub(crate) fn should_promote_entry(current: Option<EntryPoint>, level: usize) -> bool {
        level > current.map_or(0, |entry| entry.level)
    }

    /// Promote a node when its layer is above the current entry point.
    ///
    /// The strict comparison is shared with [`Graph::should_promote_entry`] so
    /// the executor's prepared flag and this state write cannot drift apart.
    pub(crate) fn promote_entry(&mut self, node: usize, level: usize) {
        if Self::should_promote_entry(self.entry, level) {
            self.entry = Some(EntryPoint { node, level });
        }
    }
}
