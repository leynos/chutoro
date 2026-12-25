//! Test-only capture of the links that insertion trimming drops.
//!
//! A committed graph shows that a link has gone, but not why: reconciliation,
//! healing and base repair remove links too. Capturing the drops where trimming
//! decides them lets a test attribute a lost link to trimming.
//!
//! Trimming runs on the inserting thread, so a thread-local capture sees every
//! drop made by insertions inside the closure, and none from other tests.

use std::cell::RefCell;

use crate::hnsw::insert::TrimResult;

/// One link that a trim job was offered and did not keep.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct DroppedLink {
    /// Node whose neighbour list was trimmed.
    pub(crate) node: usize,
    /// Layer of the trimmed list.
    pub(crate) level: usize,
    /// Neighbour that trimming dropped.
    pub(crate) neighbour: usize,
}

thread_local! {
    /// Drops seen by the active capture, or `None` when nothing is capturing.
    static DROPPED: RefCell<Option<Vec<DroppedLink>>> = const { RefCell::new(None) };
}

/// Runs `insertions` and returns its output with the links trimming dropped.
///
/// Captures do not nest: an inner capture takes over from the outer one.
pub(crate) fn capture_dropped_links<T>(insertions: impl FnOnce() -> T) -> (T, Vec<DroppedLink>) {
    DROPPED.set(Some(Vec::new()));
    let output = insertions();
    (output, DROPPED.take().unwrap_or_default())
}

/// Records the `offered` candidates missing from `result`.
pub(super) fn record(offered: &[usize], result: &TrimResult) {
    DROPPED.with_borrow_mut(|capture| {
        let Some(dropped) = capture else { return };
        dropped.extend(
            offered
                .iter()
                .filter(|id| !result.neighbours.contains(id))
                .map(|&neighbour| DroppedLink {
                    node: result.node,
                    level: result.ctx.level,
                    neighbour,
                }),
        );
    });
}
