//! Validate per-layer adjacency and the highest occupied layer independently.
//!
//! `check_lists` reports self-loops and repeated neighbours, and `check_entry`
//! reports an entry point below the highest occupied level. The sibling degree,
//! symmetry and reachability checks accept all three defects, so each needs its
//! own check. The parent module dispatches both functions as
//! [`HnswInvariant`](super::HnswInvariant) variants.
//!
//! The per-entry predicates live in `helpers` and are shared with the Kani
//! proofs. The fixtures in `tests::integrity` build each defect by hand instead
//! of deriving it from those predicates.

use super::{
    EvaluationMode, GraphContext, HnswInvariantViolation as Violation,
    helpers::{LayerValidator, is_above_entry, is_self_loop, repeats_earlier_entry},
};

/// A target may recur across layers, but never within one list.
pub(super) fn check_lists(
    ctx: GraphContext<'_>,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), Violation> {
    for (node, item) in ctx.graph.nodes_iter() {
        for layer in 0..item.level_count() {
            check_list(node, layer, item.neighbours(layer), mode)?;
        }
    }
    Ok(())
}

/// Report every self-loop and every extra occurrence in one adjacency list.
fn check_list(
    node: usize,
    layer: usize,
    list: &[usize],
    mode: &mut EvaluationMode<'_>,
) -> Result<(), Violation> {
    for (offset, &target) in list.iter().enumerate() {
        if is_self_loop(node, target) {
            mode.record(Violation::SelfLoop { node, layer })?;
        }
        if repeats_earlier_entry(list, offset) {
            mode.record(Violation::DuplicateNeighbour {
                node,
                target,
                layer,
            })?;
        }
    }
    Ok(())
}

/// Require a recorded entry to exist, and to occupy the highest level.
///
/// A recorded entry is validated even when no node is populated, so a stale
/// entry in an empty graph is reported. A tie at the maximum level does not
/// constrain the choice of entry.
pub(super) fn check_entry(
    ctx: GraphContext<'_>,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), Violation> {
    let highest = ctx
        .graph
        .nodes_iter()
        .map(|(_, n)| n.level_count().saturating_sub(1))
        .max();
    let Some(entry) = ctx.graph.entry() else {
        return highest.map_or(Ok(()), |_| mode.record(Violation::MissingEntryPoint));
    };
    if let Err(err) = LayerValidator::new(ctx.graph).ensure(entry.node, entry.node, entry.level) {
        return mode.record(err);
    }
    if let Some(maximum) = highest.filter(|&level| is_above_entry(entry.level, level)) {
        mode.record(Violation::NonMaximalEntry {
            level: entry.level,
            maximum,
        })?;
    }
    Ok(())
}
