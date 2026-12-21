//! Validate per-layer adjacency and the highest occupied layer independently.

use super::{
    EvaluationMode, GraphContext, HnswInvariantViolation as Violation, helpers::LayerValidator,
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

/// Compare only earlier targets so each extra occurrence produces one report.
fn check_list(
    node: usize,
    layer: usize,
    list: &[usize],
    mode: &mut EvaluationMode<'_>,
) -> Result<(), Violation> {
    for (offset, &target) in list.iter().enumerate() {
        if node == target {
            mode.record(Violation::SelfLoop { node, layer })?;
        }
        if list
            .get(..offset)
            .is_some_and(|prefix| prefix.contains(&target))
        {
            mode.record(Violation::DuplicateNeighbour {
                node,
                target,
                layer,
            })?;
        }
    }
    Ok(())
}

/// A tie at the maximum level does not constrain the choice of entry.
pub(super) fn check_entry(
    ctx: GraphContext<'_>,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), Violation> {
    let Some(maximum) = ctx
        .graph
        .nodes_iter()
        .map(|(_, n)| n.level_count().saturating_sub(1))
        .max()
    else {
        return Ok(());
    };
    let Some(entry) = ctx.graph.entry() else {
        return mode.record(Violation::MissingEntryPoint);
    };
    if let Err(err) = LayerValidator::new(ctx.graph).ensure(entry.node, entry.node, entry.level) {
        return mode.record(err);
    }
    if entry.level < maximum {
        mode.record(Violation::NonMaximalEntry {
            level: entry.level,
            maximum,
        })?;
    }
    Ok(())
}
