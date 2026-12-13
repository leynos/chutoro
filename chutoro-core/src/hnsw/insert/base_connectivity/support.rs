//! Shared helpers for base-layer reachability scans and repair.
//!
//! The cut check, component scan, and repair use the same reachability marking
//! and invariant-error construction. Keeping them here leaves the repair
//! orchestration in `mod.rs` focused on the repair policy.

use crate::hnsw::error::HnswError;

/// Reachability flags used while collecting one unreachable component.
pub(super) struct UnreachableScan<'a> {
    /// Nodes reachable from the entry point.
    pub(super) reachable: &'a [bool],
    /// Nodes already added to the component.
    pub(super) visited: &'a mut [bool],
}

/// Marks a node reached, reporting whether the flag changed.
pub(super) fn mark_reached(reached: &mut [bool], node: usize) -> Result<bool, HnswError> {
    let slot = reached
        .get_mut(node)
        .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))?;
    if *slot {
        return Ok(false);
    }
    *slot = true;
    Ok(true)
}

/// Reports whether a node is marked reached.
pub(super) fn is_reached(reached: &[bool], node: usize) -> bool {
    reached.get(node).copied().unwrap_or(false)
}

/// Builds a graph-invariant violation error.
pub(super) fn invariant(message: impl Into<String>) -> HnswError {
    HnswError::GraphInvariantViolation {
        message: message.into(),
    }
}

/// Logs and counts a failed base-layer connectivity check.
pub(super) fn record_repair_failure(err: &HnswError) {
    tracing::error!(
        operation = "restore_base_connectivity",
        error = %err,
        "base-layer connectivity repair failed"
    );
    record_repair_outcome("failed");
}

/// Records the decision reached by one base-layer connectivity check.
#[cfg(feature = "metrics")]
pub(super) fn record_repair_outcome(outcome: &'static str) {
    metrics::counter!(
        "chutoro.hnsw.base_connectivity.repairs_total",
        "outcome" => outcome
    )
    .increment(1);
}

/// Keeps the call sites identical when metrics are disabled.
#[cfg(not(feature = "metrics"))]
pub(super) const fn record_repair_outcome(_outcome: &'static str) {}

/// Records one repair edge and any evictions it required.
#[cfg(feature = "metrics")]
pub(super) fn record_repair_link(evicted: usize) {
    metrics::counter!("chutoro.hnsw.base_connectivity.links_total").increment(1);
    if evicted > 0 {
        metrics::counter!("chutoro.hnsw.base_connectivity.evictions_total")
            .increment(evicted as u64);
    }
}

/// Keeps the call sites identical when metrics are disabled.
#[cfg(not(feature = "metrics"))]
pub(super) const fn record_repair_link(_evicted: usize) {}
