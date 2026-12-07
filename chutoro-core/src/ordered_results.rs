//! Order-preserving collection of indexed parallel results.
//!
//! The CPU pipeline and the incremental session both run one independent HNSW
//! search per source index on the caller's Rayon pool. Both stages share the
//! same observable contract: values must come back in source-index order, and
//! when several searches fail the reported error must belong to the lowest
//! source index rather than whichever worker finished first.
//!
//! Rayon preserves order for indexed iterators, but collecting directly into
//! `Result<Vec<T>, E>` short-circuits and returns a completion-ordered error.
//! This module owns the non-short-circuiting alternative so every parallel
//! stage applies the same rule instead of restating the fold.
//!
//! Only [`IndexedParallelIterator`] values are accepted, so the ordering
//! prerequisite is checked by the compiler instead of being restated for each
//! call site.
//!
//! Reuse policy: only CPU-gated stages that perform one independent operation
//! per index may call these helpers. Do not use them for work that depends on a
//! previous result, and do not build a pool here: the caller's pool is the
//! execution context, which keeps thread-count control at the public boundary.

use std::result::Result;

use rayon::prelude::*;

/// Collects every indexed parallel outcome into source order.
///
/// The iterator is drained completely before this function returns, so every
/// index runs even when an earlier one failed. That is what allows a caller to
/// apply successful results before reporting the first error. Callers that
/// treat any failure as a whole-stage failure use
/// [`collect_ordered_results`] instead.
#[must_use]
pub(crate) fn collect_ordered_outcomes<T, E>(
    results: impl IndexedParallelIterator<Item = Result<T, E>>,
) -> Vec<Result<T, E>>
where
    T: Send,
    E: Send,
{
    results.collect()
}

/// Collects indexed parallel results, returning the error at the lowest index.
///
/// The parallel iterator is drained completely before any error is inspected,
/// so every index runs. Collecting into a `Vec` first and then folding it
/// serially selects the error at the lowest source index. Collecting directly
/// into `Result<Vec<_>, _>` would instead return whichever error Rayon observes
/// first, which is not deterministic across thread counts.
pub(crate) fn collect_ordered_results<T, E>(
    results: impl IndexedParallelIterator<Item = Result<T, E>>,
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
{
    collect_ordered_outcomes(results).into_iter().collect()
}
