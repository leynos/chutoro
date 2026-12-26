//! Structural invariant checks for the CPU HNSW graph.
//!
//! The checkers are surfaced via [`CpuHnsw::invariants`] so property-based
//! tests can assert graph health after each operation without reimplementing
//! internal traversal logic.

mod bidirectional;
mod degree_bounds;
mod helpers;
mod integrity;
mod layer_consistency;
mod reachability;
mod types;

use tracing::{Level, debug, trace, warn};

use crate::hnsw::{CpuHnsw, graph::Graph, params::HnswParams};

use self::{
    bidirectional::check_bidirectional, degree_bounds::check_degree_bounds,
    layer_consistency::check_layer_consistency, reachability::check_reachability,
};

#[cfg(kani)]
pub(crate) use self::helpers::{
    has_no_self_loops, is_above_entry, is_bidirectional, repeats_earlier_entry,
};

pub use self::types::{HnswInvariant, HnswInvariantViolation, LayerConsistencyDetail};

/// Helper returned by [`CpuHnsw::invariants`] to run structural checks.
#[derive(Debug)]
pub struct HnswInvariantChecker<'index> {
    /// Index whose graph and parameters supply every invariant context.
    index: &'index CpuHnsw,
}

impl<'index> HnswInvariantChecker<'index> {
    /// Bind an invariant checker to one HNSW index.
    pub(super) const fn new(index: &'index CpuHnsw) -> Self {
        Self { index }
    }

    /// Runs all invariants, returning the first violation encountered.
    ///
    /// # Errors
    ///
    /// Returns the first [`HnswInvariantViolation`] discovered.
    pub fn check_all(&self) -> Result<(), HnswInvariantViolation> {
        self.check_many(HnswInvariant::all())
    }

    /// Runs a custom subset of invariants in the provided order.
    ///
    /// # Errors
    ///
    /// Returns the first [`HnswInvariantViolation`] discovered.
    pub fn check_many<I>(&self, invariants: I) -> Result<(), HnswInvariantViolation>
    where
        I: IntoIterator<Item = HnswInvariant>,
        I::IntoIter: Clone,
    {
        self.run_with_mode(invariants, EvaluationMode::FailFast)
    }

    /// Runs a single invariant.
    ///
    /// # Errors
    ///
    /// Returns the [`HnswInvariantViolation`] reported by `invariant`.
    pub fn check(&self, invariant: HnswInvariant) -> Result<(), HnswInvariantViolation> {
        self.check_many([invariant])
    }

    /// Runs the layer-consistency invariant directly.
    ///
    /// # Errors
    ///
    /// Returns an [`HnswInvariantViolation`] if a graph layer is inconsistent.
    pub fn layer_consistency(&self) -> Result<(), HnswInvariantViolation> {
        self.check(HnswInvariant::LayerConsistency)
    }

    /// Runs the degree-bound invariant directly.
    ///
    /// # Errors
    ///
    /// Returns an [`HnswInvariantViolation`] if a node exceeds its degree bound.
    pub fn degree_bounds(&self) -> Result<(), HnswInvariantViolation> {
        self.check(HnswInvariant::DegreeBounds)
    }

    /// Runs the reachability invariant directly.
    ///
    /// The check follows edges at every layer, so it does not enforce the
    /// normative base-layer requirement described in `docs/chutoro-design.md`
    /// §6.5.1.
    ///
    /// # Errors
    ///
    /// Returns an [`HnswInvariantViolation`] if a node is unreachable.
    pub fn reachability(&self) -> Result<(), HnswInvariantViolation> {
        self.check(HnswInvariant::Reachability)
    }

    /// Runs the bidirectional-link invariant directly.
    ///
    /// # Errors
    ///
    /// Returns an [`HnswInvariantViolation`] if a graph link is one-way.
    pub fn bidirectional_links(&self) -> Result<(), HnswInvariantViolation> {
        self.check(HnswInvariant::BidirectionalLinks)
    }

    /// Executes every invariant and returns the full set of violations.
    #[must_use]
    pub fn collect_all(&self) -> Vec<HnswInvariantViolation> {
        self.collect_many(HnswInvariant::all())
    }

    /// Executes the selected invariants and returns every violation discovered.
    #[must_use]
    pub fn collect_many(
        &self,
        invariants: impl IntoIterator<Item = HnswInvariant>,
    ) -> Vec<HnswInvariantViolation> {
        self.collect_many_with_mode(invariants, false)
    }

    /// Executes every invariant and logs each violation as it is recorded.
    ///
    /// Useful when debugging property-test failures where multiple invariant
    /// breaches may be present before shrinking.
    #[must_use]
    pub fn collect_all_with_logging(&self) -> Vec<HnswInvariantViolation> {
        self.collect_many_with_logging(HnswInvariant::all())
    }

    /// Executes the selected invariants, logging each violation as it is
    /// captured.
    #[must_use]
    pub fn collect_many_with_logging(
        &self,
        invariants: impl IntoIterator<Item = HnswInvariant>,
    ) -> Vec<HnswInvariantViolation> {
        self.collect_many_with_mode(invariants, true)
    }

    /// Run requested invariants while optionally collecting logged violations.
    fn collect_many_with_mode(
        &self,
        requested_invariants: impl IntoIterator<Item = HnswInvariant>,
        log_violations: bool,
    ) -> Vec<HnswInvariantViolation> {
        let invariants: Vec<_> = requested_invariants.into_iter().collect();
        let mut violations = Vec::new();
        let mode = EvaluationMode::Collect {
            sink: &mut violations,
            log: log_violations,
        };
        if let Err(err) = self.run_with_mode(invariants.iter().copied(), mode) {
            violations.push(err);
        }
        violations
    }

    /// Run requested invariants using the supplied failure-collection mode.
    fn run_with_mode<I>(
        &self,
        invariants: I,
        mut mode: EvaluationMode<'_>,
    ) -> Result<(), HnswInvariantViolation>
    where
        I: IntoIterator<Item = HnswInvariant>,
        I::IntoIter: Clone,
    {
        self.with_context(|ctx| {
            let iter = invariants.into_iter();
            let (lower, upper) = iter.clone().size_hint();
            let node_count = if tracing::enabled!(Level::DEBUG) {
                Some(ctx.graph.nodes_iter().count())
            } else {
                None
            };
            let entry = ctx.graph.entry();
            debug!(
                invariants_lower = lower,
                invariants_upper = upper,
                graph_nodes = node_count,
                entry = ?entry,
                max_connections = ctx.params.max_connections(),
                ef_construction = ctx.params.ef_construction(),
                max_level = ctx.params.max_level(),
                "running HNSW invariants"
            );
            for invariant in iter {
                trace!(?invariant, "checking invariant");
                dispatch(ctx, invariant, &mut mode)?;
            }
            Ok(())
        })
    }

    /// Read the graph and invoke an operation with graph parameters.
    ///
    /// Invariant checks only read the graph, so they recover from a poisoned
    /// writer rather than reporting it. The warning is emitted after the guard
    /// is released, and on every recovered acquisition, because the poison
    /// flag is never cleared.
    fn with_context<R>(
        &self,
        f: impl FnOnce(GraphContext<'_>) -> Result<R, HnswInvariantViolation>,
    ) -> Result<R, HnswInvariantViolation> {
        let (guard, recovered) = match self.index.graph.read() {
            Ok(guard) => (guard, false),
            Err(poisoned) => (poisoned.into_inner(), true),
        };
        let result = f(GraphContext {
            graph: &guard,
            params: &self.index.params,
        });
        drop(guard);
        if recovered {
            warn!(
                target: "chutoro::poison_recovery",
                resource = "hnsw.invariants.graph",
                "recovered from a poisoned lock"
            );
        }
        result
    }
}

/// Dispatch one invariant to its structural checker.
fn dispatch(
    ctx: GraphContext<'_>,
    invariant: HnswInvariant,
    mode: &mut EvaluationMode<'_>,
) -> Result<(), HnswInvariantViolation> {
    match invariant {
        HnswInvariant::LayerConsistency => check_layer_consistency(ctx, mode),
        HnswInvariant::DegreeBounds => check_degree_bounds(ctx, mode),
        HnswInvariant::Reachability => check_reachability(ctx, mode),
        HnswInvariant::NeighbourIntegrity => integrity::check_lists(ctx, mode),
        HnswInvariant::MaximalEntry => integrity::check_entry(ctx, mode),
        HnswInvariant::BaseReachability => reachability::check_paths(ctx, mode, true),
        HnswInvariant::BidirectionalLinks => check_bidirectional(ctx, mode),
    }
}

/// Immutable graph and parameter references for one invariant pass.
#[derive(Clone, Copy)]
pub(super) struct GraphContext<'a> {
    /// Graph whose adjacency structure is validated.
    graph: &'a Graph,
    /// HNSW parameters defining the structural limits.
    params: &'a HnswParams,
}

/// Selects fail-fast or violation-collection behaviour for a checker pass.
pub(super) enum EvaluationMode<'a> {
    /// Return immediately after the first violation.
    FailFast,
    /// Accumulate violations and optionally log each one.
    Collect {
        /// Destination for collected violations.
        sink: &'a mut Vec<HnswInvariantViolation>,
        /// Whether each violation is emitted through tracing.
        log: bool,
    },
}

impl EvaluationMode<'_> {
    /// Return or record a violation according to the selected evaluation mode.
    fn record(&mut self, violation: HnswInvariantViolation) -> Result<(), HnswInvariantViolation> {
        match self {
            Self::FailFast => Err(violation),
            Self::Collect { sink, log } => {
                if *log {
                    debug!(%violation, "recorded invariant violation");
                }
                sink.push(violation);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests;
