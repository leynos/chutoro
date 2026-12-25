//! Invariant selection and base-layer observations for the mutation property.
//!
//! The mutation property inserts, deletes and reconfigures one index, then
//! checks it after every step. This module decides which invariants each step
//! must satisfy, and runs the independent base-layer oracle from
//! `base_layer_reachability` before test-only healing can hide a split. The
//! parent module generates the plans and applies the mutations.

use proptest::test_runner::TestCaseError;
use tracing::debug;

use crate::hnsw::tests::base_layer_reachability::unreachable_base_layer_nodes;
use crate::{CpuHnsw, HnswInvariant};

/// Selects the invariants a mutation step must satisfy after healing.
///
/// Insertion guarantees base reachability, so every invariant applies until a
/// deletion has been applied. Test-only deletion reconnects former neighbours
/// only where degree limits allow, and healing follows every layer, so it can
/// leave a base-layer split that an upper-layer edge bridges. Later insertions
/// inherit that split, hence the exclusion lasts for the rest of the plan.
pub(super) fn step_invariants(has_deleted: bool) -> impl Iterator<Item = HnswInvariant> + Clone {
    HnswInvariant::all()
        .into_iter()
        .filter(move |&invariant| !has_deleted || invariant != HnswInvariant::BaseReachability)
}

/// Asserts that production insertion left no level-0 split.
///
/// This runs after the bootstrap inserts and before the test-only cross-layer
/// healing, so it observes the commit's own result rather than a later repair.
pub(super) fn assert_base_layer_result(
    index: &CpuHnsw,
    context: &str,
) -> Result<(), TestCaseError> {
    let unreachable = observe_base_layer(index, context)?;
    if unreachable.is_empty() {
        return Ok(());
    }
    debug!(
        context,
        ?unreachable,
        "production insertion left a base-layer split"
    );
    Err(TestCaseError::fail(format!(
        "base-layer split after {context}: {unreachable:?}"
    )))
}

/// Records the observed base-layer result on the current graph.
///
/// Every observation is logged, including an empty set, so the before/after
/// stages documented in property-testing design §2.2 remain comparable. A
/// non-empty result is diagnostic evidence rather than an assertion here.
pub(super) fn record_base_layer_result(
    index: &CpuHnsw,
    context: &str,
) -> Result<(), TestCaseError> {
    let unreachable = observe_base_layer(index, context)?;
    debug!(
        context,
        ?unreachable,
        is_empty = unreachable.is_empty(),
        "observed base-layer state"
    );
    Ok(())
}

/// Runs the test-only base-layer oracle over one graph snapshot.
fn observe_base_layer(index: &CpuHnsw, context: &str) -> Result<Vec<usize>, TestCaseError> {
    index
        .inspect_graph(unreachable_base_layer_nodes)
        .map_err(|err| TestCaseError::fail(format!("graph inspection failed at {context}: {err}")))?
        .map_err(|err| TestCaseError::fail(format!("base-layer oracle failed at {context}: {err}")))
}
