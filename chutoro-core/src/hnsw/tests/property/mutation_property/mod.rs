//! Stateful mutation property covering add/delete/reconfigure sequences.
//!
//! Builds an index from a sampled fixture, executes a series of randomized
//! mutations, and revalidates every structural invariant after each step. The
//! operations are derived from [`MutationPlan`] so the shrinking process can
//! replay the failing sequence deterministically.
//!
//! Each step also observes the test-only base-layer oracle before and after
//! its cross-layer healing and records both results at debug level. The
//! harness does not classify the graph between those observations, so it
//! cannot attribute a remaining split to insertion, mutation, or healing; the
//! observation is diagnostic evidence for the divergence tracked by issues
//! #393 and #495, not a connectivity assertion. See
//! `docs/property-testing-design.md` §2.2.

use proptest::{
    prop_assume,
    test_runner::{TestCaseError, TestCaseResult},
};
use tracing::debug;

mod mutation_pools;
#[cfg(test)]
mod mutation_property_invariant;

use super::{
    support::DenseVectorSource,
    types::{HnswFixture, HnswParamsSeed, MutationOperationSeed, MutationPlan},
};
use crate::hnsw::tests::base_layer_reachability::unreachable_base_layer_nodes;
use crate::{CpuHnsw, DataSource, HnswError, HnswParams};
use mutation_pools::MutationPools;

const MIN_MUTATION_FIXTURE_LEN: usize = 2;
const MAX_MUTATION_FIXTURE_LEN: usize = 48;

pub(super) fn run_mutation_property(fixture: &HnswFixture, plan: &MutationPlan) -> TestCaseResult {
    let (mut active_params, source, len) = setup_mutation_index(fixture)?;
    let mut index = CpuHnsw::with_capacity(active_params.clone(), len)
        .map_err(|err| TestCaseError::fail(format!("with_capacity(len={len}) failed: {err}")))?;
    let mut pools = MutationPools::new(len);
    let mut ctx = MutationContext::new(&mut index, &mut pools, &source);

    bootstrap_and_validate(&mut ctx, plan.initial_population_hint, len)?;

    let applied = apply_mutation_steps(&mut ctx, &mut active_params, plan)?;

    prop_assume!(applied > 0);
    Ok(())
}

struct MutationContext<'a> {
    index: &'a mut CpuHnsw,
    pools: &'a mut MutationPools,
    source: &'a DenseVectorSource,
}

impl<'a> MutationContext<'a> {
    fn new(
        index: &'a mut CpuHnsw,
        pools: &'a mut MutationPools,
        source: &'a DenseVectorSource,
    ) -> Self {
        Self {
            index,
            pools,
            source,
        }
    }
}

fn setup_mutation_index(
    fixture: &HnswFixture,
) -> Result<(HnswParams, DenseVectorSource, usize), TestCaseError> {
    let params = fixture
        .params
        .build()
        .map_err(|err| TestCaseError::fail(format!("invalid params: {err}")))?;
    let source = fixture
        .clone()
        .into_source()
        .map_err(|err| TestCaseError::fail(format!("fixture -> source failed: {err}")))?;
    let len = source.len();
    prop_assume!(len >= MIN_MUTATION_FIXTURE_LEN);
    prop_assume!(len <= MAX_MUTATION_FIXTURE_LEN);
    Ok((params, source, len))
}

fn bootstrap_and_validate(
    ctx: &mut MutationContext<'_>,
    initial_population_hint: u16,
    len: usize,
) -> Result<(), TestCaseError> {
    let initial_population = derive_initial_population(initial_population_hint, len);
    let seeded = ctx.pools.bootstrap(initial_population);
    for node in seeded {
        ctx.index.insert(node, ctx.source).map_err(|err| {
            TestCaseError::fail(format!("initial insert node {node} failed: {err}"))
        })?;
    }

    assert_base_layer_result(ctx.index, "bootstrap before healing")?;
    record_base_layer_result(ctx.index, "bootstrap before healing")?;

    #[cfg(test)]
    heal_graph(ctx.index);

    ctx.index.invariants().check_all().map_err(|err| {
        debug!(len, %err, "invariants failed after bootstrap");
        TestCaseError::fail(format!(
            "invariants failed after bootstrap (len={len}): {err}"
        ))
    })?;
    record_base_layer_result(ctx.index, "bootstrap after healing")?;
    debug!(len, "invariants passed after bootstrap");
    Ok(())
}

/// Asserts that production insertion left no level-0 split.
///
/// This runs after the bootstrap inserts and before the test-only cross-layer
/// healing, so it observes the commit's own result rather than a later repair.
fn assert_base_layer_result(index: &CpuHnsw, context: &str) -> Result<(), TestCaseError> {
    let unreachable = index
        .inspect_graph(unreachable_base_layer_nodes)
        .map_err(|err| TestCaseError::fail(format!("graph inspection failed at {context}: {err}")))?
        .map_err(|err| {
            TestCaseError::fail(format!("base-layer oracle failed at {context}: {err}"))
        })?;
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
/// The bootstrap stage asserts an empty result before test-only healing; every
/// observation is also logged so the before/after stages documented in
/// property-testing design §2.2 remain comparable. A non-empty post-mutation
/// result remains diagnostic evidence rather than an assertion here.
fn record_base_layer_result(index: &CpuHnsw, context: &str) -> Result<(), TestCaseError> {
    let unreachable = index
        .inspect_graph(unreachable_base_layer_nodes)
        .map_err(|err| TestCaseError::fail(format!("graph inspection failed at {context}: {err}")))?
        .map_err(|err| {
            TestCaseError::fail(format!("base-layer oracle failed at {context}: {err}"))
        })?;
    // Log every observation, including an empty set, so the before/after
    // stages documented in property-testing design §2.2 are comparable.
    debug!(
        context,
        ?unreachable,
        is_empty = unreachable.is_empty(),
        "observed base-layer state"
    );
    Ok(())
}

fn apply_mutation_steps(
    ctx: &mut MutationContext<'_>,
    active_params: &mut HnswParams,
    plan: &MutationPlan,
) -> Result<usize, TestCaseError> {
    let mut applied = 0_usize;
    for (step, operation) in plan.operations.iter().enumerate() {
        let outcome = {
            let mut runner = MutationRunner {
                index: ctx.index,
                pools: ctx.pools,
                source: ctx.source,
                active_params,
            };
            runner.apply(operation)?
        };
        if outcome.applied {
            applied += 1;
        }
        debug!(
            step,
            applied = outcome.applied,
            summary = %outcome.summary,
            "hnsw mutation step"
        );
        record_base_layer_result(
            ctx.index,
            &format!("step {step} ({operation:?}) before healing"),
        )?;
        #[cfg(test)]
        heal_graph(ctx.index);
        ctx.index.invariants().check_all().map_err(|err| {
            debug!(
                step,
                applied,
                len = ctx.index.len(),
                operation = ?operation,
                %err,
                "invariants failed after mutation step"
            );
            TestCaseError::fail(format!(
                "invariants failed after step {step} ({operation:?}): {err}",
            ))
        })?;
        record_base_layer_result(
            ctx.index,
            &format!("step {step} ({operation:?}) after healing"),
        )?;
        debug!(
            step,
            applied,
            len = ctx.index.len(),
            operation = ?operation,
            "invariants passed after mutation step"
        );
    }
    Ok(applied)
}

#[cfg(test)]
fn heal_graph(index: &CpuHnsw) {
    index.heal_for_test();
}

struct MutationRunner<'ctx> {
    index: &'ctx mut CpuHnsw,
    pools: &'ctx mut MutationPools,
    source: &'ctx DenseVectorSource,
    active_params: &'ctx mut HnswParams,
}

impl MutationRunner<'_> {
    fn apply(
        &mut self,
        operation: &MutationOperationSeed,
    ) -> Result<OperationOutcome, TestCaseError> {
        match operation {
            MutationOperationSeed::Add { slot_hint } => self.apply_add(*slot_hint),
            MutationOperationSeed::Delete { slot_hint } => self.apply_delete(*slot_hint),
            MutationOperationSeed::Reconfigure { params } => self.apply_reconfigure(params),
        }
    }

    fn apply_add(&mut self, slot_hint: u16) -> Result<OperationOutcome, TestCaseError> {
        let Some(node) = self.pools.select_available(slot_hint) else {
            return Ok(OperationOutcome::skipped("add skipped: no available nodes"));
        };
        let insert_result = self.index.insert(node, self.source);
        insert_result.map_err(|err| mutation_fail("insert", node, &err))?;
        self.pools.mark_inserted(node);
        Ok(OperationOutcome::applied(format!("add node {node}")))
    }

    fn apply_delete(&mut self, slot_hint: u16) -> Result<OperationOutcome, TestCaseError> {
        let Some(node) = self.pools.select_inserted(slot_hint) else {
            return Ok(OperationOutcome::skipped(
                "delete skipped: no inserted nodes",
            ));
        };
        match self.index.delete_node_for_test(node) {
            Ok(true) => {
                self.pools.mark_deleted(node);
                Ok(OperationOutcome::applied(format!("delete node {node}")))
            }
            Ok(false) => Ok(OperationOutcome::skipped(format!(
                "delete skipped: node {node} missing"
            ))),
            Err(err @ HnswError::GraphInvariantViolation { .. }) => {
                Ok(OperationOutcome::skipped(format!("delete aborted: {err}")))
            }
            Err(err) => Err(mutation_fail("delete", node, &err)),
        }
    }

    fn apply_reconfigure(
        &mut self,
        params: &HnswParamsSeed,
    ) -> Result<OperationOutcome, TestCaseError> {
        let next = next_reconfigure_params(self.active_params, params)?;
        self.index
            .reconfigure_for_test(next.clone())
            .map_err(|err| TestCaseError::fail(format!("reconfigure failed: {err}")))?;
        let summary = format!(
            "reconfigure -> M={} ef={}",
            next.max_connections(),
            next.ef_construction(),
        );
        *self.active_params = next;
        Ok(OperationOutcome::applied(summary))
    }
}

pub(super) fn derive_initial_population(hint: u16, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let base = std::ops::Rem::rem(usize::from(hint), len);
    let upper_bound = len >> 1;
    base.max(1).min(upper_bound.max(1))
}

fn next_reconfigure_params(
    current: &HnswParams,
    seed: &HnswParamsSeed,
) -> Result<HnswParams, TestCaseError> {
    let max_connections = seed.max_connections.max(current.max_connections());
    let ef_construction = seed
        .ef_construction
        .max(max_connections)
        .max(current.ef_construction());
    let mut params = HnswParams::new(max_connections, ef_construction)
        .map_err(|err| TestCaseError::fail(format!("reconfigure parameters invalid: {err}")))?;
    params = params
        .with_level_multiplier(seed.level_multiplier)
        .with_max_level(seed.max_level)
        .with_rng_seed(seed.rng_seed)
        .with_distance_cache_config(*current.distance_cache_config());
    Ok(params)
}

fn mutation_fail(action: &str, node: usize, err: &HnswError) -> TestCaseError {
    TestCaseError::fail(format!("{action} node {node} failed: {err}"))
}

struct OperationOutcome {
    applied: bool,
    summary: String,
}

impl OperationOutcome {
    fn applied(summary: impl Into<String>) -> Self {
        Self {
            applied: true,
            summary: summary.into(),
        }
    }

    fn skipped(summary: impl Into<String>) -> Self {
        Self {
            applied: false,
            summary: summary.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Property tests for graph mutations.

    use super::*;
    use rstest::rstest;

    #[rstest]
    fn derive_initial_population_respects_bounds() {
        assert_eq!(derive_initial_population(0, 4), 1);
        assert_eq!(derive_initial_population(5, 4), 1);
        assert_eq!(derive_initial_population(6, 7), 3);
    }

    #[rstest]
    fn derive_initial_population_edge_cases() {
        assert_eq!(derive_initial_population(0, 0), 0);
        assert_eq!(derive_initial_population(1, 0), 0);
        assert_eq!(derive_initial_population(10, 0), 0);

        for hint in [0_u16, 1, 4, 10, u16::MAX] {
            assert_eq!(
                derive_initial_population(hint, 1),
                1,
                "expected 1 initial element for len=1 and hint={hint}",
            );
        }
    }

    #[rstest]
    fn reconfigure_never_decreases_max_connections() {
        let current = HnswParams::new(8, 32).expect("params");
        let seed = HnswParamsSeed {
            max_connections: 2,
            ef_construction: 4,
            level_multiplier: 0.5,
            max_level: 6,
            rng_seed: 11,
        };
        let params = next_reconfigure_params(&current, &seed).expect("reconfigure");
        assert_eq!(params.max_connections(), 8);
        assert!(params.ef_construction() >= params.max_connections());
    }
}
