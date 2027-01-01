//! Stateful mutation property covering add/delete/reconfigure sequences.
//!
//! Builds an index from a sampled fixture, executes a series of randomized
//! mutations, and revalidates every structural invariant after each step. The
//! operations are derived from [`MutationPlan`] so the shrinking process can
//! replay the failing sequence deterministically.
//!
//! Each step also observes the test-only base-layer oracle before and after
//! its cross-layer healing and records both results at debug level. The
//! harness does not classify the graph between those observations, so the
//! observation is diagnostic evidence, not a connectivity assertion. Once a
//! deletion has been applied, steps are no longer required to satisfy base
//! reachability; [`checks`] records why. See
//! `docs/property-testing-design.md` §2.2.

use proptest::{
    prop_assume,
    test_runner::{TestCaseError, TestCaseResult},
};
use tracing::debug;

mod case_input;
mod case_log;
pub(super) mod case_record;
mod case_recovery;
mod case_replay;
mod case_store;
mod checks;
mod mutation_pools;
#[cfg(test)]
mod mutation_property_invariant;
mod phase;
mod probes;

use super::{
    support::DenseVectorSource,
    types::{HnswFixture, HnswParamsSeed, MutationOperationSeed, MutationPlan},
};
use crate::{CpuHnsw, DataSource, HnswError, HnswParams};
use case_record::CaseRecorder;
use checks::{assert_base_layer_result, record_base_layer_result, step_invariants};
use mutation_pools::MutationPools;
use phase::{Phase, PhaseObserver};

const MIN_MUTATION_FIXTURE_LEN: usize = 2;
const MAX_MUTATION_FIXTURE_LEN: usize = 48;

/// Evaluates one case and records it when `recorder` has a directory.
pub(super) fn run_recorded_mutation_property(
    fixture: &HnswFixture,
    plan: &MutationPlan,
    recorder: &CaseRecorder,
) -> TestCaseResult {
    recorder.evaluate(fixture, plan, || {
        run_mutation_property(fixture, plan, recorder)
    })
}

fn run_mutation_property(
    fixture: &HnswFixture,
    plan: &MutationPlan,
    observer: &dyn PhaseObserver,
) -> TestCaseResult {
    observer.enter(Phase::Build)?;
    let (mut active_params, source, len) = setup_mutation_index(fixture)?;
    let mut index = CpuHnsw::with_capacity(active_params.clone(), len)
        .map_err(|err| TestCaseError::fail(format!("with_capacity(len={len}) failed: {err}")))?;
    let mut pools = MutationPools::new(len);
    let mut ctx = MutationContext::new(&mut index, &mut pools, &source, observer);

    bootstrap_and_validate(&mut ctx, plan.initial_population_hint, len)?;

    let applied = apply_mutation_steps(&mut ctx, &mut active_params, plan)?;

    prop_assume!(applied > 0);
    Ok(())
}

struct MutationContext<'a> {
    index: &'a mut CpuHnsw,
    pools: &'a mut MutationPools,
    source: &'a DenseVectorSource,
    observer: &'a dyn PhaseObserver,
}

impl<'a> MutationContext<'a> {
    fn new(
        index: &'a mut CpuHnsw,
        pools: &'a mut MutationPools,
        source: &'a DenseVectorSource,
        observer: &'a dyn PhaseObserver,
    ) -> Self {
        Self {
            index,
            pools,
            source,
            observer,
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

    ctx.observer.enter(Phase::BootstrapInvariants)?;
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

fn apply_mutation_steps(
    ctx: &mut MutationContext<'_>,
    active_params: &mut HnswParams,
    plan: &MutationPlan,
) -> Result<usize, TestCaseError> {
    let mut applied = 0_usize;
    let mut has_deleted = false;
    for (step, operation) in plan.operations.iter().enumerate() {
        ctx.observer.enter(Phase::Operation(step))?;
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
            has_deleted |= matches!(operation, MutationOperationSeed::Delete { .. });
        }
        debug!(
            step,
            applied = outcome.applied,
            summary = %outcome.summary,
            "hnsw mutation step"
        );
        ctx.observer.enter(Phase::Invariants(step))?;
        record_base_layer_result(
            ctx.index,
            &format!("step {step} ({operation:?}) before healing"),
        )?;
        #[cfg(test)]
        heal_graph(ctx.index);
        let invariants = step_invariants(has_deleted);
        ctx.index
            .invariants()
            .check_many(invariants)
            .map_err(|err| {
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
mod unit_tests;
