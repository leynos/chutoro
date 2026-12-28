//! Model-based property test for count-triggered session refresh.
//!
//! Generated operation histories compare a real session with an integer-only
//! transition model. The model predicts point count, published length and
//! refresh counts without calling session methods or the production policy
//! predicate. Deterministic witnesses make every required history class
//! observable in each run, while generated traces vary thresholds and batches.

use std::cell::RefCell;
use std::sync::Arc;

use proptest::prelude::*;
use proptest::test_runner::{Config as ProptestConfig, TestCaseError, TestCaseResult, TestRunner};

use super::failable_source::{FailableSource, FailureMode};
use super::refresh_errors::build_failable_session;
use crate::test_utils::suite_proptest_config;
use crate::{ChutoroBuilder, ClusteringSession, SessionRefreshPolicy};

mod coverage;

use coverage::{AppendTransition, Coverage, ModelState};

const SOURCE_LEN: usize = 48;
const MAX_OPERATIONS: usize = 24;
const CASES: u32 = 64;

/// A mutation or refresh in one abstract operation history.
#[derive(Clone, Copy, Debug)]
enum Op {
    /// Append this many next contiguous point indices.
    Append(usize),
    /// Append this many valid indices, then the first out-of-range index.
    AppendWithInvalidTail(usize),
    /// Manually refresh using a healthy source.
    ManualRefresh,
    /// Manually refresh while source distance queries are armed to fail.
    FailingManualRefresh,
    /// Append an empty batch while source distance queries are armed to fail.
    FailingEmptyAppend,
}

/// Runs a real session alongside the independent transition model.
struct Harness {
    /// Production session under test.
    session: ClusteringSession<FailableSource>,
    /// Shared source used to inject refresh failures.
    source: Arc<FailableSource>,
    /// Contract oracle with no session or policy dependency.
    model: ModelState,
    /// Coverage observed while applying this history.
    coverage: Coverage,
}

impl Harness {
    /// Builds a session and empty oracle for the selected threshold.
    fn new(threshold: Option<usize>) -> Result<Self, String> {
        let values = (0..SOURCE_LEN)
            .map(|value| {
                u16::try_from(value)
                    .map(f32::from)
                    .map_err(|error| format!("source index conversion failed: {error}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let source = Arc::new(FailableSource::with_values(values, FailureMode::DataSource));
        let policy = SessionRefreshPolicy::manual()
            .with_refresh_every_n(threshold.and_then(std::num::NonZeroUsize::new));
        let builder = ChutoroBuilder::new().with_session_refresh_policy(policy);
        let session = build_failable_session(Arc::clone(&source), builder)
            .map_err(|error| format!("the session must build: {error}"))?;

        Ok(Self {
            session,
            source,
            model: ModelState::new(threshold),
            coverage: Coverage::default(),
        })
    }

    /// Applies one operation and verifies every modelled session observation.
    fn apply(&mut self, operation: Op) -> Result<(), String> {
        match operation {
            Op::Append(batch) => self.append(batch, false)?,
            Op::AppendWithInvalidTail(batch) => self.append(batch, true)?,
            Op::ManualRefresh => self.manual_refresh()?,
            Op::FailingManualRefresh => self.failing_manual_refresh(),
            Op::FailingEmptyAppend => self.failing_empty_append()?,
        }
        self.verify_observables()
    }

    fn append(&mut self, batch: usize, with_invalid_tail: bool) -> Result<(), String> {
        let before = self.model;
        let available = SOURCE_LEN.saturating_sub(before.points);
        let valid_count = batch.min(available);
        let end = before.points.saturating_add(valid_count);
        let mut indices = (before.points..end).collect::<Vec<_>>();
        let requested = if with_invalid_tail {
            indices.push(SOURCE_LEN);
            valid_count.saturating_add(1)
        } else {
            valid_count
        };

        let point_count_before = self.session.point_count();
        let result = self.session.append(&indices);
        let observed_insertions = self
            .session
            .point_count()
            .saturating_sub(point_count_before);
        let transition = self.model.append(requested, valid_count, true);

        if observed_insertions != transition.inserted {
            return Err(format!(
                "append inserted {observed_insertions} points, expected {}",
                transition.inserted
            ));
        }
        self.verify_append_transition(before, transition, result.is_ok())?;
        self.coverage.observe_append(self.model, transition);
        Ok(())
    }

    fn verify_append_transition(
        &self,
        before: ModelState,
        transition: AppendTransition,
        observed_success: bool,
    ) -> Result<(), String> {
        if observed_success != transition.succeeded {
            return Err(format!(
                "append result was {observed_success}, model expected {} for {transition:?}",
                transition.succeeded
            ));
        }
        let prior_version = u64::try_from(before.automatic.saturating_add(before.manual))
            .map_err(|error| format!("invalid prior version: {error}"))?;
        let version = self.session.snapshot_version();
        if version > prior_version.saturating_add(1) {
            return Err("one append published more than one automatic refresh".to_owned());
        }
        let backlog = self
            .session
            .point_count()
            .saturating_sub(self.session.labels().len());
        if observed_success && before.threshold.is_some_and(|n| backlog >= n) {
            return Err("successful append left a due backlog unpublished".to_owned());
        }
        if !observed_success && version != prior_version {
            return Err("failed append changed the snapshot version".to_owned());
        }
        Ok(())
    }

    /// Applies a healthy explicit refresh to both production and model.
    fn manual_refresh(&mut self) -> Result<(), String> {
        let before = self.model;
        self.session
            .refresh()
            .map_err(|error| format!("healthy manual refresh failed: {error}"))?;
        self.model.refresh(true);
        self.coverage.manual_publication(before.backlog());
        Ok(())
    }

    /// Reads the result of an armed manual refresh as the model's environment.
    fn failing_manual_refresh(&mut self) {
        self.source.fail();
        let result = self.session.refresh();
        self.source.recover();
        let succeeded = result.is_ok();
        let backlog = self.model.backlog();
        self.model.refresh(succeeded);
        if succeeded {
            self.coverage.manual_publication(backlog);
        }
    }

    /// Models a possibly failing refresh from an empty append retry.
    fn failing_empty_append(&mut self) -> Result<(), String> {
        let before = self.model;
        self.source.fail();
        let result = self.session.append(&[]);
        self.source.recover();
        let transition = self.model.append(0, 0, result.is_ok());
        self.verify_append_transition(before, transition, result.is_ok())?;
        self.coverage.observe_append(self.model, transition);
        Ok(())
    }

    /// Checks the model, representation relation and inductive bound.
    fn verify_observables(&self) -> Result<(), String> {
        if self.session.point_count() != self.model.points {
            return Err(format!(
                "point count {}, expected {}",
                self.session.point_count(),
                self.model.points
            ));
        }
        let labels = self.session.labels();
        if labels.len() != self.model.published {
            return Err(format!(
                "published label length {}, expected {}",
                labels.len(),
                self.model.published
            ));
        }
        let expected_refresh_count = self.model.automatic.saturating_add(self.model.manual);
        let expected_version = u64::try_from(expected_refresh_count)
            .map_err(|error| format!("model version conversion failed: {error}"))?;
        if self.session.snapshot_version() != expected_version {
            return Err(format!(
                "snapshot version {}, expected {expected_version}",
                self.session.snapshot_version()
            ));
        }
        if self.model.published > self.model.points {
            return Err("published length exceeds inserted point count".to_owned());
        }
        if let Some(threshold) = self.model.threshold {
            let amortized = threshold.saturating_mul(self.model.automatic);
            if amortized > self.model.published {
                return Err(format!(
                    "amortization bound failed: {threshold} × {} > {}",
                    self.model.automatic, self.model.published
                ));
            }
        } else if self.model.automatic != 0 {
            return Err("manual policy recorded an automatic refresh".to_owned());
        }
        Ok(())
    }
}

/// Produces one operation using the threshold's accepted append range.
fn operation_strategy(threshold: Option<usize>) -> impl Strategy<Value = Op> {
    let max_batch = threshold.map_or(11, |count| count.saturating_mul(2).saturating_add(1));
    prop_oneof![
        (0usize..=max_batch).prop_map(Op::Append),
        (0usize..=max_batch).prop_map(Op::AppendWithInvalidTail),
        Just(Op::ManualRefresh),
        Just(Op::FailingManualRefresh),
        Just(Op::FailingEmptyAppend),
    ]
}

/// Generates a threshold and up to 24 operations with batches through `2N + 1`.
fn history_strategy() -> impl Strategy<Value = (Option<usize>, Vec<Op>)> {
    (0usize..=5).prop_flat_map(|selector| {
        let threshold = (selector != 0).then_some(selector);
        let operations = operation_strategy(threshold);
        (
            Just(threshold),
            prop::collection::vec(operations, 1..=MAX_OPERATIONS),
        )
    })
}

/// Executes a deterministic history used to guarantee all required classes.
fn coverage_witness(threshold: usize) -> Result<Coverage, TestCaseError> {
    let mut harness = Harness::new(Some(threshold)).map_err(TestCaseError::fail)?;
    for operation in [
        Op::Append(threshold.saturating_sub(1)),
        Op::Append(1),
        Op::Append(threshold.saturating_mul(2)),
        Op::AppendWithInvalidTail(threshold),
        Op::FailingEmptyAppend,
        Op::Append(0),
        Op::Append(threshold.saturating_sub(1)),
        Op::ManualRefresh,
    ] {
        harness.apply(operation).map_err(TestCaseError::fail)?;
    }
    Ok(harness.coverage)
}

/// Checks generated transitions against the real session and their integer oracle.
#[test]
fn count_triggered_refresh_matches_the_operation_model() -> TestCaseResult {
    let config = ProptestConfig {
        fork: false,
        source_file: Some(file!()),
        ..suite_proptest_config(CASES)
    };
    let capacity = usize::try_from(config.cases)
        .map_err(|error| TestCaseError::fail(format!("case count conversion failed: {error}")))?;
    let observed = RefCell::new(Vec::with_capacity(capacity));
    let mut runner = TestRunner::new(config);
    runner.run(&history_strategy(), |(threshold, operations)| {
        let mut harness = Harness::new(threshold).map_err(TestCaseError::fail)?;
        for operation in operations {
            harness.apply(operation).map_err(TestCaseError::fail)?;
        }
        observed.borrow_mut().push(harness.coverage);
        Ok(())
    })?;

    let mut coverage = Coverage::default();
    for threshold in 2..=5 {
        coverage.merge(coverage_witness(threshold)?);
    }
    let mut manual_harness = Harness::new(None).map_err(TestCaseError::fail)?;
    manual_harness
        .apply(Op::Append(6))
        .map_err(TestCaseError::fail)?;
    coverage.merge(manual_harness.coverage);
    for observed_case in observed.into_inner() {
        coverage.merge(observed_case);
    }
    coverage.require_all()
}
