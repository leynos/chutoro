//! Model-based property test for snapshot publication.
//!
//! A generated history interleaves writer operations (`append`, `refresh`,
//! failed refresh) with reader operations (create, clone, load, hold) over a
//! real [`ClusteringSession`]. A small oracle that knows only how many points
//! were appended and how many refreshes succeeded predicts every observable
//! value, so the test does not mirror the publication implementation.
//!
//! The suite runs an explicit [`TestRunner`] with `fork: false` because it
//! collects coverage classes across cases; a forked run would return only each
//! case's verdict and the aggregate assertions would see nothing.

use std::{cell::RefCell, sync::Arc};

use proptest::prelude::*;
use proptest::test_runner::{Config as ProptestConfig, TestCaseError, TestCaseResult, TestRunner};

use super::failable_source::{FailableSource, FailureMode};
use crate::test_utils::suite_proptest_config;
use crate::{ChutoroBuilder, ClusteringSession, ClusteringSnapshot, SnapshotReader};

mod coverage;

use coverage::{Coverage, classify};

/// Number of points the generated source serves.
const SOURCE_LEN: usize = 10;
/// Largest append batch one operation may request.
const MAX_APPEND_BATCH: usize = 3;
/// Shortest generated operation history.
const MIN_OPERATIONS: usize = 1;
/// Longest generated operation history.
const MAX_OPERATIONS: usize = 24;
/// Cases the suite runs; the coverage assertion requires all of them.
const CASES: u32 = 64;

/// One session operation in a generated history.
#[derive(Clone, Copy, Debug)]
enum Op {
    /// Appends the next `0..=3` contiguous source indices, capped at the
    /// source length.
    AppendNext(usize),
    /// Refreshes while the source is healthy.
    Refresh,
    /// Injects a source failure, refreshes, then recovers.
    FailingRefresh,
    /// Creates another reader handle.
    NewReader,
    /// Clones the reader selected by `index % readers.len()`.
    CloneReader(usize),
    /// Loads through the reader selected by `index % readers.len()`.
    Load(usize),
    /// Retains a snapshot loaded through the selected reader.
    HoldSnapshot(usize),
    /// Reads through the session's own accessors.
    SessionRead,
}

/// Returns the strategy for one generated operation.
fn operation_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        (0usize..=MAX_APPEND_BATCH).prop_map(Op::AppendNext),
        Just(Op::Refresh),
        Just(Op::FailingRefresh),
        Just(Op::NewReader),
        any::<usize>().prop_map(Op::CloneReader),
        any::<usize>().prop_map(Op::Load),
        any::<usize>().prop_map(Op::HoldSnapshot),
        Just(Op::SessionRead),
    ]
}

/// Returns the strategy for a complete generated history.
fn history_strategy() -> impl Strategy<Value = Vec<Op>> {
    prop::collection::vec(operation_strategy(), MIN_OPERATIONS..=MAX_OPERATIONS)
}

/// A retained snapshot together with the values it published.
struct HeldSnapshot {
    /// The retained handle.
    snapshot: Arc<ClusteringSnapshot>,
    /// The version read when the snapshot was retained.
    version: u64,
    /// The labels read when the snapshot was retained.
    labels: Vec<usize>,
}

/// The modelled system: a real session plus a minimal expected-state oracle.
struct ModelHarness {
    /// The session under test.
    session: ClusteringSession<FailableSource>,
    /// Failure-injecting source shared with the session.
    source: Arc<FailableSource>,
    /// Reader handles created by the history.
    readers: Vec<SnapshotReader>,
    /// Snapshots retained by `HoldSnapshot`.
    held: Vec<HeldSnapshot>,
    /// Points appended so far, which is also the next source index.
    appended: usize,
    /// Successful refreshes so far, which is the expected version.
    successful_refreshes: u64,
    /// Label length published by the latest successful refresh.
    published_len: usize,
    /// Whether any `FailingRefresh` returned an error.
    saw_failing_refresh_error: bool,
}

impl ModelHarness {
    /// Builds a session over a ten-point failable source.
    fn new(min_cluster_size: usize) -> Result<Self, String> {
        let values = (0..SOURCE_LEN)
            .map(|value| u16::try_from(value).map_or(f32::MAX, f32::from))
            .collect();
        let source = Arc::new(FailableSource::with_values(values, FailureMode::DataSource));
        let session = ChutoroBuilder::new()
            .with_min_cluster_size(min_cluster_size)
            .build_session(Arc::clone(&source))
            .map_err(|error| format!("the session must build: {error}"))?;
        Ok(Self {
            session,
            source,
            readers: Vec::new(),
            held: Vec::new(),
            appended: 0,
            successful_refreshes: 0,
            published_len: 0,
            saw_failing_refresh_error: false,
        })
    }

    /// Applies one operation and re-checks every retained snapshot.
    fn apply(&mut self, op: Op) -> Result<(), String> {
        match op {
            Op::AppendNext(batch) => self.append_next(batch)?,
            Op::Refresh => self.refresh()?,
            Op::FailingRefresh => self.failing_refresh()?,
            Op::NewReader => self.readers.push(self.session.snapshot_reader()),
            Op::CloneReader(index) => self.clone_reader(index),
            Op::Load(index) => self.load(index)?,
            Op::HoldSnapshot(index) => self.hold(index)?,
            Op::SessionRead => self.session_read()?,
        }
        self.verify_held()
    }

    /// Appends the next contiguous source indices, capped at the source
    /// length.
    fn append_next(&mut self, batch: usize) -> Result<(), String> {
        let end = self.appended.saturating_add(batch).min(SOURCE_LEN);
        let indices: Vec<usize> = (self.appended..end).collect();
        self.session
            .append(&indices)
            .map_err(|error| format!("appending {indices:?} must succeed: {error}"))?;
        self.appended = end;
        Ok(())
    }

    /// Refreshes a healthy session and advances the oracle.
    fn refresh(&mut self) -> Result<(), String> {
        self.session
            .refresh()
            .map_err(|error| format!("a healthy refresh must succeed: {error}"))?;
        self.record_publication();
        Ok(())
    }

    /// Attempts one refresh with the source failing, accepting either outcome.
    fn failing_refresh(&mut self) -> Result<(), String> {
        // The observer reader makes a shared-cell-only publication on the
        // failure path visible; the session-side check alone could miss it.
        let observer = self.session.snapshot_reader();
        let before = self.session.snapshot();
        let reader_before = observer.snapshot();
        self.source.fail();
        let result = self.session.refresh();
        self.source.recover();
        if let Ok(()) = result {
            self.record_publication();
            Ok(())
        } else {
            self.saw_failing_refresh_error = true;
            self.verify_publication_unchanged(&before)?;
            let reader_after = observer.snapshot();
            if Arc::ptr_eq(&reader_before, &reader_after) {
                Ok(())
            } else {
                Err("a failed refresh replaced the reader's published snapshot".to_owned())
            }
        }
    }

    /// Records one successful publication in the oracle.
    fn record_publication(&mut self) {
        self.successful_refreshes = self.successful_refreshes.saturating_add(1);
        self.published_len = self.appended;
    }

    /// Checks that a failed refresh left the published value untouched.
    fn verify_publication_unchanged(&self, before: &Arc<ClusteringSnapshot>) -> Result<(), String> {
        let after = self.session.snapshot();
        if !Arc::ptr_eq(before, &after) {
            return Err("a failed refresh replaced the published snapshot".to_owned());
        }
        if after.version() != self.successful_refreshes
            || after.label_slice().len() != self.published_len
        {
            return Err("a failed refresh changed the published snapshot".to_owned());
        }
        Ok(())
    }

    /// Clones the selected reader, if any.
    fn clone_reader(&mut self, index: usize) {
        let cloned = self.select_reader(index).cloned();
        if let Some(reader) = cloned {
            self.readers.push(reader);
        }
    }

    /// Loads through the selected reader and checks the oracle.
    fn load(&mut self, index: usize) -> Result<(), String> {
        let Some(reader) = self.select_reader(index) else {
            return Ok(());
        };
        let snapshot = reader.snapshot();
        self.check_snapshot(&snapshot)?;
        let version = reader.snapshot_version();
        if version == snapshot.version() {
            Ok(())
        } else {
            Err(format!(
                "reader version {version} disagrees with its snapshot version {}",
                snapshot.version()
            ))
        }
    }

    /// Retains the selected reader's snapshot.
    fn hold(&mut self, index: usize) -> Result<(), String> {
        let Some(reader) = self.select_reader(index) else {
            return Ok(());
        };
        let snapshot = reader.snapshot();
        self.check_snapshot(&snapshot)?;
        let held = HeldSnapshot {
            version: snapshot.version(),
            labels: snapshot.label_slice().to_vec(),
            snapshot,
        };
        self.held.push(held);
        Ok(())
    }

    /// Checks that the session's own accessors agree with a reader load.
    fn session_read(&self) -> Result<(), String> {
        let reader_snapshot = self.session.snapshot_reader().snapshot();
        let session_snapshot = self.session.snapshot();
        if !Arc::ptr_eq(&reader_snapshot, &session_snapshot) {
            return Err(
                "session.snapshot() must be the same allocation as a reader load".to_owned(),
            );
        }
        if !Arc::ptr_eq(&reader_snapshot.labels(), &self.session.labels()) {
            return Err("session.labels() must share the reader snapshot's allocation".to_owned());
        }
        self.check_snapshot(&session_snapshot)
    }

    /// Checks one snapshot against the oracle.
    fn check_snapshot(&self, snapshot: &ClusteringSnapshot) -> Result<(), String> {
        if snapshot.version() != self.successful_refreshes {
            return Err(format!(
                "snapshot version {} disagrees with {} successful refreshes",
                snapshot.version(),
                self.successful_refreshes
            ));
        }
        if snapshot.label_slice().len() != self.published_len {
            return Err(format!(
                "snapshot labelled {} points, expected {}",
                snapshot.label_slice().len(),
                self.published_len
            ));
        }
        Ok(())
    }

    /// Checks that every retained snapshot still matches its retained values.
    fn verify_held(&self) -> Result<(), String> {
        for (index, held) in self.held.iter().enumerate() {
            if held.snapshot.version() != held.version
                || held.snapshot.label_slice() != held.labels.as_slice()
            {
                return Err(format!(
                    "retained snapshot {index} changed after it was published"
                ));
            }
        }
        Ok(())
    }

    /// Selects a reader by `index % readers.len()` without dividing by zero.
    fn select_reader(&self, index: usize) -> Option<&SnapshotReader> {
        let slot = index.checked_rem(self.readers.len())?;
        self.readers.get(slot)
    }
}

/// Runs one generated history and returns its coverage classes.
fn run_history(min_cluster_size: usize, ops: &[Op]) -> Result<(Coverage, bool), TestCaseError> {
    let mut harness = ModelHarness::new(min_cluster_size).map_err(TestCaseError::fail)?;
    for op in ops {
        harness.apply(*op).map_err(TestCaseError::fail)?;
    }
    Ok((classify(ops), harness.saw_failing_refresh_error))
}

#[test]
fn reader_tracks_publications() -> TestCaseResult {
    let config = ProptestConfig {
        fork: false,
        source_file: Some(file!()),
        ..suite_proptest_config(CASES)
    };
    let cases = config.cases as usize;
    let observed = RefCell::new(Vec::with_capacity(cases));
    let mut runner = TestRunner::new(config);

    runner.run(&(1usize..=3, history_strategy()), |(min, ops)| {
        let (coverage, saw_error) = run_history(min, &ops)?;
        observed.borrow_mut().push((coverage, saw_error));
        Ok(())
    })?;

    // The runner enforces the configured number of new successes; saved
    // counterexample replays add observations without counting against it, so
    // an exact count would reject a healthy run after a fix.
    let collected = observed.into_inner();

    let mut coverage = Coverage::default();
    let mut saw_failing_refresh_error = false;
    for (case, failed) in &collected {
        coverage.reader_before_two_refreshes |= case.reader_before_two_refreshes;
        coverage.snapshot_held_across_refresh |= case.snapshot_held_across_refresh;
        coverage.cloned_reader_observes_later_refresh |= case.cloned_reader_observes_later_refresh;
        saw_failing_refresh_error |= *failed;
    }

    require_coverage(
        coverage.reader_before_two_refreshes,
        "a reader before two refreshes",
    )?;
    require_coverage(
        coverage.snapshot_held_across_refresh,
        "a snapshot held across a refresh",
    )?;
    require_coverage(
        coverage.cloned_reader_observes_later_refresh,
        "a cloned reader observing a later refresh",
    )?;
    require_coverage(
        saw_failing_refresh_error,
        "a failing refresh that returned an error",
    )
}

/// Fails the suite when a required coverage class never appeared.
fn require_coverage(present: bool, class: &str) -> TestCaseResult {
    if present {
        Ok(())
    } else {
        Err(TestCaseError::fail(format!(
            "the generated histories never produced {class}"
        )))
    }
}
