//! Behavioural acceptance tests for reading clustering-session snapshots.
//!
//! These tests use the [`rstest-bdd`] framework driven by the Gherkin feature
//! file at `chutoro-core/tests/features/session_snapshot.feature`. They sit
//! above the unit-test layer: each scenario exercises
//! [`ClusteringSession::snapshot_reader`] and the published snapshot through
//! the public API, asserting observable versions, label counts, and published
//! allocations without access to internal fields.
//!
//! [`ClusteringSession::snapshot_reader`]:
//!     chutoro_core::ClusteringSession::snapshot_reader

use std::{num::ParseIntError, sync::Arc, time::Duration};

use rstest::fixture;
use rstest_bdd::StepResult;
use rstest_bdd_macros::scenario;

use chutoro_core::{
    ChutoroBuilder, ChutoroError, ClusteringSession, ClusteringSnapshot, DistanceCacheConfig,
    HnswError, HnswParams, SnapshotReader,
};

#[path = "session_snapshot_bdd/source.rs"]
mod source;
#[path = "session_snapshot_bdd/steps.rs"]
mod steps;

use source::SnapshotSource;

/// Distinguishes the ways a snapshot scenario step can fail.
#[derive(Debug)]
enum BddStepError {
    /// A source-index list could not be parsed.
    Parse(ParseIntError),
    /// A session operation failed unexpectedly.
    Session(ChutoroError),
    /// An HNSW parameter could not be constructed.
    Hnsw(HnswError),
    /// A scenario referenced state an earlier step did not create.
    Missing(&'static str),
    /// An observed value differed from the scenario's expectation.
    Mismatch {
        /// Which observation disagreed.
        context: &'static str,
        /// The value the session actually produced.
        observed: String,
        /// The value the scenario asked for.
        expected: String,
    },
    /// A spawned reader thread panicked instead of reporting a snapshot.
    ReaderThread,
}

impl std::fmt::Display for BddStepError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse(error) => write!(formatter, "invalid BDD index list: {error}"),
            Self::Session(error) => write!(formatter, "session operation failed: {error}"),
            Self::Hnsw(error) => write!(formatter, "HNSW parameters are invalid: {error}"),
            Self::Missing(what) => write!(formatter, "scenario state is missing {what}"),
            Self::Mismatch {
                context,
                observed,
                expected,
            } => write!(
                formatter,
                "{context}: observed {observed}, expected {expected}"
            ),
            Self::ReaderThread => write!(formatter, "the reader thread panicked"),
        }
    }
}

impl std::error::Error for BddStepError {}

impl From<ParseIntError> for BddStepError {
    fn from(error: ParseIntError) -> Self {
        Self::Parse(error)
    }
}

impl From<ChutoroError> for BddStepError {
    fn from(error: ChutoroError) -> Self {
        Self::Session(error)
    }
}

impl From<HnswError> for BddStepError {
    fn from(error: HnswError) -> Self {
        Self::Hnsw(error)
    }
}

/// Compares an observed value with the scenario's expectation.
fn expect_eq<T: PartialEq + std::fmt::Debug>(
    context: &'static str,
    observed: &T,
    expected: &T,
) -> StepResult<(), BddStepError> {
    if observed == expected {
        Ok(())
    } else {
        Err(BddStepError::Mismatch {
            context,
            observed: format!("{observed:?}"),
            expected: format!("{expected:?}"),
        })
    }
}

/// Checks that two label vectors share one published allocation.
fn expect_same_allocation(
    left: &Arc<Vec<usize>>,
    right: &Arc<Vec<usize>>,
) -> StepResult<(), BddStepError> {
    if Arc::ptr_eq(left, right) {
        Ok(())
    } else {
        Err(BddStepError::Mismatch {
            context: "the reader and the session must return one published allocation",
            observed: "two different allocations".to_owned(),
            expected: "one shared allocation".to_owned(),
        })
    }
}

/// Observable state one snapshot scenario manipulates.
struct SnapshotWorld {
    /// Session under test; `None` after the scenario drops it.
    session: Option<ClusteringSession<SnapshotSource>>,
    /// Failure-injecting source shared with the session.
    source: Option<Arc<SnapshotSource>>,
    /// The scenario's primary reader handle.
    reader: Option<SnapshotReader>,
    /// Cloned or independently created reader handles.
    extra_readers: Vec<SnapshotReader>,
    /// Snapshot retained by the "holds its current snapshot" step.
    held: Option<Arc<ClusteringSnapshot>>,
    /// Values a reader thread observed, captured by the scenario.
    thread_observation: Option<(u64, usize)>,
    /// Error from the most recent fallible session operation.
    last_error: Option<ChutoroError>,
}

impl SnapshotWorld {
    /// Returns the live session or reports that the scenario dropped it.
    fn session_ref(&self) -> StepResult<&ClusteringSession<SnapshotSource>, BddStepError> {
        self.session
            .as_ref()
            .ok_or(BddStepError::Missing("a session"))
    }

    /// Returns the live session mutably or reports that the scenario dropped
    /// it.
    fn session_mut(&mut self) -> StepResult<&mut ClusteringSession<SnapshotSource>, BddStepError> {
        self.session
            .as_mut()
            .ok_or(BddStepError::Missing("a session"))
    }

    /// Returns the primary reader handle or reports that none was created.
    fn reader(&self) -> StepResult<&SnapshotReader, BddStepError> {
        self.reader
            .as_ref()
            .ok_or(BddStepError::Missing("a reader"))
    }

    /// Reports every reader's snapshot and checks the expected pair.
    fn expect_all_readers(&self, version: u64, label_count: usize) -> StepResult<(), BddStepError> {
        let snapshot = self.reader()?.snapshot();
        expect_eq("primary reader version", &snapshot.version(), &version)?;
        expect_eq(
            "primary reader label count",
            &snapshot.label_slice().len(),
            &label_count,
        )?;
        for (index, reader) in self.extra_readers.iter().enumerate() {
            let cloned_snapshot = reader.snapshot();
            expect_eq(
                "cloned reader version",
                &cloned_snapshot.version(),
                &version,
            )
            .map_err(|error| annotate_reader(index, error))?;
            expect_eq(
                "cloned reader label count",
                &cloned_snapshot.label_slice().len(),
                &label_count,
            )
            .map_err(|error| annotate_reader(index, error))?;
        }
        Ok(())
    }
}

/// Adds the failing reader's index to a mismatch report.
fn annotate_reader(index: usize, error: BddStepError) -> BddStepError {
    match error {
        BddStepError::Mismatch {
            context,
            observed,
            expected,
        } => BddStepError::Mismatch {
            context,
            observed: format!("reader {index}: {observed}"),
            expected,
        },
        other => other,
    }
}

/// Builds a world over a real failure-injecting source.
fn build_source_world(
    source: SnapshotSource,
    min_cluster_size: usize,
) -> StepResult<SnapshotWorld, BddStepError> {
    let shared_source = Arc::new(source);
    let session = ChutoroBuilder::new()
        .with_min_cluster_size(min_cluster_size)
        .build_session(Arc::clone(&shared_source))?;
    Ok(SnapshotWorld {
        session: Some(session),
        source: Some(shared_source),
        reader: None,
        extra_readers: Vec::new(),
        held: None,
        thread_observation: None,
        last_error: None,
    })
}

/// Builds a world over `len` zero-based scalar points.
fn build_world(len: usize, min_cluster_size: usize) -> StepResult<SnapshotWorld, BddStepError> {
    let values = (0..len)
        .map(|value| u16::try_from(value).map_or(f32::MAX, f32::from))
        .collect();
    build_source_world(SnapshotSource::new(values), min_cluster_size)
}

/// Builds a session whose HNSW cache cannot hide an injected source failure.
///
/// The distance cache is reduced to one entry with a zero time-to-live, the
/// same configuration the refresh error unit suite uses, so the refresh really
/// queries the failing source instead of answering from cached distances.
fn build_failable_session() -> StepResult<SnapshotWorld, BddStepError> {
    let cache_entries =
        std::num::NonZeroUsize::new(1).ok_or(BddStepError::Missing("a non-zero cache size"))?;
    let hnsw_params = HnswParams::new(2, 4)?.with_distance_cache_config(
        DistanceCacheConfig::new(cache_entries).with_ttl(Some(Duration::ZERO)),
    );
    let source = Arc::new(SnapshotSource::new(vec![0.0, 1.0, 2.0]));
    let session = ChutoroBuilder::new()
        .with_min_cluster_size(1)
        .with_hnsw_params(hnsw_params)
        .build_session(Arc::clone(&source))?;
    Ok(SnapshotWorld {
        session: Some(session),
        source: Some(source),
        reader: None,
        extra_readers: Vec::new(),
        held: None,
        thread_observation: None,
        last_error: None,
    })
}

#[fixture]
fn world() -> StepResult<SnapshotWorld, BddStepError> {
    build_world(3, 1)
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A reader created before any refresh sees the empty snapshot"
)]
fn reader_created_before_any_refresh(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A reader observes a refresh published after it was created"
)]
fn reader_observes_a_later_refresh(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A reader created after a refresh sees the latest snapshot"
)]
fn reader_created_after_a_refresh(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "Refreshing an empty session publishes an empty snapshot"
)]
fn refreshing_an_empty_session(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "Appending without refreshing does not change the snapshot"
)]
fn appending_without_refreshing(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A held snapshot is unchanged by a later refresh"
)]
fn held_snapshot_survives_a_refresh(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "Cloned and independent readers see the same publication"
)]
fn cloned_readers_see_the_same_publication(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A reader on another thread sees the published snapshot"
)]
fn a_reader_on_another_thread(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A failed refresh leaves the reader's snapshot unchanged"
)]
fn failed_refresh_keeps_the_reader_snapshot(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_snapshot.feature",
    name = "A reader outlives its session"
)]
fn a_reader_outlives_its_session(
    _world: StepResult<SnapshotWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}
