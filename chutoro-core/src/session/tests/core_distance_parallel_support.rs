//! Fixtures and a serial oracle for the parallel session core-distance tests.
//!
//! The oracle deliberately restates the neighbour filtering and selection rule
//! instead of calling the production collector or selector. It searches the
//! same HNSW index serially, so a shared defect in the parallel path cannot
//! hide behind a shared reference implementation.
//!
//! Every fixture disables the distance cache by setting its TTL to zero. That
//! keeps each trial on the source for every query, which is what lets the
//! self-pair failure source fail exactly the selected searches.

use std::{collections::BTreeSet, error::Error, num::NonZeroUsize, sync::Arc, time::Duration};

use crate::{
    ChutoroBuilder, ChutoroError, ClusteringSession, DataSource, DataSourceError,
    DistanceCacheConfig, HnswError, HnswParams, Neighbour,
};

use super::common::session_test_source_with_len;
use crate::test_utils::NumericTestSource;
use crate::test_utils::self_failing_source::{SelfFailingConfig, SelfFailingSource};

use super::super::core_distance::effective_ef;

/// Point count used by the parallel session fixtures.
pub(super) const POINT_COUNT: usize = 12;

/// Number of points appended before the incremental trial's tail.
pub(super) const SEEDED_PREFIX: usize = 8;

/// Upper bound on waiting for the late failure in the ordering witness.
pub(super) const ORDERING_WAIT: Duration = Duration::from_secs(5);

/// A session paired with the handle to its backing source.
pub(super) type SessionAndSource<D> = (ClusteringSession<D>, Arc<D>);

/// Builds a session whose next incremental recompute has dirty tail points.
///
/// The seeded prefix is made clean first, so only the tail appended afterwards
/// is dirty when the trial starts. `recompute_core_distances` then searches the
/// tail and the existing points its arrival disturbs.
///
/// # Errors
///
/// Propagates HNSW parameter validation and any session construction, append,
/// or setup-recompute failure.
pub(super) fn build_incremental_fixture()
-> Result<SessionAndSource<NumericTestSource>, Box<dyn Error>> {
    let (mut session, source) = build_empty_session(3, 37)?;

    session.append(&(0..SEEDED_PREFIX).collect::<Vec<_>>())?;
    session.recompute_core_distances()?;
    session.append(&(SEEDED_PREFIX..POINT_COUNT).collect::<Vec<_>>())?;
    Ok((session, source))
}

/// Builds a session with every inserted point still dirty.
///
/// # Errors
///
/// Propagates HNSW parameter validation and any session construction or append
/// failure.
pub(super) fn build_full_fixture() -> Result<SessionAndSource<NumericTestSource>, Box<dyn Error>> {
    let (mut session, source) = build_empty_session(3, 41)?;

    session.append(&(0..POINT_COUNT).collect::<Vec<_>>())?;
    Ok((session, source))
}

/// Builds an empty session with a zero-TTL distance cache.
///
/// # Errors
///
/// Propagates HNSW parameter validation and any session construction failure.
fn build_empty_session(
    min_cluster_size: usize,
    seed: u64,
) -> Result<SessionAndSource<NumericTestSource>, Box<dyn Error>> {
    let source = Arc::new(session_test_source_with_len(POINT_COUNT));
    let session = ChutoroBuilder::new()
        .with_min_cluster_size(min_cluster_size)
        .with_hnsw_params(zero_ttl_params(seed)?)
        .build_session(Arc::clone(&source))?;
    Ok((session, source))
}

/// The failing queries and starting state for a self-pair session fixture.
pub(super) struct SelfFailingScenario {
    /// Query indices whose self-pair must fail once failures are enabled.
    pub(super) failing: Vec<usize>,
    /// Query that waits for [`Self::late_failure`] before rejecting itself.
    pub(super) early_failure: usize,
    /// Query whose rejection the early failure waits to observe.
    pub(super) late_failure: usize,
    /// Prefix to append and fully recompute before the dirty tail is appended.
    pub(super) seeded_prefix: Option<usize>,
}

/// Builds a session backed by a source that can reject selected self-pairs.
///
/// With `seeded_prefix` set, that prefix is appended and recomputed before the
/// remaining points are appended, so the trial sees a clean prefix and dirty
/// tail. With `None`, every point is appended and left dirty.
///
/// Failures stay disabled until the fixture is ready, so index construction
/// and setup recomputation see a healthy source.
///
/// # Errors
///
/// Propagates HNSW parameter validation and any session construction, append,
/// or setup-recompute failure.
pub(super) fn build_self_failing_fixture(
    threads: usize,
    scenario: SelfFailingScenario,
) -> Result<SessionAndSource<SelfFailingSource>, Box<dyn Error>> {
    let inner = session_test_source_with_len(POINT_COUNT);
    let ordering_wait = (threads > 1).then_some(ORDERING_WAIT);
    let source = Arc::new(SelfFailingSource::new(
        inner,
        SelfFailingConfig {
            failing: scenario.failing,
            early_failure: scenario.early_failure,
            late_failure: scenario.late_failure,
            ordering_wait,
        },
    ));
    let mut session = ChutoroBuilder::new()
        .with_min_cluster_size(2)
        .with_hnsw_params(zero_ttl_params(43)?)
        .build_session(Arc::clone(&source))?;

    match scenario.seeded_prefix {
        Some(prefix_end) => {
            session.append(&(0..prefix_end).collect::<Vec<_>>())?;
            session.recompute_core_distances()?;
            session.append(&(prefix_end..POINT_COUNT).collect::<Vec<_>>())?;
        }
        None => session.append(&(0..POINT_COUNT).collect::<Vec<_>>())?,
    }
    source.enable_failures();
    Ok((session, source))
}

/// Serial observation of the next incremental recompute.
pub(super) struct IncrementalOracle {
    /// Per-point core-distance reads after the oracle applies its updates.
    pub(super) observation: Vec<Option<f32>>,
    /// Existing points the oracle recomputed because a new point named them.
    pub(super) existing_targets: Vec<usize>,
}

/// Computes the incremental recompute serially on a shared session state.
///
/// # Errors
///
/// Propagates any HNSW search failure. The fixture only calls this with a
/// healthy source.
pub(super) fn serial_incremental_oracle<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
) -> Result<IncrementalOracle, HnswError> {
    let ef = production_search_width(session);
    let min_cluster_size = session.config().min_cluster_size();
    let new_indices = dirty_indices(session);
    let new_neighbours = search_each(session, &new_indices, ef)?;

    let new_set = new_indices.iter().copied().collect::<BTreeSet<_>>();
    let existing_targets = new_neighbours
        .iter()
        .flat_map(|neighbours| neighbours.iter().map(|neighbour| neighbour.id))
        .filter(|index| !new_set.contains(index))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();

    let mut cores = session.core_distances.clone();
    let mut dirty = session.dirty_core_distances.clone();
    for (&point, neighbours) in new_indices.iter().zip(&new_neighbours) {
        apply_oracle_update(
            &mut cores,
            &mut dirty,
            point,
            reference_core(neighbours, min_cluster_size),
        );
    }
    for &point in &existing_targets {
        let neighbours = search_non_self(session, point, ef)?;
        apply_oracle_update(
            &mut cores,
            &mut dirty,
            point,
            reference_core(&neighbours, min_cluster_size),
        );
    }

    let observation = (0..session.point_count())
        .map(|point| observed_cell(&cores, &dirty, point))
        .collect();
    Ok(IncrementalOracle {
        observation,
        existing_targets,
    })
}

/// Returns the public `core_distance` read for every inserted point.
#[must_use]
pub(super) fn observed_cell_values<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
) -> Vec<Option<f32>> {
    (0..session.point_count())
        .map(|point| session.core_distance(point))
        .collect()
}

/// Panics unless every inserted point has a fresh finite core distance.
pub(super) fn assert_all_core_distances_fresh<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
) {
    for point in 0..session.point_count() {
        assert!(
            session.core_distance(point).is_some(),
            "point {point} must have a fresh finite core distance"
        );
    }
}

/// Panics unless every point in `start..end` is marked dirty.
///
/// The public [`ClusteringSession::core_distance`] accessor also hides a clean
/// cell whose stored value is non-finite, so a regression that clears a dirty
/// flag without writing a value would still read as `None`. This helper checks
/// the state the next incremental pass actually consults.
pub(super) fn assert_dirty_range<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    start: usize,
    end: usize,
) {
    for point in start..end {
        let is_dirty = session
            .dirty_core_distances
            .get(point)
            .copied()
            .unwrap_or(false);
        assert!(is_dirty, "point {point} must remain dirty");
    }
}

/// Returns the index carried by a data-source error, if it has one.
#[must_use]
pub(super) fn data_source_error_index(error: &ChutoroError) -> Option<usize> {
    match error {
        ChutoroError::DataSource {
            error: DataSourceError::OutOfBounds { index },
            ..
        } => Some(*index),
        _ => None,
    }
}

/// Collects `start..end` as a set for served-query comparisons.
#[must_use]
pub(super) fn points_in(start: usize, end: usize) -> BTreeSet<usize> {
    (start..end).collect()
}

/// Builds HNSW parameters whose distance cache expires every entry at once.
///
/// # Errors
///
/// Returns an error when the HNSW parameters are invalid.
fn zero_ttl_params(seed: u64) -> Result<HnswParams, Box<dyn Error>> {
    let cache_entries = NonZeroUsize::new(1).ok_or("cache size must be non-zero")?;
    Ok(HnswParams::new(4, 16)?
        .with_rng_seed(seed)
        .with_distance_cache_config(
            DistanceCacheConfig::new(cache_entries).with_ttl(Some(Duration::ZERO)),
        ))
}

/// Returns the search width the production session would request.
fn production_search_width<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
) -> NonZeroUsize {
    let point_count = NonZeroUsize::new(session.point_count()).unwrap_or(NonZeroUsize::MIN);
    let ef_construction = NonZeroUsize::new(session.config().hnsw_params().ef_construction())
        .unwrap_or(NonZeroUsize::MIN);
    effective_ef(
        session.config().min_cluster_size(),
        ef_construction,
        point_count,
    )
}

/// Returns the dirty indices in ascending order, as the production pass does.
fn dirty_indices<D: DataSource + Send + Sync>(session: &ClusteringSession<D>) -> Vec<usize> {
    session
        .dirty_core_distances
        .iter()
        .enumerate()
        .filter_map(|(index, is_dirty)| is_dirty.then_some(index))
        .collect()
}

/// Searches every listed point serially with the production search width.
fn search_each<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    points: &[usize],
    ef: NonZeroUsize,
) -> Result<Vec<Vec<Neighbour>>, HnswError> {
    points
        .iter()
        .map(|&point| search_non_self(session, point, ef))
        .collect()
}

/// Searches one point serially and drops its self-hit.
fn search_non_self<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    point: usize,
    ef: NonZeroUsize,
) -> Result<Vec<Neighbour>, HnswError> {
    let neighbours = session.index.search(session.source.as_ref(), point, ef)?;
    Ok(neighbours
        .into_iter()
        .filter(|neighbour| neighbour.id != point)
        .collect())
}

/// Applies one oracle update without calling the production writer.
fn apply_oracle_update(cores: &mut [f32], dirty: &mut [bool], point: usize, core: f32) {
    if let Some(core_distance) = cores.get_mut(point) {
        *core_distance = core;
    }
    if let Some(is_dirty) = dirty.get_mut(point) {
        *is_dirty = false;
    }
}

/// Reads one cell the way [`ClusteringSession::core_distance`] reads it.
fn observed_cell(cores: &[f32], dirty: &[bool], point: usize) -> Option<f32> {
    if dirty.get(point).copied().unwrap_or(true) {
        return None;
    }
    cores
        .get(point)
        .copied()
        .filter(|distance| distance.is_finite())
}

/// Restates the `m`-th-neighbour selection rule independently.
fn reference_core(neighbours: &[Neighbour], min_cluster_size: NonZeroUsize) -> f32 {
    if neighbours.len() >= min_cluster_size.get() {
        neighbours
            .get(min_cluster_size.get().saturating_sub(1))
            .map_or(0.0, |neighbour| neighbour.distance)
    } else {
        neighbours
            .last()
            .map_or(0.0, |neighbour| neighbour.distance)
    }
}
