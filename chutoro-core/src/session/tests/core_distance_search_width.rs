//! Estimates beyond the session's HNSW search width.
//!
//! A session recomputes core distances with a narrow HNSW search. Once the
//! population outgrows that width the search is approximate, so a stored
//! estimate bounds the exact order statistic rather than equalling it. This
//! module replays appends in shuffled batches, pairs each estimate with a
//! brute-force oracle over the appended points, and snapshots base-layer links
//! so that trimming can be observed.
//!
//! Arrival order matters. In a sweep over sizes and seeds, sequential batches
//! never evicted an old link, because each newcomer lands beyond its neighbours
//! and trimming drops the newcomer instead. A seeded shuffle places newcomers
//! between existing neighbours, which does evict old links and so exercises
//! the approximate case.

use std::{num::NonZeroUsize, sync::Arc};

use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};
use rstest::rstest;

use super::common::{make_session, session_builder};
use crate::{
    ChutoroBuilder, ChutoroError, ClusteringSession, DataSource, HnswParams,
    session::core_distance::effective_ef, test_utils::with_rayon_pool,
};

/// Seed shared by the HNSW graph and the arrival shuffle in these scenarios.
pub(super) const SEARCH_WIDTH_SEED: u64 = 19;

/// Returns a seeded permutation of `0..len`, so batches arrive out of order.
fn shuffled_insertion_order(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut SmallRng::seed_from_u64(seed));
    order
}

/// Counts links lost from base-layer lists that were already at `limit`.
///
/// A full list losing a neighbour is the trimming signature: an insertion
/// added a candidate, trimming kept the `limit` nearest, and an old link fell
/// out. Lists below `limit` are never trimmed, so they are not counted. This
/// is evidence of trimming rather than proof, because reconciliation can also
/// drop a link.
///
/// # Examples
///
/// ```ignore
/// // A full list of length 2 that loses link 1 counts once.
/// assert_eq!(count_evicted_from_full_lists(&[vec![1, 2]], &[vec![2]], 2), 1);
/// ```
pub(super) fn count_evicted_from_full_lists(
    before: &[Vec<usize>],
    after: &[Vec<usize>],
    limit: usize,
) -> usize {
    before
        .iter()
        .zip(after)
        .filter(|(old, _)| old.len() == limit)
        .map(|(old, new)| old.iter().filter(|link| !new.contains(link)).count())
        .sum()
}

/// One appended point's stored estimate beside its brute-force reference.
#[derive(Clone, Copy, Debug)]
pub(super) struct PointObservation {
    /// Point whose core distance was read.
    point: usize,
    /// Stored core distance, or `None` when the point has no estimate.
    estimate: Option<f32>,
    /// Brute-force rank-th distance over the appended points, if it exists.
    exact: Option<f32>,
    /// Non-self neighbours that the search returned for this point.
    search_depth: usize,
}

/// Session state captured after one batch of a replay.
#[derive(Debug)]
pub(super) struct BatchSnapshot {
    /// Selection rank, equal to the session's `min_cluster_size`.
    rank: usize,
    /// Effective HNSW search width used for this batch's estimates.
    search_width: usize,
    /// One observation per appended point.
    observations: Vec<PointObservation>,
    /// Base-layer neighbour lists indexed by point identifier.
    links: Vec<Vec<usize>>,
}

impl BatchSnapshot {
    /// Returns the number of points appended when this snapshot was taken.
    pub(super) const fn point_count(&self) -> usize {
        self.observations.len()
    }

    /// Returns the effective HNSW search width used for this batch.
    pub(super) const fn search_width(&self) -> usize {
        self.search_width
    }

    /// Returns the base-layer neighbour lists indexed by point identifier.
    pub(super) fn links(&self) -> &[Vec<usize>] {
        &self.links
    }

    /// Returns `true` when every point's search returned at least `rank`
    /// non-self neighbours, so no estimate used the fallback rule.
    pub(super) fn all_searches_reached_rank(&self) -> bool {
        let rank = self.rank;
        self.observations
            .iter()
            .all(|observation| observation.search_depth >= rank)
    }

    /// Asserts that every estimate is populated and finite, and that every
    /// estimate whose search reached `rank` is at least its exact statistic.
    ///
    /// Searches short of `rank` fall back to the farthest neighbour found,
    /// which can sit below the exact statistic, so the bound is claimed only
    /// where the search reached `rank`. That claim does not depend on the
    /// schedule: a search result is a subset of the other appended points, and
    /// the rank-th distance of a subset cannot undercut the rank-th distance of
    /// the whole.
    pub(super) fn assert_estimates_bound_exact(&self) {
        let rank = self.rank;
        for observation in &self.observations {
            let point = observation.point;
            let estimate = observation
                .estimate
                .expect("appended point must have a core distance");
            assert!(
                estimate.is_finite(),
                "point {point} estimate {estimate} must be finite"
            );
            let reached_rank = observation.search_depth >= rank;
            let Some(exact) = observation.exact.filter(|_| reached_rank) else {
                continue;
            };
            assert!(
                estimate >= exact,
                "point {point} estimate {estimate} fell below exact order statistic {exact}"
            );
        }
    }
}

/// Appends `order` in batches of `batch_size`, recomputing every core distance
/// after each batch and snapshotting the session afterwards.
///
/// # Errors
///
/// Propagates append, recompute, search, and distance failures from the
/// session or its data source.
fn replay_batches<D: DataSource + Send + Sync>(
    session: &mut ClusteringSession<D>,
    order: &[usize],
    batch_size: usize,
) -> crate::Result<Vec<BatchSnapshot>> {
    let mut appended = Vec::with_capacity(order.len());
    order
        .chunks(batch_size)
        .map(|batch| {
            session.append(batch)?;
            session.recompute_core_distances_full()?;
            appended.extend_from_slice(batch);
            observe_batch(session, &appended)
        })
        .collect()
}

/// Builds a session from `builder` over `len` points and replays a seeded
/// shuffle in batches of 8 on a Rayon pool with `threads` workers.
///
/// The session is constructed inside the pool as well. Insertion draws levels
/// from the generator of the current worker (`hnsw/cpu/rng.rs`), and those
/// generators are sized from the pool at construction. Running the whole
/// lifecycle in one pool therefore fixes which generator each step uses. With
/// `threads == 1` every parallel step also runs on that single worker, so the
/// schedule is fixed as well as the seed.
///
/// # Errors
///
/// Propagates session, append, recompute, search, and distance failures.
pub(super) fn replay_shuffled_on_pool(
    threads: usize,
    builder: ChutoroBuilder,
    len: usize,
    seed: u64,
) -> crate::Result<Vec<BatchSnapshot>> {
    with_rayon_pool(threads, move || {
        let (mut session, _) = make_session(builder, len)?;
        let order = shuffled_insertion_order(len, seed);
        replay_batches(&mut session, &order, 8)
    })
    .expect("a Rayon pool with a positive thread count must build")
}

/// Records every appended point's observation and the base-layer links.
fn observe_batch<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    appended: &[usize],
) -> crate::Result<BatchSnapshot> {
    let search_width = search_width_for(session, appended.len());
    let observations = appended
        .iter()
        .map(|&point| observe_point(session, point, appended, search_width))
        .collect::<crate::Result<Vec<_>>>()?;
    Ok(BatchSnapshot {
        rank: session.config().min_cluster_size().get(),
        search_width: search_width.get(),
        observations,
        links: base_layer_links(session)?,
    })
}

/// Reads one point's stored estimate beside its oracle value and search depth.
fn observe_point<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    point: usize,
    appended: &[usize],
    search_width: NonZeroUsize,
) -> crate::Result<PointObservation> {
    let rank = session.config().min_cluster_size();
    Ok(PointObservation {
        point,
        estimate: session.core_distance(point),
        exact: exact_order_statistic(session.source.as_ref(), point, appended, rank)?,
        search_depth: session
            .search_non_self_neighbours(point, search_width)?
            .len(),
    })
}

/// Returns the HNSW width the session uses for `point_count` appended points.
fn search_width_for<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    point_count: usize,
) -> NonZeroUsize {
    let ef_construction = NonZeroUsize::new(session.config().hnsw_params().ef_construction())
        .expect("validated HNSW parameters have a non-zero ef_construction");
    let points = NonZeroUsize::new(point_count).expect("a batch appends at least one point");
    effective_ef(session.config().min_cluster_size(), ef_construction, points)
}

/// Brute-force `rank`-th smallest distance from `point` to the other appended
/// points.
///
/// The data source's own distance is used, so the oracle assumes no layout. It
/// returns `None` when fewer than `rank` other points exist.
fn exact_order_statistic<D: DataSource>(
    source: &D,
    point: usize,
    appended: &[usize],
    rank: NonZeroUsize,
) -> crate::Result<Option<f32>> {
    let mut distances = appended
        .iter()
        .filter(|&&other| other != point)
        .map(|&other| {
            source
                .distance(point, other)
                .map_err(|error| ChutoroError::DataSource {
                    data_source: Arc::from(source.name()),
                    error,
                })
        })
        .collect::<crate::Result<Vec<f32>>>()?;
    distances.sort_by(f32::total_cmp);
    Ok(distances.get(rank.get() - 1).copied())
}

/// Reads every node's base-layer neighbour list, indexed by point identifier.
fn base_layer_links<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
) -> crate::Result<Vec<Vec<usize>>> {
    session
        .index
        .inspect_graph(|graph| {
            (0..session.source.len())
                .map(|point| {
                    graph
                        .node(point)
                        .map(|node| node.neighbours(0).to_vec())
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>()
        })
        .map_err(|error| session.map_hnsw_error(error))
}

/// Asserts that trimming evicted an old link from a base-layer list that was
/// already at `full_list_limit`, across the replay's consecutive batches.
pub(super) fn assert_old_link_evicted(snapshots: &[BatchSnapshot], full_list_limit: usize) {
    let evicted: usize = snapshots
        .iter()
        .zip(snapshots.iter().skip(1))
        .map(|(before, after)| {
            count_evicted_from_full_lists(before.links(), after.links(), full_list_limit)
        })
        .sum();
    assert!(
        evicted > 0,
        "trimming must evict an old link from a full list"
    );
}

/// Asserts that the final population is larger than its effective search width,
/// so the estimates under test are approximate rather than exhaustive.
pub(super) fn assert_population_exceeds_width(snapshots: &[BatchSnapshot]) {
    let last = snapshots
        .last()
        .expect("replay produces a snapshot per batch");
    let population = last.point_count();
    let width = last.search_width();
    assert!(
        population > width,
        "population {population} must exceed the search width {width}"
    );
}

/// Asserts that a full-population search from `point` returns exactly the
/// `expected` non-self distances, in ascending order.
///
/// The search width equals the population here, so the search returns every
/// non-self neighbour and the multiplicity of tied distances is visible.
pub(super) fn assert_full_width_distances<D: DataSource + Send + Sync>(
    session: &ClusteringSession<D>,
    point: usize,
    expected: &[f32],
) {
    let width = NonZeroUsize::new(session.point_count())
        .expect("the full-width search needs at least one appended point");
    let neighbours = session
        .search_non_self_neighbours(point, width)
        .expect("search must succeed");
    let distances: Vec<f32> = neighbours
        .iter()
        .map(|neighbour| neighbour.distance)
        .collect();
    assert_eq!(distances, expected);
}

#[rstest]
#[case::full_list_loses_old_link(vec![1, 2, 3, 4], vec![1, 3, 4, 5], 4, 1)]
#[case::partial_list_loss_is_not_trimming(vec![1, 2, 3], vec![1, 3], 4, 0)]
#[case::full_list_reordered_keeps_links(vec![1, 2, 3, 4], vec![4, 3, 2, 1], 4, 0)]
fn count_evicted_counts_only_links_lost_from_full_lists(
    #[case] before: Vec<usize>,
    #[case] after: Vec<usize>,
    #[case] limit: usize,
    #[case] expected: usize,
) {
    assert_eq!(
        count_evicted_from_full_lists(&[before], &[after], limit),
        expected
    );
}

/// Checks the bound on the multi-worker path, where insertion and recompute
/// run on a four-worker pool.
///
/// Only schedule-independent claims are asserted here: estimates are populated
/// and finite, and every estimate whose search reached `rank` is at least its
/// exact statistic. Eviction and the strict search-depth precondition are left
/// to the one-thread test, because the graph this replay builds is not
/// reproducible even on one worker, so no particular graph can be assumed.
#[rstest]
fn recomputation_bound_holds_on_parallel_pool(session_builder: ChutoroBuilder) {
    let params = HnswParams::new(2, 4)
        .expect("valid parameters")
        .with_rng_seed(SEARCH_WIDTH_SEED);
    let builder = session_builder
        .with_min_cluster_size(2)
        .with_hnsw_params(params);
    let snapshots =
        replay_shuffled_on_pool(4, builder, 32, SEARCH_WIDTH_SEED).expect("replay must succeed");
    for snapshot in &snapshots {
        snapshot.assert_estimates_bound_exact();
    }
}
