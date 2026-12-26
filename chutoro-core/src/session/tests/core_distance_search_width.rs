//! Estimates beyond the session's HNSW search width.
//!
//! A session recomputes core distances with a narrow HNSW search. Once the
//! population outgrows that width the search is approximate, so a stored
//! estimate bounds the exact order statistic rather than equalling it. This
//! module replays appends in shuffled batches, pairs each estimate with a
//! brute-force oracle over the appended points, and captures the links that
//! trimming drops beside a snapshot of the base layer.
//!
//! Arrival order matters. In a sweep over sizes and seeds, sequential batches
//! never evicted an old link, because each newcomer lands beyond its neighbours
//! and trimming drops the newcomer instead. A seeded shuffle places newcomers
//! between existing neighbours, which does evict old links and so exercises
//! the approximate case.

use std::{num::NonZeroUsize, sync::Arc};

use proptest::prelude::*;
use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};
use rstest::rstest;

use super::common::make_session;
use crate::{
    ChutoroBuilder, ChutoroError, ClusteringSession, DataSource, HnswParams,
    hnsw::{DroppedLink, capture_dropped_links},
    session::core_distance::effective_ef,
    test_utils::{suite_proptest_config, with_rayon_pool},
};

/// Seed shared by the HNSW graph and the arrival shuffle in these scenarios.
pub(super) const SEARCH_WIDTH_SEED: u64 = 19;

/// Returns a seeded permutation of `0..len`, so batches arrive out of order.
fn shuffled_insertion_order(len: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    order.shuffle(&mut SmallRng::seed_from_u64(seed));
    order
}

/// Counts links that a batch lost from the base layer because of trimming.
///
/// A link counts when it was in `before`, a trim job dropped it while the batch
/// was inserted, and it is missing from `after`. A link that trimming never
/// dropped was removed by something else, and a dropped newcomer was never an
/// old link.
///
/// # Examples
///
/// ```ignore
/// // Trimming node 0 dropped its old link to 1.
/// let dropped = [DroppedLink { node: 0, level: 0, neighbour: 1 }];
/// assert_eq!(count_links_lost_to_trimming(&[vec![1, 2]], &[vec![2]], &dropped), 1);
/// ```
fn count_links_lost_to_trimming(
    before: &[Vec<usize>],
    after: &[Vec<usize>],
    dropped: &[DroppedLink],
) -> usize {
    let links = |lists: &[Vec<usize>], drop: &DroppedLink| {
        lists
            .get(drop.node)
            .is_some_and(|list| list.contains(&drop.neighbour))
    };
    dropped
        .iter()
        .filter(|drop| drop.level == 0 && links(before, drop) && !links(after, drop))
        .count()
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
    /// Links that trimming dropped while this batch was inserted.
    dropped: Vec<DroppedLink>,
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
            let (inserted, dropped) = capture_dropped_links(|| session.append(batch));
            inserted?;
            session.recompute_core_distances_full()?;
            appended.extend_from_slice(batch);
            observe_batch(session, &appended, dropped)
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
    dropped: Vec<DroppedLink>,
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
        dropped,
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

/// Asserts that trimming dropped a link that an earlier batch had committed, and
/// that the link stayed lost.
pub(super) fn assert_trimming_lost_old_link(snapshots: &[BatchSnapshot]) {
    let lost: usize = snapshots
        .iter()
        .zip(snapshots.iter().skip(1))
        .map(|(before, after)| {
            count_links_lost_to_trimming(&before.links, &after.links, &after.dropped)
        })
        .sum();
    assert!(lost > 0, "trimming must drop a link from an earlier batch");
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
#[case::trimmed_old_link(vec![2, 3], 0, 1, 1)]
#[case::trimmed_newcomer(vec![1, 2], 0, 3, 0)]
#[case::removed_without_trimming(vec![2, 3], 0, 2, 0)]
#[case::trimmed_then_relinked(vec![2, 1], 0, 1, 0)]
#[case::trimmed_from_an_upper_layer(vec![2, 3], 1, 1, 0)]
fn links_lost_to_trimming_need_a_matching_drop(
    #[case] after: Vec<usize>,
    #[case] level: usize,
    #[case] neighbour: usize,
    #[case] expected: usize,
) {
    let before = [vec![1, 2]];
    let dropped = [DroppedLink {
        node: 0,
        level,
        neighbour,
    }];
    assert_eq!(
        count_links_lost_to_trimming(&before, &[after], &dropped),
        expected
    );
}

proptest! {
    #![proptest_config(suite_proptest_config(64))]

    /// Estimates bound the exact order statistic for any arrival order.
    ///
    /// The bound does not depend on the graph or the schedule, so the property
    /// also varies the graph seed and the number of workers. It makes no claim
    /// about trimming or search depth, which `recomputation_beyond_search_width`
    /// checks on a shape chosen to reach both.
    #[test]
    fn estimates_bound_exact_for_any_arrival_order(
        seed in any::<u64>(),
        len in 2_usize..=32,
        min_cluster_size in 1_usize..=3,
        threads in 1_usize..=4,
    ) {
        let params = HnswParams::new(2, 4)
            .expect("valid parameters")
            .with_rng_seed(seed);
        let builder = ChutoroBuilder::new()
            .with_min_cluster_size(min_cluster_size)
            .with_hnsw_params(params);
        let snapshots =
            replay_shuffled_on_pool(threads, builder, len, seed).expect("replay must succeed");
        for snapshot in &snapshots {
            snapshot.assert_estimates_bound_exact();
        }
    }
}
