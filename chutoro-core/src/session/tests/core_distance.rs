//! Core-distance tests for [`ClusteringSession`].
//!
//! These tests pin the session lifecycle introduced by roadmap item 11.1.4:
//! appends mark core distances dirty, explicit recompute fills them, and full
//! recompute mirrors the batch CPU path.

use std::{collections::BTreeSet, sync::Arc};

use proptest::prelude::*;
use rstest::rstest;

use super::common::{make_session, session_builder, session_test_source_with_len};
use super::core_distance_search_width::{
    BatchSnapshot, SEARCH_WIDTH_SEED, assert_full_width_distances, assert_old_link_evicted,
    assert_population_exceeds_width, replay_shuffled_on_pool,
};
use super::core_distance_support::{
    assert_core_distances_eq, expected_batch_cores, monotonic_append_order, observed_cores,
    unique_sorted,
};
use crate::{
    ChutoroBuilder, DataSource, HnswParams, Neighbour, session::core_distance::recompute_targets,
    test_utils::suite_proptest_config,
};

#[rstest]
fn core_distance_returns_none_before_append(session_builder: ChutoroBuilder) {
    let (session, _) = make_session(session_builder, 4).expect("session must build");

    assert_eq!(session.core_distance(0), None);
}

#[rstest]
fn core_distance_returns_none_after_append_before_recompute(session_builder: ChutoroBuilder) {
    let (mut session, _) = make_session(session_builder, 4).expect("session must build");

    session.append(&[0, 1, 2, 3]).expect("append must succeed");

    for point in 0..4 {
        assert_eq!(session.core_distance(point), None);
    }
}

#[rstest]
fn recompute_core_distances_clears_dirty_bits(session_builder: ChutoroBuilder) {
    let (mut session, _) = make_session(session_builder, 4).expect("session must build");

    session.append(&[0, 1, 2, 3]).expect("append must succeed");
    session
        .recompute_core_distances()
        .expect("incremental recompute must succeed");

    for point in 0..4 {
        let core = session
            .core_distance(point)
            .expect("recompute must fill every appended point");
        assert!(core.is_finite());
    }
}

#[rstest]
fn recompute_core_distances_matches_batch_per_point(session_builder: ChutoroBuilder) {
    let hnsw_params = HnswParams::default().with_rng_seed(7);
    let (mut session, source) =
        make_session(session_builder.with_hnsw_params(hnsw_params), 4).expect("session must build");

    session.append(&[0, 1, 2, 3]).expect("append must succeed");
    session
        .recompute_core_distances_full()
        .expect("full recompute must succeed");

    let expected =
        expected_batch_cores(source.as_ref(), &session).expect("batch cores must compute");
    assert_core_distances_eq(&session, &expected);
}

#[rstest]
#[case(6, true, "full recompute with saturated neighbour selection")]
#[case(2, false, "incremental recompute with fallback path")]
fn core_distance_matches_expected_batch_result_for_selection_and_fallback(
    session_builder: ChutoroBuilder,
    #[case] point_count: usize,
    #[case] use_full_recompute: bool,
    #[case] scenario: &str,
) {
    let (mut session, source) = make_session(session_builder.with_min_cluster_size(3), point_count)
        .expect("session must build");

    let points: Vec<usize> = (0..point_count).collect();
    session.append(&points).expect("append must succeed");

    if use_full_recompute {
        session
            .recompute_core_distances_full()
            .expect("full recompute must succeed");
    } else {
        session
            .recompute_core_distances()
            .expect("incremental recompute must succeed");
    }

    let expected =
        expected_batch_cores(source.as_ref(), &session).expect("batch cores must compute");
    assert_eq!(
        session.core_distance(0),
        expected.first().copied(),
        "unexpected core distance for {scenario}"
    );
}

#[rstest]
fn core_distance_empty_neighbour_list_yields_zero(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(3), 1).expect("session must build");

    session.append(&[0]).expect("append must succeed");
    session
        .recompute_core_distances()
        .expect("incremental recompute must succeed");

    assert_eq!(session.core_distance(0), Some(0.0));
}

#[rstest]
fn recompute_core_distances_recomputes_touched_existing_points(session_builder: ChutoroBuilder) {
    let hnsw_params = HnswParams::new(4, 16)
        .expect("HNSW params must be valid")
        .with_rng_seed(19);
    let (mut session, _) = make_session(
        session_builder
            .with_min_cluster_size(1)
            .with_hnsw_params(hnsw_params),
        5,
    )
    .expect("session must build");

    session
        .append(&[0, 2, 4])
        .expect("first append must succeed");
    session
        .recompute_core_distances()
        .expect("first recompute must succeed");
    let before = session
        .core_distance(0)
        .expect("first recompute must fill point 0");

    session.append(&[1]).expect("second append must succeed");
    session
        .recompute_core_distances()
        .expect("second recompute must succeed");
    let after = session
        .core_distance(0)
        .expect("second recompute must keep point 0 filled");

    assert!(after <= before, "expected {after} <= {before}");
}

#[rstest]
fn core_distance_out_of_range_returns_none(session_builder: ChutoroBuilder) {
    let (mut session, _) = make_session(session_builder, 1).expect("session must build");

    session.append(&[0]).expect("append must succeed");

    assert_eq!(session.core_distance(session.point_count()), None);
}

#[rstest]
fn recompute_core_distances_full_recomputes_all_points(session_builder: ChutoroBuilder) {
    let (mut session, source) = make_session(session_builder, 10).expect("session must build");

    session
        .append(&(0..8).collect::<Vec<_>>())
        .expect("first append must succeed");
    session
        .recompute_core_distances()
        .expect("incremental recompute must succeed");
    session.append(&[8, 9]).expect("second append must succeed");
    session
        .recompute_core_distances_full()
        .expect("full recompute must succeed");

    let expected =
        expected_batch_cores(source.as_ref(), &session).expect("batch cores must compute");
    assert_core_distances_eq(&session, &expected);
}

#[test]
fn recompute_targets_excludes_query_itself() {
    let neighbours = vec![
        Neighbour {
            id: 1,
            distance: 1.0,
        },
        Neighbour {
            id: 2,
            distance: 2.0,
        },
    ];

    let targets = recompute_targets(&[2], &[&neighbours]);

    assert_eq!(targets, vec![1]);
}

#[test]
fn recompute_targets_unions_existing_neighbours() {
    let first = vec![
        Neighbour {
            id: 0,
            distance: 1.0,
        },
        Neighbour {
            id: 1,
            distance: 2.0,
        },
    ];
    let second = vec![
        Neighbour {
            id: 1,
            distance: 1.0,
        },
        Neighbour {
            id: 3,
            distance: 2.0,
        },
    ];

    let targets = recompute_targets(&[2, 4], &[&first, &second]);

    assert_eq!(targets, vec![0, 1, 3]);
}

proptest! {
    #![proptest_config(suite_proptest_config(64))]

    #[test]
    fn prop_core_distance_monotonically_non_increasing_after_saturation(
        min_cluster_size in 1usize..=4,
        tail in proptest::collection::vec(0usize..24, 0..=20)
            .prop_map(unique_sorted)
    ) {
        let inserted = monotonic_append_order(min_cluster_size, tail);
        let source = Arc::new(session_test_source_with_len(24));
        let mut session = ChutoroBuilder::new()
            .with_min_cluster_size(min_cluster_size)
            .build_session(Arc::clone(&source))
            .expect("session must build");
        let mut previous: Vec<Option<f32>> = vec![None; source.len()];

        let mut inserted_set = BTreeSet::new();
        for index in inserted {
            session.append(&[index]).expect("append must succeed");
            inserted_set.insert(index);
            session
                .recompute_core_distances_full()
                .expect("full recompute must succeed");

            if inserted_set.len().saturating_sub(1) < min_cluster_size {
                continue;
            }

            for &point in &inserted_set {
                let previous_distance = previous
                    .get_mut(point)
                    .expect("inserted point must have a tracking slot");
                if let Some(before) = *previous_distance {
                    let after = session
                        .core_distance(point)
                        .expect("saturated point must have a core distance");
                    prop_assert!(
                        after <= before,
                        "point {point} core distance increased from {before} to {after}"
                    );
                }
                *previous_distance = session.core_distance(point);
            }
        }
    }

    #[test]
    fn prop_recompute_full_matches_batch(
        len in 4usize..=12,
        min_cluster_size in 1usize..=3,
    ) {
        let source = Arc::new(session_test_source_with_len(len));
        let mut session = ChutoroBuilder::new()
            .with_min_cluster_size(min_cluster_size)
            .build_session(Arc::clone(&source))
            .expect("session must build");

        session
            .append(&(0..len).collect::<Vec<_>>())
            .expect("append must succeed");
        session
            .recompute_core_distances_full()
            .expect("full recompute must succeed");

        let expected = expected_batch_cores(source.as_ref(), &session)
            .expect("batch cores must compute");
        let observed =
            observed_cores(&session).expect("point must have a recomputed core distance");
        prop_assert_eq!(observed, expected);
    }

    #[test]
    fn prop_incremental_recompute_matches_full_for_first_append(
        len in 1usize..=12,
        min_cluster_size in 1usize..=4,
    ) {
        let source = Arc::new(session_test_source_with_len(len));
        let mut session = ChutoroBuilder::new()
            .with_min_cluster_size(min_cluster_size)
            .build_session(Arc::clone(&source))
            .expect("session must build");

        session
            .append(&(0..len).collect::<Vec<_>>())
            .expect("append must succeed");
        session
            .recompute_core_distances()
            .expect("incremental recompute must succeed");
        let incremental =
            observed_cores(&session).expect("point must have a recomputed core distance");

        session
            .recompute_core_distances_full()
            .expect("full recompute must succeed");

        let full = observed_cores(&session).expect("point must have a recomputed core distance");
        prop_assert_eq!(incremental, full);
    }
}

/// Interleaved points change the second distance and ties retain multiplicity.
///
/// Batch 1 puts points 0 and 8 at distance 4 from point 4; batch 2 adds points
/// 3 and 5 at distance 1. Point 4's non-self list is `[1, 1, 4, 4]`, and rank 2
/// reads index 1, the second of the tied 1s. Collapsing the ties would leave
/// `[1, 4]` and wrongly yield 4.0. Both batches have at least two non-self
/// neighbours, so the farthest-neighbour fallback never applies.
#[rstest]
fn closer_points_and_ties_change_the_saturated_rank(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 9).expect("valid session");
    for (batch, expected) in [(&[4, 0, 8][..], 4.0_f32), (&[3, 5][..], 1.0)] {
        session.append(batch).expect("append");
        session.recompute_core_distances_full().expect("recompute");
        assert_eq!(session.core_distance(4), Some(expected));
    }
    assert_full_width_distances(&session, 4, &[1.0, 1.0, 4.0, 4.0]);
}

/// A narrow search after trimming promises a valid estimate, not exact recall.
///
/// Sequential arrival evicted no old link in the sweep that chose this shape,
/// so the 32 points arrive in a seeded shuffle. The search width of 4 is far
/// below the population, so each estimate must remain a finite bound on the
/// exact order statistic.
///
/// The replay runs on a one-thread pool. Replays are not bit-reproducible even
/// on one worker, so these assertions must hold for any graph the replay
/// builds. They held in 200 of 200 one-thread replays.
#[rstest]
fn recomputation_beyond_search_width(session_builder: ChutoroBuilder) {
    let params = HnswParams::new(2, 4)
        .expect("valid parameters")
        .with_rng_seed(SEARCH_WIDTH_SEED);
    // Level 0 holds twice `max_connections` links, so a list at this length is
    // full and any insertion into it runs the trimming path.
    let full_list_limit = 2 * params.max_connections();
    let builder = session_builder
        .with_min_cluster_size(2)
        .with_hnsw_params(params);
    let snapshots =
        replay_shuffled_on_pool(1, builder, 32, SEARCH_WIDTH_SEED).expect("replay must succeed");

    assert_old_link_evicted(&snapshots, full_list_limit);
    assert_population_exceeds_width(&snapshots);
    assert!(
        snapshots
            .iter()
            .all(BatchSnapshot::all_searches_reached_rank),
        "every search must reach rank"
    );
    for snapshot in &snapshots {
        snapshot.assert_estimates_bound_exact();
    }
}
