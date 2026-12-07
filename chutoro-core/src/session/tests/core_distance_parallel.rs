//! Parallel parity and failure-contract tests for session core distances.
//!
//! Every case runs the session recompute inside one- and eight-thread Rayon
//! pools. Successful runs are compared with an independent serial oracle for
//! values and dirty state. Failing runs are compared for the lowest failing
//! source index, the searches that still ran, and the state each method
//! promises to leave behind.

use rstest::rstest;

use crate::test_utils::with_rayon_pool;

use super::core_distance_parallel_support::{
    POINT_COUNT, SEEDED_PREFIX, SelfFailingScenario, assert_all_core_distances_fresh,
    assert_dirty_range, build_full_fixture, build_incremental_fixture, build_self_failing_fixture,
    data_source_error_index, observed_cell_values, points_in, serial_incremental_oracle,
};
use super::core_distance_support::{assert_core_distances_eq, expected_batch_cores};

/// Query whose full-recompute failure must be reported.
const EARLY_FULL_FAILURE: usize = 3;

/// Query that fails ahead of [`EARLY_FULL_FAILURE`] when searches run
/// concurrently.
const LATE_FULL_FAILURE: usize = 11;

/// Newly inserted query whose incremental failure must be reported.
const EARLY_NEW_FAILURE: usize = SEEDED_PREFIX;

/// Newly inserted query that fails ahead of [`EARLY_NEW_FAILURE`] when searches
/// run concurrently.
const LATE_NEW_FAILURE: usize = SEEDED_PREFIX + 2;

#[rstest]
#[case::one_thread(1)]
#[case::eight_threads(8)]
fn incremental_recompute_matches_serial_oracle(#[case] threads: usize) {
    let (oracle_session, _) = build_incremental_fixture().expect("oracle fixture must build");
    let oracle = serial_incremental_oracle(&oracle_session).expect("serial oracle must run");
    assert!(
        !oracle.existing_targets.is_empty(),
        "fixture must disturb at least one existing point"
    );

    let (mut seeded, _) = build_incremental_fixture().expect("trial fixture must build");
    let (trial, result) = with_rayon_pool(threads, move || {
        let result = seeded.recompute_core_distances();
        (seeded, result)
    })
    .expect("thread pool must build");
    result.expect("incremental recompute must succeed");

    assert_eq!(
        observed_cell_values(&trial),
        oracle.observation,
        "thread count {threads}"
    );
    assert_all_core_distances_fresh(&trial);
}

#[rstest]
#[case::one_thread(1)]
#[case::eight_threads(8)]
fn full_recompute_matches_batch_oracle(#[case] threads: usize) {
    let (mut seeded, source) = build_full_fixture().expect("full fixture must build");
    let (trial, result) = with_rayon_pool(threads, move || {
        let result = seeded.recompute_core_distances_full();
        (seeded, result)
    })
    .expect("thread pool must build");
    result.expect("full recompute must succeed");

    let expected =
        expected_batch_cores(source.as_ref(), &trial).expect("batch oracle must compute");
    assert_core_distances_eq(&trial, &expected);
}

#[rstest]
#[case::one_thread(1)]
#[case::eight_threads(8)]
fn full_recompute_keeps_the_successful_prefix_before_its_lowest_failure(#[case] threads: usize) {
    let (mut seeded, source) = build_self_failing_fixture(
        threads,
        SelfFailingScenario {
            failing: vec![EARLY_FULL_FAILURE, LATE_FULL_FAILURE],
            early_failure: EARLY_FULL_FAILURE,
            late_failure: LATE_FULL_FAILURE,
            seeded_prefix: None,
        },
    )
    .expect("self-failing fixture must build");

    let (trial, result) = with_rayon_pool(threads, move || {
        let result = seeded.recompute_core_distances_full();
        (seeded, result)
    })
    .expect("thread pool must build");

    let error = result.expect_err("a rejected self-pair must fail the full recompute");
    assert_eq!(
        data_source_error_index(&error),
        Some(EARLY_FULL_FAILURE),
        "thread count {threads} must report the lowest failing query, got {error:?}"
    );
    assert_eq!(
        source.served_queries(),
        points_in(0, POINT_COUNT),
        "thread count {threads} must search every point even after a failure"
    );
    for point in 0..EARLY_FULL_FAILURE {
        assert!(
            trial.core_distance(point).is_some(),
            "point {point} precedes the failure and must be written"
        );
    }
    for point in EARLY_FULL_FAILURE..POINT_COUNT {
        assert_eq!(
            trial.core_distance(point),
            None,
            "point {point} must remain dirty at thread count {threads}"
        );
    }
    assert_dirty_range(&trial, EARLY_FULL_FAILURE, POINT_COUNT);
    if threads > 1 {
        source.assert_rejected_in_reverse_order();
    }
}

#[rstest]
#[case::one_thread(1)]
#[case::eight_threads(8)]
fn incremental_failure_leaves_every_dirty_cell_dirty(#[case] threads: usize) {
    let (mut seeded, source) = build_self_failing_fixture(
        threads,
        SelfFailingScenario {
            failing: vec![EARLY_NEW_FAILURE, LATE_NEW_FAILURE],
            early_failure: EARLY_NEW_FAILURE,
            late_failure: LATE_NEW_FAILURE,
            seeded_prefix: Some(SEEDED_PREFIX),
        },
    )
    .expect("self-failing fixture must build");

    let prefix_before = (0..SEEDED_PREFIX)
        .map(|point| seeded.core_distance(point))
        .collect::<Vec<_>>();
    assert!(
        prefix_before.iter().all(Option::is_some),
        "fixture prefix must be clean before the trial"
    );

    let (trial, result) = with_rayon_pool(threads, move || {
        let result = seeded.recompute_core_distances();
        (seeded, result)
    })
    .expect("thread pool must build");

    let error = result.expect_err("a rejected self-pair must fail the incremental recompute");
    assert_eq!(
        data_source_error_index(&error),
        Some(EARLY_NEW_FAILURE),
        "thread count {threads} must report the lowest failing new point, got {error:?}"
    );
    assert_eq!(
        source.served_queries(),
        points_in(SEEDED_PREFIX, POINT_COUNT),
        "thread count {threads} must search every new point and stop before the \
         existing-point stage"
    );
    assert_eq!(
        (0..SEEDED_PREFIX)
            .map(|point| trial.core_distance(point))
            .collect::<Vec<_>>(),
        prefix_before,
        "clean prefix values must not change when a later search fails"
    );
    for point in SEEDED_PREFIX..POINT_COUNT {
        assert_eq!(
            trial.core_distance(point),
            None,
            "new point {point} must remain dirty at thread count {threads}"
        );
    }
    assert_dirty_range(&trial, SEEDED_PREFIX, POINT_COUNT);
    if threads > 1 {
        source.assert_rejected_in_reverse_order();
    }
}

#[rstest]
#[case::one_thread(1)]
#[case::eight_threads(8)]
fn incremental_failure_in_the_existing_stage_keeps_every_dirty_cell_dirty(#[case] threads: usize) {
    let (probe, _) = build_incremental_fixture().expect("probe fixture must build");
    let targets = serial_incremental_oracle(&probe)
        .expect("serial oracle must run")
        .existing_targets;
    assert!(
        targets.len() >= 2,
        "fixture must disturb at least two existing points"
    );
    let early_failure = *targets.first().expect("targets must be non-empty");
    let late_failure = *targets.last().expect("targets must be non-empty");

    let (mut seeded, source) = build_self_failing_fixture(
        threads,
        SelfFailingScenario {
            failing: vec![early_failure, late_failure],
            early_failure,
            late_failure,
            seeded_prefix: Some(SEEDED_PREFIX),
        },
    )
    .expect("self-failing fixture must build");

    let prefix_before = (0..SEEDED_PREFIX)
        .map(|point| seeded.core_distance(point))
        .collect::<Vec<_>>();
    assert!(
        prefix_before.iter().all(Option::is_some),
        "fixture prefix must be clean before the trial"
    );

    let (trial, result) = with_rayon_pool(threads, move || {
        let result = seeded.recompute_core_distances();
        (seeded, result)
    })
    .expect("thread pool must build");

    let error = result.expect_err("a rejected self-pair must fail the existing stage");
    assert_eq!(
        data_source_error_index(&error),
        Some(early_failure),
        "thread count {threads} must report the lowest failing existing target, got {error:?}"
    );

    let mut expected_served = points_in(SEEDED_PREFIX, POINT_COUNT);
    expected_served.extend(targets.iter().copied());
    assert_eq!(
        source.served_queries(),
        expected_served,
        "thread count {threads} must search every new point and every existing target"
    );
    assert_eq!(
        (0..SEEDED_PREFIX)
            .map(|point| trial.core_distance(point))
            .collect::<Vec<_>>(),
        prefix_before,
        "clean prefix values must not change when an existing search fails"
    );
    for point in SEEDED_PREFIX..POINT_COUNT {
        assert_eq!(
            trial.core_distance(point),
            None,
            "new point {point} must remain dirty at thread count {threads}"
        );
    }
    assert_dirty_range(&trial, SEEDED_PREFIX, POINT_COUNT);
    if threads > 1 {
        source.assert_rejected_in_reverse_order();
    }
}
