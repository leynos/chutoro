//! Unit tests for count-triggered session refresh from `append`.
//!
//! These cases cover the policy kernel, publication boundaries, error
//! recovery, and a reader that outlives the writer's automatic publication.

use googletest::prelude::{assert_that, eq};
use std::{num::NonZeroUsize, sync::Arc};

use pretty_assertions::assert_eq;
use rstest::{fixture, rstest};

use super::common::{
    harvest_expected_edges, make_session, session_builder, session_test_source_with_len,
};
use super::failable_source::{FailableSource, FailureMode};
use super::refresh_errors::{build_failable_session, mst_failure_code};
use crate::{ChutoroBuilder, ChutoroError, DataSource};

#[fixture]
fn threshold_session_builder() -> ChutoroBuilder {
    ChutoroBuilder::new().with_min_cluster_size(1)
}

fn with_threshold(builder: ChutoroBuilder, threshold: usize) -> ChutoroBuilder {
    builder.with_session_refresh_policy(
        crate::SessionRefreshPolicy::manual().with_refresh_every_n(NonZeroUsize::new(threshold)),
    )
}

#[rstest]
#[case::manual(None, 0, false)]
#[case::manual_with_backlog(None, 1, false)]
#[case::manual_at_max(None, usize::MAX, false)]
#[case::empty(Some(1), 0, false)]
#[case::single_point(Some(1), 1, true)]
#[case::below_max(Some(usize::MAX), usize::MAX - 1, false)]
#[case::at_max(Some(usize::MAX), usize::MAX, true)]
#[case::below_threshold(Some(4), 3, false)]
#[case::at_threshold(Some(4), 4, true)]
#[case::above_threshold(Some(4), 5, true)]
fn refresh_is_due_only_at_or_above_the_threshold(
    #[case] threshold: Option<usize>,
    #[case] backlog: usize,
    #[case] expected: bool,
) {
    let policy = crate::SessionRefreshPolicy::manual()
        .with_refresh_every_n(threshold.and_then(NonZeroUsize::new));

    assert_that!(policy.is_refresh_due(backlog), eq(expected));
}

#[rstest]
fn append_below_threshold_does_not_refresh(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 8).expect("session must build");

    session.append(&[0, 1, 2]).expect("append must succeed");

    assert_eq!(session.snapshot_version(), 0);
    assert!(session.labels().is_empty());
}

#[rstest]
fn append_reaching_threshold_publishes_once(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 8).expect("session must build");

    session.append(&[0, 1, 2, 3]).expect("append must refresh");

    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 4);
    assert_that!(session.pending_edges.is_empty(), eq(true));
}

#[rstest]
fn appends_accumulate_across_calls(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 8).expect("session must build");

    session.append(&[0, 1]).expect("first append must succeed");
    assert_eq!(session.snapshot_version(), 0);
    session
        .append(&[2, 3])
        .expect("threshold append must refresh");

    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 4);
}

#[rstest]
fn one_large_batch_refreshes_once(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 12).expect("session must build");

    session
        .append(&(0..9).collect::<Vec<_>>())
        .expect("large append must refresh");

    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 9);
}

#[rstest]
fn count_restarts_after_automatic_refresh(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 8).expect("session must build");

    session
        .append(&[0, 1, 2, 3])
        .expect("first refresh must succeed");
    session
        .append(&[4, 5, 6])
        .expect("sub-threshold append must succeed");
    assert_eq!(session.snapshot_version(), 1);
    session.append(&[7]).expect("next threshold must refresh");

    assert_eq!(session.snapshot_version(), 2);
    assert_eq!(session.labels().len(), 8);
}

#[rstest]
fn count_restarts_after_manual_refresh(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 8).expect("session must build");

    session.append(&[0, 1]).expect("first append must succeed");
    session.refresh().expect("manual refresh must succeed");
    session
        .append(&[2, 3])
        .expect("two points stay below threshold");
    assert_eq!(session.snapshot_version(), 1);
    session.append(&[4, 5]).expect("new threshold must refresh");

    assert_eq!(session.snapshot_version(), 2);
    assert_eq!(session.labels().len(), 6);
}

#[rstest]
fn manual_policy_never_refreshes_from_append(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(1), 8).expect("session must build");

    session
        .append(&(0..8).collect::<Vec<_>>())
        .expect("append must succeed");

    assert_eq!(session.snapshot_version(), 0);
    assert!(session.labels().is_empty());
}

#[rstest]
fn insertion_failure_defers_the_refresh_to_the_next_append(
    threshold_session_builder: ChutoroBuilder,
) {
    let (mut session, source) =
        make_session(with_threshold(threshold_session_builder, 4), 4).expect("session must build");

    let error = session
        .append(&[0, 1, 2, 3, 4])
        .expect_err("out-of-range tail must fail insertion");

    assert!(matches!(error, ChutoroError::DataSource { .. }));
    assert_eq!(session.point_count(), 4);
    assert_eq!(session.snapshot_version(), 0);
    session
        .append(&[])
        .expect("empty append must retry refresh");
    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), source.len());
}

#[rstest]
fn failed_automatic_refresh_keeps_points_and_reports_refresh_error(
    threshold_session_builder: ChutoroBuilder,
) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 3), 5).expect("session must build");

    let error = session
        .append(&[0, 1, 3])
        .expect_err("non-contiguous ids must fail automatic refresh");

    assert_eq!(mst_failure_code(&error), Some("INVALID_NODE_ID"));
    assert_eq!(session.point_count(), 3);
    assert_eq!(session.snapshot_version(), 0);
    assert_that!(session.pending_edges.is_empty(), eq(false));
    session
        .append(&[2])
        .expect("filling the gap must retry refresh");
    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 4);
}

#[rstest]
fn skipped_index_fails_every_append_until_filled(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 3), 5).expect("session must build");

    let initial = session
        .append(&[0, 1, 3])
        .expect_err("initial gap must fail refresh");
    assert_eq!(mst_failure_code(&initial), Some("INVALID_NODE_ID"));
    let repeated = session
        .append(&[4])
        .expect_err("later append must retry the persistent gap");

    assert_eq!(mst_failure_code(&repeated), Some("INVALID_NODE_ID"));
    assert_eq!(session.point_count(), 4);
    session.append(&[2]).expect("filling the gap must publish");
    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 5);
}

#[rstest]
fn transient_refresh_failure_is_retried_by_an_empty_append() {
    let source = Arc::new(FailableSource::new(FailureMode::DataSource));
    let mut session = build_failable_session(
        Arc::clone(&source),
        with_threshold(ChutoroBuilder::new(), 3),
    )
    .expect("session must build");

    let insertion_error = session
        .append(&[0, 1, 2, 3])
        .expect_err("out-of-range tail must stop before refresh");
    assert!(matches!(insertion_error, ChutoroError::DataSource { .. }));
    assert_eq!(session.point_count(), 3);
    source.fail();
    let before = session.point_count();
    let refresh_error = session
        .append(&[])
        .expect_err("armed source must fail the owed refresh");
    assert!(matches!(refresh_error, ChutoroError::DataSource { .. }));
    assert_eq!(session.point_count(), before);

    source.recover();
    session
        .append(&[])
        .expect("empty append must retry refresh");
    assert_eq!(session.snapshot_version(), 1);
    assert_eq!(session.labels().len(), 3);
}

#[rstest]
#[case::insertion(FailureMode::PairDataSource { left: 0, right: 1 }, &[0, 1, 2], 1)]
#[case::refresh(FailureMode::DataSource, &[], 0)]
fn retry_idiom_resumes_after_either_failure(
    #[case] mode: FailureMode,
    #[case] indices: &[usize],
    #[case] expected_insertions: usize,
) {
    let source = Arc::new(FailableSource::new(mode));
    let mut session = build_failable_session(
        Arc::clone(&source),
        with_threshold(ChutoroBuilder::new(), 3),
    )
    .expect("session must build");
    if indices.is_empty() {
        session
            .append(&[0, 1, 2, 3])
            .expect_err("tail must defer refresh");
    }
    source.fail();
    let before = session.point_count();
    session.append(indices).expect_err("armed source must fail");
    let inserted = session.point_count() - before;
    assert_eq!(inserted, expected_insertions);
    source.recover();
    let suffix = indices
        .get(inserted..)
        .expect("inserted count is bounded by the batch");
    session.append(suffix).expect("suffix retry must publish");
    assert_eq!(session.snapshot_version(), 1);
}

#[rstest]
fn reader_observes_automatic_publication(threshold_session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(with_threshold(threshold_session_builder, 4), 4).expect("session must build");
    let reader = session.snapshot_reader();

    session
        .append(&[0, 1, 2, 3])
        .expect("threshold append must publish");

    let snapshot = reader.snapshot();
    assert_eq!(snapshot.version(), 1);
    assert_eq!(snapshot.label_slice().len(), 4);
}

#[rstest]
fn automatic_refresh_matches_manual_refresh(session_builder: ChutoroBuilder) {
    let hnsw_params = crate::HnswParams::new(4, 16)
        .expect("HNSW parameters must be valid")
        .with_rng_seed(41);
    let source = Arc::new(session_test_source_with_len(32));
    let indices: Vec<_> = (0..9).collect();
    let automatic_policy =
        crate::SessionRefreshPolicy::manual().with_refresh_every_n(NonZeroUsize::new(4));
    let mut automatic = session_builder
        .clone()
        .with_min_cluster_size(2)
        .with_hnsw_params(hnsw_params.clone())
        .with_session_refresh_policy(automatic_policy)
        .build_session(Arc::clone(&source))
        .expect("automatic session must build");
    let mut manual = session_builder
        .with_min_cluster_size(2)
        .with_hnsw_params(hnsw_params)
        .with_session_refresh_policy(crate::SessionRefreshPolicy::manual())
        .build_session(source)
        .expect("manual session must build");
    automatic
        .append(&indices)
        .expect("automatic append must refresh");
    manual.append(&indices).expect("manual append must succeed");
    manual.refresh().expect("manual refresh must succeed");
    assert_eq!(automatic.labels(), manual.labels());
    assert_eq!(automatic.snapshot_version(), manual.snapshot_version());
    assert_eq!(automatic.mst_backbone, manual.mst_backbone);
    let automatic_core_bits = automatic
        .core_distances
        .iter()
        .map(|distance| distance.to_bits())
        .collect::<Vec<_>>();
    let manual_core_bits = manual
        .core_distances
        .iter()
        .map(|distance| distance.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(automatic_core_bits, manual_core_bits);
}

#[rstest]
#[case::manual(None)]
#[case::automatic(Some(8))]
fn manual_policy_adds_no_distance_calls(
    session_builder: ChutoroBuilder,
    #[case] threshold: Option<usize>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::test_utils::CountingSource;

    let hnsw_params = crate::HnswParams::new(4, 16)
        .expect("HNSW parameters must be valid")
        .with_rng_seed(41);
    let values = (0u16..32).map(f32::from).collect::<Vec<_>>();
    let indices: Vec<_> = (0..32).collect();
    let direct_calls = Arc::new(AtomicUsize::new(0));
    let direct_source = CountingSource::new(values.clone(), Arc::clone(&direct_calls));
    harvest_expected_edges(hnsw_params.clone(), &direct_source, &indices)
        .expect("direct HNSW harvest must succeed");
    let direct_call_count = direct_calls.load(Ordering::Relaxed);
    let manual_calls = Arc::new(AtomicUsize::new(0));
    let manual_source = Arc::new(CountingSource::new(
        values.clone(),
        Arc::clone(&manual_calls),
    ));
    let mut manual = session_builder
        .clone()
        .with_min_cluster_size(2)
        .with_hnsw_params(hnsw_params.clone())
        .with_session_refresh_policy(crate::SessionRefreshPolicy::manual())
        .build_session(manual_source)
        .expect("manual session must build");
    manual.append(&indices).expect("manual append must succeed");
    let manual_append_call_count = manual_calls.load(Ordering::Relaxed);
    manual.refresh().expect("manual refresh must succeed");
    let manual_refresh_call_count = manual_calls.load(Ordering::Relaxed);
    assert_eq!(manual_append_call_count, direct_call_count);
    let observed_calls = Arc::new(AtomicUsize::new(0));
    let observed_source = Arc::new(CountingSource::new(values, Arc::clone(&observed_calls)));
    let policy = crate::SessionRefreshPolicy::manual()
        .with_refresh_every_n(threshold.and_then(NonZeroUsize::new));
    let mut observed = session_builder
        .with_min_cluster_size(2)
        .with_hnsw_params(hnsw_params)
        .with_session_refresh_policy(policy)
        .build_session(observed_source)
        .expect("observed session must build");
    observed
        .append(&indices)
        .expect("complete batch must succeed");
    let expected_calls = if threshold.is_some() {
        manual_refresh_call_count
    } else {
        direct_call_count
    };
    assert_eq!(observed_calls.load(Ordering::Relaxed), expected_calls);
    assert_eq!(observed.snapshot_version(), u64::from(threshold.is_some()));
}
