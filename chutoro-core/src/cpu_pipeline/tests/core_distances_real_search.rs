//! Real-search regression for the lowest-index failure contract.
//!
//! The synthetic ordering tests cover the collector in isolation. These cases
//! drive the whole HNSW search stage, so they prove that every point is
//! searched, that a failure in one search does not stop the others, and that
//! the reported error is the lowest failing source index even when a higher
//! index fails first.

use std::{collections::BTreeSet, num::NonZeroUsize, time::Duration};

use rstest::rstest;

use crate::test_utils::self_failing_source::{SelfFailingConfig, SelfFailingSource};
use crate::test_utils::{NumericTestSource, with_rayon_pool};
use crate::{ChutoroError, DataSource, DataSourceError, MetricDescriptor};

use super::super::{CoreDistanceInputs, compute_core_distances};
use super::core_distance_support::build_fixture_index;

/// Point count of the real-search fixture.
const POINT_COUNT: usize = 12;

/// Query whose search is held back until the later failure has been observed.
const EARLY_FAILURE: usize = 3;

/// Query that fails ahead of [`EARLY_FAILURE`] when searches run concurrently.
const LATE_FAILURE: usize = 11;

/// Upper bound on waiting for the late failure.
///
/// A timeout falls through so the error assertion still runs and the ordering
/// witness fails with its own message instead of hanging the suite.
const ORDERING_WAIT: Duration = Duration::from_secs(5);

#[rstest]
#[case::single_thread(1)]
#[case::eight_threads(8)]
fn real_search_failure_reports_the_lowest_failing_query(#[case] threads: usize) {
    let data: Vec<f32> = (0..POINT_COUNT)
        .map(|point| f32::from(u8::try_from(point).expect("point indices fit in u8")))
        .collect();
    let build_source = NumericTestSource::new("self-fail", data.clone())
        .using_metric_descriptor(MetricDescriptor::new("self-fail:build"));
    let (index, ef) = build_fixture_index(&build_source).expect("fixture index must build");
    let inputs = CoreDistanceInputs::new(
        build_source.len(),
        NonZeroUsize::new(2).expect("two is non-zero"),
        ef,
    );

    // A descriptor per thread count keeps the clean trial off the index build's
    // cache entries, so both trials run concurrent searches on a cold cache.
    let clean_source = NumericTestSource::new("self-fail", data.clone())
        .using_metric_descriptor(MetricDescriptor::new(format!("self-fail:clean-{threads}")));
    let clean = with_rayon_pool(threads, || {
        compute_core_distances(&clean_source, &index, &inputs)
    })
    .expect("thread pool must build")
    .expect("clean trial must succeed");
    assert_eq!(clean.len(), POINT_COUNT, "thread count {threads}");

    // Distinct metric descriptors give each trial a fresh distance cache, so
    // neither trial can be answered from the other trial's cache entries.
    for trial in ["a", "b"] {
        let descriptor = format!("self-fail:trial-{threads}-{trial}");
        // Only a pool with a second worker may wait; a one-thread pool would
        // wait for a failure it is itself holding back.
        let ordering_wait = (threads > 1).then_some(ORDERING_WAIT);
        let failing_source = SelfFailingSource::new(
            NumericTestSource::new("self-fail", data.clone())
                .using_metric_descriptor(MetricDescriptor::new(descriptor.clone())),
            SelfFailingConfig {
                failing: vec![EARLY_FAILURE, LATE_FAILURE],
                early_failure: EARLY_FAILURE,
                late_failure: LATE_FAILURE,
                ordering_wait,
            },
        );
        failing_source.enable_failures();

        let error = with_rayon_pool(threads, || {
            compute_core_distances(&failing_source, &index, &inputs)
        })
        .expect("thread pool must build")
        .expect_err("a rejected self-pair must fail the stage");

        assert!(
            matches!(
                error,
                ChutoroError::DataSource {
                    error: DataSourceError::OutOfBounds {
                        index: EARLY_FAILURE
                    },
                    ..
                }
            ),
            "trial {descriptor} with {threads} threads must report the lowest failing query, \
             got {error:?}"
        );
        assert_eq!(
            failing_source.served_queries(),
            (0..POINT_COUNT).collect::<BTreeSet<_>>(),
            "trial {descriptor} with {threads} threads must search every point even after a failure"
        );
        if threads > 1 {
            failing_source.assert_rejected_in_reverse_order();
        }
    }
}
