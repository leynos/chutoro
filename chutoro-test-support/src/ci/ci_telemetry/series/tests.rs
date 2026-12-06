//! Tests for series selection.

use proptest::prelude::*;

use super::*;
use crate::ci::ci_telemetry::observation::LaneIdentity;
use crate::ci::ci_telemetry::rest::Run;
use crate::ci::ci_telemetry::schema::Event;
use crate::ci::ci_telemetry::time::parse_rfc3339_utc_nanos;

fn observation(run_id: u64, created_at: &str, job: &str) -> Observation {
    let run = Run {
        id: run_id,
        name: "CI".to_owned(),
        event: "pull_request".to_owned(),
        run_attempt: 1,
        created_at: created_at.to_owned(),
        status: "completed".to_owned(),
        conclusion: Some("success".to_owned()),
    };
    Observation::empty(
        LaneIdentity {
            workflow: "ci.yml",
            workflow_name: "CI",
            job,
            matrix_axis: "none",
            matrix_value: "none",
        },
        &run,
        Event::PullRequest,
    )
}

/// Build a filter with no workflow restriction.
fn filter(job: Option<&str>, now_epoch: i64, window_seconds: u64) -> SeriesFilter {
    SeriesFilter {
        workflow: None,
        job: job.map(str::to_owned),
        now_epoch,
        window_seconds,
    }
}

/// Return the selected run identifiers.
fn selected_ids(observations: &[Observation], filter: &SeriesFilter) -> Vec<u64> {
    select(observations, filter)
        .expect("series must select")
        .into_iter()
        .map(|observation| observation.run_id)
        .collect()
}

#[test]
fn the_window_excludes_older_runs() {
    let old = observation(1, "2026-11-01T00:00:00Z", "build-test");
    let recent = observation(2, "2026-12-03T00:00:00Z", "build-test");
    assert_eq!(
        selected_ids(&[old, recent], &filter(None, 1_796_301_296, 86_400)),
        vec![2]
    );
}

#[test]
fn the_job_filter_is_exact() {
    let build = observation(1, "2026-12-03T00:00:00Z", "build-test");
    let kani = observation(2, "2026-12-03T00:00:00Z", "kani");
    assert_eq!(
        selected_ids(&[build, kani], &filter(Some("kani"), 1_796_301_296, 86_400)),
        vec![2]
    );
}

#[test]
fn fractional_timestamps_sort_chronologically() {
    let whole = observation(1, "2026-12-03T12:00:00Z", "build-test");
    let fractional = observation(2, "2026-12-03T12:00:00.250Z", "build-test");
    assert_eq!(
        selected_ids(&[fractional, whole], &filter(None, 1_796_301_297, 86_400)),
        vec![1, 2]
    );
}

#[test]
fn a_fractional_run_sorts_after_the_whole_second_even_with_a_lower_id() {
    let whole = observation(2, "2026-12-03T12:00:00Z", "build-test");
    let fractional = observation(1, "2026-12-03T12:00:00.250Z", "build-test");
    assert_eq!(
        selected_ids(&[fractional, whole], &filter(None, 1_796_301_296, 86_400)),
        vec![2, 1]
    );
}

#[test]
fn a_future_observation_is_excluded() {
    let future = observation(1, "2026-12-03T12:00:00Z", "build-test");
    assert_eq!(
        selected_ids(&[future], &filter(None, 1_796_000_000, 86_400)),
        Vec::<u64>::new()
    );
}

#[test]
fn a_fractional_observation_after_now_is_excluded() {
    let future = observation(1, "2026-12-03T12:00:00.250Z", "build-test");
    let edge = observation(2, "2026-12-03T12:00:00Z", "build-test");
    assert_eq!(
        selected_ids(&[future, edge], &filter(None, 1_796_299_200, 86_400)),
        vec![2]
    );
}

#[test]
fn an_invalid_timestamp_is_rejected() {
    let bad = observation(1, "yesterday", "build-test");
    let filter = SeriesFilter {
        workflow: None,
        job: None,
        now_epoch: 1_796_301_296,
        window_seconds: 86_400,
    };
    assert_eq!(select(&[bad], &filter), Err(SeriesError::Timestamp));
}

#[test]
fn windows_are_bounded() {
    assert_eq!(parse_window("0h"), Err(SeriesError::Window));
    assert_eq!(parse_window("91d"), Err(SeriesError::Window));
    assert_eq!(parse_window("7x"), Err(SeriesError::Window));
    assert_eq!(parse_window("h"), Err(SeriesError::Window));
}

#[test]
fn window_boundaries_and_overflow_are_rejected() {
    assert_eq!(parse_window("7776000s"), Ok(7_776_000));
    assert_eq!(parse_window("7776001s"), Err(SeriesError::Window));
    assert_eq!(parse_window("2160h"), Ok(7_776_000));
    assert_eq!(parse_window("2161h"), Err(SeriesError::Window));
    assert_eq!(parse_window("90d"), Ok(7_776_000));
    // Integer parsing and multiplication both overflow u64.
    assert_eq!(
        parse_window("18446744073709551616s"),
        Err(SeriesError::Window)
    );
    assert_eq!(
        parse_window("18446744073709551615h"),
        Err(SeriesError::Window)
    );
}

/// Timestamps that straddle the default window on both sides.
const TIMESTAMPS: [&str; 12] = [
    "2025-01-01T00:00:00Z",
    "2026-11-01T00:00:00Z",
    "2026-12-01T00:00:00Z",
    "2026-12-02T12:34:56Z",
    "2026-12-03T00:00:00Z",
    "2026-12-03T11:00:00Z",
    "2026-12-03T12:00:00Z",
    "2026-12-03T12:34:55Z",
    "2026-12-03T12:34:56Z",
    "2026-12-03T12:34:56.250Z",
    "2026-12-03T13:00:00Z",
    "2026-12-04T00:00:00Z",
];

proptest! {
    /// Every positive window within the bound parses; everything else is
    /// rejected.
    #[test]
    fn arbitrary_windows_parse_or_are_rejected(
        amount in 1u64..=7_776_001,
        unit in prop::sample::select(vec!['s', 'h', 'd']),
    ) {
        let multiplier = match unit {
            's' => 1,
            'h' => 3_600,
            _ => 86_400,
        };
        let text = format!("{amount}{unit}");
        match amount.checked_mul(multiplier) {
            Some(seconds) if seconds <= MAX_WINDOW_SECONDS => {
                prop_assert_eq!(parse_window(&text), Ok(seconds));
            }
            _ => {
                prop_assert_eq!(parse_window(&text), Err(SeriesError::Window));
            }
        }
    }

    /// Selection keeps exactly the matching rows in the documented order,
    /// even when the input arrives in an arbitrary order.
    #[test]
    fn selection_is_exactly_the_windowed_rows_in_order(
        rows in prop::collection::vec(0usize..TIMESTAMPS.len(), 1..40),
        window in 1u64..=200_000,
        now_offset in -100_000i64..=100_000,
    ) {
        let observations: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(id, &timestamp)| {
                observation(
                    u64::try_from(id).expect("bound holds"),
                    TIMESTAMPS
                        .get(timestamp)
                        .copied()
                        .expect("generated index selects a timestamp"),
                    "build-test",
                )
            })
            .collect();
        let now = 1_796_301_296 + now_offset;
        let filter = filter(None, now, window);
        let selected = select(&observations, &filter).expect("series must select");
        let cutoff = now.saturating_sub(i64::try_from(window).expect("window is bounded"));

        let mut expected: Vec<_> = observations
            .iter()
            .filter(|observation| {
                let created = parse_rfc3339_utc_nanos(&observation.run_created_at)
                    .expect("generated timestamp must parse");
                created >= (cutoff, 0) && created <= (now, 0)
            })
            .collect();
        expected.sort_by_key(|observation| {
            let created = parse_rfc3339_utc_nanos(&observation.run_created_at)
                .expect("generated timestamp must parse");
            (created, observation.run_id)
        });

        let selected_ids: Vec<_> = selected.iter().map(|observation| observation.run_id).collect();
        let expected_ids: Vec<_> = expected.iter().map(|observation| observation.run_id).collect();
        prop_assert_eq!(selected_ids, expected_ids);
        for observation in selected {
            let created = parse_rfc3339_utc_nanos(&observation.run_created_at)
                .expect("generated timestamp must parse");
            prop_assert!(created >= (cutoff, 0) && created <= (now, 0));
        }
    }
}
