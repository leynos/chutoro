//! Tests for the recorded case format and for how a replay ends.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use proptest::prelude::*;
use rstest::rstest;

use super::super::case_record::tests::{Scratch, bits, case};
use super::*;
use crate::hnsw::tests::property::types::MutationOperationSeed;

fn any_params() -> impl Strategy<Value = HnswParamsSeed> {
    any::<(usize, usize, u64, usize, u64)>().prop_map(
        |(max_connections, ef_construction, multiplier, max_level, rng_seed)| HnswParamsSeed {
            max_connections,
            ef_construction,
            level_multiplier: f64::from_bits(multiplier),
            max_level,
            rng_seed,
        },
    )
}

fn any_operation() -> impl Strategy<Value = MutationOperationSeed> {
    prop_oneof![
        any::<u16>().prop_map(|slot_hint| MutationOperationSeed::Add { slot_hint }),
        any::<u16>().prop_map(|slot_hint| MutationOperationSeed::Delete { slot_hint }),
        any_params().prop_map(|params| MutationOperationSeed::Reconfigure { params }),
    ]
}

/// Any case the format can hold, including rows of unequal length and every
/// float bit pattern. The evaluator accepts fewer.
fn any_case() -> impl Strategy<Value = (HnswFixture, MutationPlan)> {
    let any_rows = prop::collection::vec(prop::collection::vec(any::<u32>(), 0..5), 0..5);
    let any_operations = prop::collection::vec(any_operation(), 0..5);
    (any_rows, any_params(), any::<u16>(), any_operations).prop_map(
        |(rows, params, initial_population_hint, operations)| {
            let (mut fixture, _) = case();
            fixture.vectors = rows
                .into_iter()
                .map(|row| row.into_iter().map(f32::from_bits).collect())
                .collect();
            fixture.params = params;
            let plan = MutationPlan {
                initial_population_hint,
                operations,
            };
            (fixture, plan)
        },
    )
}

proptest! {
    #[test]
    fn any_recorded_case_reloads_exactly((fixture, plan) in any_case()) {
        let scratch = Scratch::new().expect("scratch");
        scratch.recorder().begin(&fixture, &plan)?;
        let (loaded, loaded_plan) = load(&scratch.0).expect("reload");
        prop_assert_eq!(bits(&loaded.vectors), bits(&fixture.vectors));
        // `Debug` shows every field. The encoding also shows NaN payloads,
        // which `Debug` and `==` do not.
        prop_assert_eq!(
            format!("{:?}{loaded_plan:?}", loaded.params),
            format!("{:?}{plan:?}", fixture.params)
        );
        prop_assert_eq!(
            encode(&loaded, &loaded_plan).expect("encode"),
            encode(&fixture, &plan).expect("encode")
        );
    }
}

/// How an injected attempt ends.
#[derive(Clone, Copy, Debug)]
enum End {
    Pass,
    Reject,
    Fail,
    Panic,
}

/// `chosen` is how attempt `at` ends; every other attempt ends as `rest`.
#[rstest]
#[case::all_pass(End::Pass, (0, End::Pass), 20, Ok((20, 0)))]
#[case::one_rejected(End::Pass, (3, End::Reject), 20, Ok((19, 1)))]
#[case::all_rejected(End::Reject, (0, End::Pass), 20, Err("every attempt was rejected"))]
#[case::third_fails(End::Pass, (3, End::Fail), 3, Err("attempt 3 of 20 failed: boom"))]
#[case::panics(End::Pass, (2, End::Panic), 2, Err("a replay attempt panicked"))]
fn replay_reports_how_its_attempts_ended(
    #[case] rest: End,
    #[case] (at, chosen): (usize, End),
    #[case] expected_attempts: usize,
    #[case] expected: Result<(usize, usize), &str>,
) {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    scratch.recorder().begin(&fixture, &plan).expect("record");
    let recorded = encode(&fixture, &plan).expect("encode");
    let attempts = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&attempts);
    let result = replay_with(&scratch.0, REPLAY_LIMIT, move |replayed, replayed_plan| {
        let attempt = counter.fetch_add(1, Ordering::SeqCst) + 1;
        if encode(replayed, replayed_plan).expect("encode") != recorded {
            return Err(TestCaseError::fail("not the recorded case"));
        }
        match if attempt == at { chosen } else { rest } {
            End::Pass => Ok(()),
            End::Reject => Err(TestCaseError::reject("unsuitable")),
            End::Fail => Err(TestCaseError::fail("boom")),
            End::Panic => panic!("boom"),
        }
    });
    match expected {
        Ok((passed, rejected)) => assert_eq!(result, Ok(ReplayReport { passed, rejected })),
        Err(message) => {
            let error = result.expect_err("replay must fail");
            assert!(error.contains(message), "{error}");
        }
    }
    assert_eq!(attempts.load(Ordering::SeqCst), expected_attempts);
}

#[test]
fn stalled_replay_stops_at_its_limit() {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    scratch.recorder().begin(&fixture, &plan).expect("record");
    // The attempt waits for this sender, so it stalls until the test ends.
    let (release, stalled) = mpsc::channel::<()>();
    let result = replay_with(&scratch.0, Duration::from_millis(50), move |_, _| {
        let _closed = stalled.recv();
        Ok(())
    });
    let error = result.expect_err("replay must stop");
    assert!(error.contains("did not finish within 50ms"), "{error}");
    drop(release);
}
