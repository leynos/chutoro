//! Tests for cases that pass, but only after their time limit.

use std::cell::Cell;

use mockable::MockEnv;
use rstest::rstest;

use super::super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE},
    case_store::OUTCOME_FILE,
};
use super::tests::{Scratch, case};
use super::*;

/// proptest fails a case that passes too late, then shrinks it. The recorder
/// must keep that case, although nothing interrupted it. It is built as the
/// property builds it, so this also checks that proptest's limit reaches it.
#[rstest]
#[case::late(1, "failed")]
#[case::unlimited(0, "passed")]
fn case_that_passes_too_late_is_a_failure(#[case] limit_millis: u32, #[case] expected: &str) {
    let scratch = Scratch::new().expect("scratch");
    let directory = scratch.0.to_string();
    let mut env = MockEnv::new();
    env.expect_string().return_once(move |_| Some(directory));
    let config = Config {
        timeout: limit_millis,
        ..Config::default()
    };
    let recorder = CaseRecorder::from_env(&env, &config);
    let (fixture, plan) = case();
    let result = recorder.evaluate(&fixture, &plan, || {
        thread::sleep(Duration::from_millis(5));
        Ok(())
    });
    assert!(result.is_ok(), "{result:?}");
    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    assert!(outcomes.contains(&format!("\"{expected}\"")), "{outcomes}");
    let evidence = scratch.read(LAST_CASE_FILE).expect("input");
    let after_failure = recorder.begin(&fixture, &plan).expect("next case");
    let is_late = expected == "failed";
    assert_eq!(after_failure, is_late);
    let kept = scratch.read(FIRST_FAILURE_FILE).ok();
    assert_eq!(kept, is_late.then_some(evidence));
}

thread_local! {
    static ELAPSED: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    static IS_ENDING: Cell<bool> = const { Cell::new(false) };
}

/// Moves the clock past the limit used below.
fn exceed_limit() {
    ELAPSED.set(Duration::from_secs(1));
}

/// The limit can pass after the recorder has judged a case to be in time: while
/// it writes the outcome, or before proptest checks its own clock. proptest then
/// fails a case whose outcome says that it passed.
#[rstest]
#[case::in_time(false, false)]
#[case::while_writing_the_outcome(true, false)]
#[case::after_returning(false, true)]
fn case_made_late_after_it_was_judged_is_kept(
    #[case] is_late_writing: bool,
    #[case] is_late_returning: bool,
) {
    let scratch = Scratch::new().expect("scratch");
    let probes = Probes {
        now: || SystemTime::UNIX_EPOCH + ELAPSED.get(),
        // The peak is read once the case has been judged, so moving the clock here
        // stands for a slow write.
        process_peak_kib: || {
            if IS_ENDING.get() {
                exceed_limit();
            }
            None
        },
    };
    let recorder = CaseRecorder::new(Some(scratch.0.clone()), probes).with_limit(500);
    let (fixture, plan) = case();
    let result = recorder.evaluate(&fixture, &plan, || {
        IS_ENDING.set(is_late_writing);
        Ok(())
    });
    assert!(result.is_ok(), "{result:?}");
    if is_late_returning {
        exceed_limit();
    }
    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    assert!(outcomes.contains("\"passed\""), "{outcomes}");
    let evidence = scratch.read(LAST_CASE_FILE).expect("input");

    let is_late = is_late_writing || is_late_returning;
    let is_shrinking = recorder.begin(&fixture, &plan).expect("next case");
    assert_eq!(is_shrinking, is_late);
    let kept = scratch.read(FIRST_FAILURE_FILE).ok();
    assert_eq!(kept, is_late.then_some(evidence));
}
