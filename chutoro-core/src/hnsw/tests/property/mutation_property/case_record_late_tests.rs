//! Tests for cases that pass, but only after their time limit.

use std::cell::Cell;

use rstest::rstest;

use super::super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE},
    case_store::OUTCOME_FILE,
};
use super::tests::{Scratch, case};
use super::*;

/// proptest fails a case that passes too late, then shrinks it. The recorder
/// must keep that case, although nothing interrupted it.
#[rstest]
#[case::late(1, "failed")]
#[case::unlimited(0, "passed")]
fn case_that_passes_too_late_is_a_failure(#[case] limit_millis: u32, #[case] expected: &str) {
    let scratch = Scratch::new().expect("scratch");
    let recorder = scratch.recorder().with_limit(limit_millis);
    let (fixture, plan) = case();
    let result = recorder.evaluate(&fixture, &plan, || {
        thread::sleep(Duration::from_millis(5));
        Ok(())
    });
    assert!(result.is_ok(), "{result:?}");
    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    assert!(outcomes.contains(&format!("\"{expected}\"")), "{outcomes}");
    let after_failure = recorder.begin(&fixture, &plan).expect("next case");
    assert_eq!(after_failure, expected == "failed");
}

thread_local! {
    static IS_ENDING: Cell<bool> = const { Cell::new(false) };
    static LATENESS: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// The time limit can pass while the outcome is being written, after the
/// recorder has judged the case to be in time. proptest then still fails it.
#[test]
fn case_made_late_by_its_own_outcome_is_kept() {
    let scratch = Scratch::new().expect("scratch");
    let recorder = CaseRecorder {
        probes: Probes {
            now: || SystemTime::UNIX_EPOCH + LATENESS.get(),
            // The peak is read once the case has been judged, so advancing the
            // clock here stands for a slow write.
            process_peak_kib: || {
                if IS_ENDING.get() {
                    LATENESS.set(Duration::from_secs(1));
                }
                None
            },
        },
        ..scratch.recorder().with_limit(500)
    };
    let (fixture, plan) = case();
    let result = recorder.evaluate(&fixture, &plan, || {
        IS_ENDING.set(true);
        Ok(())
    });
    assert!(result.is_ok(), "{result:?}");
    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    assert!(outcomes.contains("\"passed\""), "{outcomes}");
    let evidence = scratch.read(LAST_CASE_FILE).expect("input");

    let is_shrinking = recorder.begin(&fixture, &plan).expect("next case");
    assert!(is_shrinking, "the late case was not marked");
    assert_eq!(scratch.read(FIRST_FAILURE_FILE).expect("kept"), evidence);
}
