//! Tests for how a replay ends, and that it leaves the record alone.

use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use rstest::rstest;

use super::super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE, encode},
    case_record::tests::{Scratch, case},
};
use super::*;

/// Every file of a record with its content.
fn contents(dir: &Dir) -> BTreeMap<String, String> {
    dir.entries()
        .expect("entries")
        .map(|entry| {
            let name = entry.and_then(|found| found.file_name()).expect("name");
            let content = dir.read_to_string(&name).expect("content");
            (name, content)
        })
        .collect()
}

/// The real evaluator runs here, so this also shows that it writes nothing when
/// it is not observed.
#[rstest]
#[case::last_case(1, LAST_CASE_FILE)]
#[case::first_failure(2, FIRST_FAILURE_FILE)]
fn replay_leaves_the_record_as_it_was(#[case] interrupted: usize, #[case] file: &str) {
    let scratch = Scratch::new().expect("scratch");
    let (mut fixture, plan) = case();
    fixture.vectors = vec![vec![0.0], vec![1.0], vec![2.0]];
    let recorder = scratch.recorder();
    for _ in 0..interrupted {
        recorder.begin(&fixture, &plan).expect("record");
    }
    let dir = scratch.open().expect("open");
    let recorded = contents(&dir);
    assert!(recorded.contains_key(file), "{recorded:?}");
    let expected = ReplayReport {
        passed: REPLAY_ATTEMPTS,
        rejected: 0,
    };
    assert_eq!(replay(&dir, REPLAY_LIMIT), Ok(expected));
    assert_eq!(contents(&dir), recorded);
}

#[rstest]
#[case::missing(None, "cannot read")]
#[case::malformed(Some("{\"vectors\": ["), "malformed")]
fn unreadable_record_fails_the_replay(#[case] content: Option<&str>, #[case] expected: &str) {
    let scratch = Scratch::new().expect("scratch");
    let dir = scratch.open().expect("open");
    if let Some(text) = content {
        dir.write(LAST_CASE_FILE, text).expect("write");
    }
    let message = replay(&dir, REPLAY_LIMIT).expect_err("replay must fail");
    assert!(message.contains(expected), "{message}");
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
    let dir = scratch.open().expect("open");
    let result = replay_with(&dir, REPLAY_LIMIT, move |replayed, replayed_plan| {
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
    let dir = scratch.open().expect("open");
    let result = replay_with(&dir, Duration::from_millis(50), move |_, _| {
        let _closed = stalled.recv();
        Ok(())
    });
    let error = result.expect_err("replay must stop");
    assert!(error.contains("did not finish within 50ms"), "{error}");
    drop(release);
}
