//! Tests for the record's files, with a clock and memory reading under control.

use std::cell::Cell;

use rstest::rstest;

use super::super::case_record::tests::Scratch;
use super::*;

thread_local! {
    static NOW_MILLIS: Cell<u64> = const { Cell::new(0) };
    static PEAK_KIB: Cell<Option<u64>> = const { Cell::new(None) };
}

const FIXED: Probes = Probes {
    now: || UNIX_EPOCH + Duration::from_millis(NOW_MILLIS.get()),
    process_peak_kib: || PEAK_KIB.get(),
};

/// Sets the time and the process peak that the next readings return.
fn reading(millis: u64, peak: u64) {
    NOW_MILLIS.set(millis);
    PEAK_KIB.set(Some(peak));
}

fn outcomes(scratch: &Scratch) -> Vec<serde_json::Value> {
    let lines = scratch.read(OUTCOME_FILE).expect("outcomes");
    let parsed: Result<_, _> = lines.lines().map(serde_json::from_str).collect();
    parsed.expect("outcome lines")
}

/// Memory that grows after the last phase began is never read, which is why the
/// record calls its value a process peak seen so far, not the case's peak.
#[test]
fn interrupted_case_is_recorded_and_set_aside() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    reading(1_000, 10);
    assert!(
        !store
            .start_case(b"stalled", PreviousCase::AsRecorded)
            .expect("first case")
    );
    reading(1_200, 30);
    store.enter(&"operation 3").expect("phase");
    let log = "outcomes 0\n1000 10 saving input\n1000 10 started\n1200 30 operation 3\n";
    assert_eq!(scratch.read(PHASE_FILE).expect("log"), log);

    reading(11_000, 900);
    assert!(
        store
            .start_case(b"candidate", PreviousCase::AsRecorded)
            .expect("second case")
    );
    reading(11_004, 900);
    store
        .finish_case(&Outcome {
            label: "passed",
            elapsed: Duration::from_millis(4),
            after_failure: true,
            process_peak_kib: Some(900),
        })
        .expect("finish");
    assert!(
        store
            .start_case(b"another candidate", PreviousCase::AsRecorded)
            .expect("third case")
    );

    let interrupted = serde_json::json!({
        "outcome": "interrupted",
        "elapsed_us": 10_000_000,
        "after_failure": false,
        "process_peak_kib": 30,
    });
    let recorded = outcomes(&scratch);
    assert_eq!(recorded.first(), Some(&interrupted));
    assert_eq!(recorded.len(), 2, "{recorded:?}");
    let read = |name| scratch.read(name).expect("record file");
    assert_eq!(read(FIRST_FAILURE_FILE), "stalled");
    assert_eq!(read(FIRST_FAILURE_PHASE_FILE), log);
    assert_eq!(read(LAST_CASE_FILE), "another candidate");
}

/// An outcome is written before proptest judges the case, so it does not settle
/// whether the case failed. Setting it aside must not count it again.
#[rstest]
#[case::judged(PreviousCase::AsRecorded, false)]
#[case::in_doubt(PreviousCase::MayHaveFailed, true)]
fn passed_case_in_doubt_is_set_aside_and_counted_once(
    #[case] previous: PreviousCase,
    #[case] is_kept: bool,
) {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    let first = store.start_case(b"first", PreviousCase::MayHaveFailed);
    assert!(!first.expect("first case"), "no case came before the first");
    store
        .finish_case(&Outcome {
            label: "passed",
            elapsed: Duration::ZERO,
            after_failure: false,
            process_peak_kib: None,
        })
        .expect("finish");
    let is_shrinking = store.start_case(b"next", previous).expect("next case");
    assert_eq!(is_shrinking, is_kept);
    let kept = scratch.read(FIRST_FAILURE_FILE).ok();
    assert_eq!(kept.as_deref(), is_kept.then_some("first"));
    assert_eq!(outcomes(&scratch).len(), 1);
}

/// A later failure is a smaller form of the first, so it replaces nothing.
#[test]
fn only_the_first_failed_case_is_set_aside() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    for (label, input) in [("passed", "a"), ("failed", "b"), ("failed", "c")] {
        store
            .start_case(input.as_bytes(), PreviousCase::AsRecorded)
            .expect("start");
        assert!(scratch.read(FIRST_FAILURE_FILE).is_err() || input == "c");
        let outcome = Outcome {
            label,
            elapsed: Duration::ZERO,
            after_failure: false,
            process_peak_kib: None,
        };
        store.finish_case(&outcome).expect("finish");
    }
    store
        .start_case(b"d", PreviousCase::AsRecorded)
        .expect("start");
    assert_eq!(scratch.read(FIRST_FAILURE_FILE).expect("kept"), "b");
}

/// The outcome is the only write that ends a case, so a kill straight after it
/// must not count the case again, and one during it must still count it once.
#[rstest]
#[case::whole_outcome(0, "", "passed")]
#[case::newline_missing(1, "", "passed")]
#[case::half_an_outcome(40, "", "interrupted")]
#[case::half_an_outcome_ended_by_a_stopped_recovery(40, "\n", "interrupted")]
#[case::no_outcome(usize::MAX, "", "interrupted")]
fn case_stopped_while_ending_counts_once(
    #[case] cut: usize,
    #[case] separator: &str,
    #[case] expected: &str,
) {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    let passed = || Outcome {
        label: "passed",
        elapsed: Duration::ZERO,
        after_failure: false,
        process_peak_kib: None,
    };
    store
        .start_case(b"earlier", PreviousCase::AsRecorded)
        .expect("earlier case");
    store.finish_case(&passed()).expect("earlier outcome");
    store
        .start_case(b"stopped", PreviousCase::AsRecorded)
        .expect("stopped case");
    let earlier = scratch.read(OUTCOME_FILE).expect("earlier outcomes").len();
    store.finish_case(&passed()).expect("outcome");
    let mut text = scratch.read(OUTCOME_FILE).expect("outcomes");
    text.truncate(text.len().saturating_sub(cut).max(earlier));
    text.push_str(separator);
    store
        .dir
        .write(OUTCOME_FILE, &text)
        .expect("cut the outcome");

    for input in ["next", "last"] {
        store
            .start_case(input.as_bytes(), PreviousCase::AsRecorded)
            .expect("later case");
        store.finish_case(&passed()).expect("later outcome");
    }
    let recorded = scratch.read(OUTCOME_FILE).expect("outcomes");
    let labels: Vec<_> = recorded
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|line| line.get("outcome")?.as_str().map(str::to_owned))
        .collect();
    assert_eq!(
        labels,
        ["passed", expected, "passed", "passed"],
        "{recorded}"
    );
}

#[rstest]
#[case::running("outcomes 9\n5 7 started\n6 8 operation 0\n", (9, Some(5), Some(8)))]
#[case::unknown_peak("outcomes 0\n5 unknown started\n", (0, Some(5), None))]
#[case::line_cut_short("outcomes 9\n5 7 started\n6 8 oper", (9, Some(5), Some(7)))]
#[case::empty("", (0, None, None))]
fn case_is_read_from_complete_lines(
    #[case] log: &str,
    #[case] expected: (usize, Option<u64>, Option<u64>),
) {
    let case = LoggedCase::read(log);
    let found = (case.outcomes_before, case.began, case.process_peak_kib);
    assert_eq!(found, expected);
}

/// Truncating the log in place can block on the disk for most of a second.
#[test]
fn restarting_the_phase_log_does_not_truncate_the_old_one() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    reading(1, 10);
    store
        .start_case(b"first", PreviousCase::AsRecorded)
        .expect("first case");
    let written = scratch.read(PHASE_FILE).expect("first log");
    let mut old = store.dir.open(PHASE_FILE).expect("old log");
    reading(2, 20);
    store
        .start_case(b"second", PreviousCase::AsRecorded)
        .expect("second case");
    let mut text = String::new();
    io::Read::read_to_string(&mut old, &mut text).expect("read the old log");
    assert_eq!(text, written);
}
