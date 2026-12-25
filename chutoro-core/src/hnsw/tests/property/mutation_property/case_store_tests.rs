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
    assert!(!store.start_case(b"stalled").expect("first case"));
    reading(1_200, 30);
    store.enter(&"operation 3").expect("phase");
    let log = "1000 10 saving input\n1000 10 started\n1200 30 operation 3\n";
    assert_eq!(scratch.read(PHASE_FILE).expect("log"), log);

    reading(11_000, 900);
    assert!(store.start_case(b"candidate").expect("second case"));
    reading(11_004, 900);
    store
        .finish_case(&Outcome {
            label: "passed",
            elapsed: Duration::from_millis(4),
            after_failure: true,
            process_peak_kib: Some(900),
        })
        .expect("finish");
    assert!(store.start_case(b"another candidate").expect("third case"));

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

/// A later failure is a smaller form of the first, so it replaces nothing.
#[test]
fn only_the_first_failed_case_is_set_aside() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    for (label, input) in [("passed", "a"), ("failed", "b"), ("failed", "c")] {
        store.start_case(input.as_bytes()).expect("start");
        assert!(scratch.read(FIRST_FAILURE_FILE).is_err() || input == "c");
        let outcome = Outcome {
            label,
            elapsed: Duration::ZERO,
            after_failure: false,
            process_peak_kib: None,
        };
        store.finish_case(&outcome).expect("finish");
    }
    store.start_case(b"d").expect("start");
    assert_eq!(scratch.read(FIRST_FAILURE_FILE).expect("kept"), "b");
}

#[rstest]
#[case::completed("5 7 started\n6 8 done\n", None)]
#[case::running("5 7 started\n6 8 operation 0\n", Some((Some(5), Some(8))))]
#[case::unknown_peak("5 unknown started\n", Some((Some(5), None)))]
#[case::completion_cut_short("5 7 started\n6 8 done", Some((Some(5), Some(7))))]
#[case::empty("", Some((None, None)))]
fn interruption_is_read_from_complete_lines(
    #[case] log: &str,
    #[case] expected: Option<(Option<u64>, Option<u64>)>,
) {
    let found = Interrupted::find(log).map(|case| (case.began, case.process_peak_kib));
    assert_eq!(found, expected);
}

/// Truncating the log in place can block on the disk for most of a second.
#[test]
fn restarting_the_phase_log_does_not_truncate_the_old_one() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, FIXED).expect("store");
    reading(1, 10);
    store.start_case(b"first").expect("first case");
    let written = scratch.read(PHASE_FILE).expect("first log");
    let mut old = store.dir.open(PHASE_FILE).expect("old log");
    reading(2, 20);
    store.start_case(b"second").expect("second case");
    let mut text = String::new();
    io::Read::read_to_string(&mut old, &mut text).expect("read the old log");
    assert_eq!(text, written);
}
