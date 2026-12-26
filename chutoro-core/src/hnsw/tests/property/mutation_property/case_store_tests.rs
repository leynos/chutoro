//! Tests for how the record's files are written.

use super::super::case_record::tests::Scratch;
use super::*;

/// Truncating the log in place can block on the disk for most of a second.
#[test]
fn restarting_the_phase_log_does_not_truncate_the_old_one() {
    let scratch = Scratch::new().expect("scratch");
    let store = CaseStore::open(&scratch.0, Probes::SYSTEM).expect("store");
    store.start_case(b"first").expect("first case");
    // The next log lacks this line, so the two differ whatever the clock says.
    store.enter(&"operation 0").expect("phase");
    let written = scratch.read(PHASE_FILE).expect("first log");
    let mut old = store.dir.open(PHASE_FILE).expect("old log");
    store.start_case(b"second").expect("second case");
    let mut text = String::new();
    io::Read::read_to_string(&mut old, &mut text).expect("read the old log");
    assert_eq!(text, written);
}
