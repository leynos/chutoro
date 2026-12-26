//! What to make of the last recorded case before the next one replaces it.
//!
//! A case can be interrupted at any write, or fail after its outcome says that
//! it passed. This module holds the rule for spotting both and for setting the
//! first such case aside. `case_store` reads and writes the files.

use std::{io, time::Duration};

use super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE},
    case_log::{LoggedCase, Outcome, has_outcome},
    case_store::{CaseStore, FIRST_FAILURE_PHASE_FILE, OUTCOME_FILE, PHASE_FILE},
};

/// What the process starting a case knows about the case before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreviousCase {
    /// proptest judged it as its outcome says.
    AsRecorded,
    /// proptest may have failed it whatever its outcome says.
    MayHaveFailed,
}

/// Settles the case before the next one, if there was one. Call this before
/// [`CaseStore::start_case`], which replaces that case's input and progress.
///
/// It appends an `interrupted` outcome if the case never ended. It marks a
/// failure if the case was interrupted or `previous` leaves it in doubt. Once
/// a failure is marked, it sets the first such case aside. Stopping part way
/// is safe: the next call finishes the work and counts nothing twice.
///
/// A record that contradicts itself is an error, and is left as it was.
pub(super) fn settle_previous(store: &CaseStore, previous: PreviousCase) -> io::Result<()> {
    let Some(log) = store.read_if_present(PHASE_FILE)? else {
        return Ok(());
    };
    let case =
        LoggedCase::parse(&log).map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
    record_if_interrupted(store, &case)?;
    if previous == PreviousCase::MayHaveFailed {
        store.mark_failure()?;
    }
    if store.has_failure()? && !store.exists(FIRST_FAILURE_PHASE_FILE)? {
        keep_first_failure(store, &log)?;
    }
    Ok(())
}

/// Records `case` if it never ended. Its time runs until now, so it includes
/// starting the process that found it.
fn record_if_interrupted(store: &CaseStore, case: &LoggedCase) -> io::Result<()> {
    let since = store.outcomes_since(case.outcomes_before)?;
    if !since.is_empty() && !since.ends_with('\n') {
        // End a line cut short, so that it spoils no other.
        store.append(OUTCOME_FILE, "\n")?;
    }
    if has_outcome(&since) {
        return Ok(());
    }
    let elapsed = store.reading().millis.saturating_sub(case.began);
    let after_failure = store.has_failure()?;
    store.mark_failure()?;
    let interrupted = Outcome {
        label: "interrupted",
        elapsed: Duration::from_millis(elapsed),
        after_failure,
        process_peak_kib: case.process_peak_kib,
    };
    store.append(OUTCOME_FILE, &interrupted.line())
}

/// Sets the case described by `log` aside. The log is written last, so its
/// presence means that both files are in place.
fn keep_first_failure(store: &CaseStore, log: &str) -> io::Result<()> {
    if let Some(input) = store.read_if_present(LAST_CASE_FILE)? {
        store.replace(FIRST_FAILURE_FILE, input.as_bytes())?;
    }
    store.replace(FIRST_FAILURE_PHASE_FILE, log.as_bytes())
}

#[cfg(test)]
#[path = "case_recovery_tests.rs"]
mod tests;
