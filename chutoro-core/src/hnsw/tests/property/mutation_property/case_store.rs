//! Files of the per-case record.
//!
//! `case_record` decides what to record, `case_log` formats and reads the lines,
//! and `case_recovery` settles the last case before the next one starts. This
//! module owns the files and how each is written. Each fact is appended as soon as it is
//! known. Nothing is synced, but completed writes survive `SIGKILL`. The files are:
//!
//! - `last-case.json`: input of the last case started (see `case_input`).
//! - `phases.log`: progress of that case. The first line, `outcomes N`, gives the
//!   length of `cases.jsonl` when the case began. Each later line holds the time
//!   in milliseconds since the epoch, the peak memory of the process so far in KiB
//!   (or `unknown`), and the phase entered.
//! - `cases.jsonl`: one line for each case that completed or was interrupted. A
//!   case is over once a whole outcome follows the length that its log gives, so
//!   one write both ends the case and records it, and a kill cannot separate the
//!   two. An outcome cut short stays as a line of its own, which ends nothing.
//! - `failure-seen`: present once a case failed, may have failed or was
//!   interrupted, so later cases are marked as shrinking.
//! - `first-failure.json` and `first-failure-phases.log`: the input and progress
//!   of the first such case, set aside before a shrinking candidate replaces them.

use std::{
    fmt,
    io::{self, Write as _},
    time::UNIX_EPOCH,
};

use cap_std::{
    ambient_authority,
    fs_utf8::{Dir, OpenOptions, camino::Utf8Path},
};

use super::{
    case_input::LAST_CASE_FILE,
    case_log::{Outcome, Reading, header},
    probes::Probes,
};

pub(super) const PHASE_FILE: &str = "phases.log";
pub(super) const OUTCOME_FILE: &str = "cases.jsonl";
pub(super) const FIRST_FAILURE_PHASE_FILE: &str = "first-failure-phases.log";
const FAILURE_FILE: &str = "failure-seen";
const SAVING_INPUT: &str = "saving input";

/// An open record directory.
pub(super) struct CaseStore {
    dir: Dir,
    probes: Probes,
}

impl CaseStore {
    /// Opens the record directory at `path`, creating it if needed.
    pub(super) fn open(path: &Utf8Path, probes: Probes) -> io::Result<Self> {
        Dir::create_ambient_dir_all(path, ambient_authority())?;
        let dir = Dir::open_ambient_dir(path, ambient_authority())?;
        Ok(Self { dir, probes })
    }

    /// Reports whether a settled case failed, may have failed or was interrupted.
    pub(super) fn has_failure(&self) -> io::Result<bool> {
        self.exists(FAILURE_FILE)
    }

    /// Restarts the phase log, replaces the last-case input and enters `started`.
    ///
    /// The log restarts first. A run killed before the input is replaced then
    /// reports `saving input`, never the previous case's phase beside a new input.
    pub(super) fn start_case(&self, input: &[u8]) -> io::Result<()> {
        let before = self.outcomes_since(0)?.len();
        let restarted = header(before) + &self.reading().progress_line(&SAVING_INPUT);
        self.replace(PHASE_FILE, restarted.as_bytes())?;
        self.replace(LAST_CASE_FILE, input)?;
        self.enter(&"started")
    }

    /// Appends the phase a case is entering.
    pub(super) fn enter(&self, phase: &dyn fmt::Display) -> io::Result<()> {
        self.append(PHASE_FILE, &self.reading().progress_line(phase))
    }

    /// Appends a case's outcome, which ends the case.
    pub(super) fn finish_case(&self, outcome: &Outcome) -> io::Result<()> {
        if outcome.label == "failed" {
            self.mark_failure()?;
        }
        self.append(OUTCOME_FILE, &outcome.line())
    }

    /// Has the next case set the last one aside and count itself as shrinking.
    pub(super) fn mark_failure(&self) -> io::Result<()> {
        self.dir.write(FAILURE_FILE, "")
    }

    /// Reads what `cases.jsonl` holds past `length` bytes.
    pub(super) fn outcomes_since(&self, length: usize) -> io::Result<String> {
        let outcomes = self.read_if_present(OUTCOME_FILE)?.unwrap_or_default();
        outcomes.get(length..).map(str::to_owned).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{OUTCOME_FILE} is shorter than the {length} bytes that {PHASE_FILE} gives"
                ),
            )
        })
    }

    pub(super) fn reading(&self) -> Reading {
        let since_epoch = (self.probes.now)().duration_since(UNIX_EPOCH);
        Reading {
            // A clock before the epoch reads as zero.
            millis: u64::try_from(since_epoch.unwrap_or_default().as_millis()).unwrap_or(u64::MAX),
            process_peak_kib: (self.probes.process_peak_kib)(),
        }
    }

    pub(super) fn append(&self, name: &str, text: &str) -> io::Result<()> {
        let mut options = OpenOptions::new();
        options.append(true).create(true);
        self.dir
            .open_with(name, &options)?
            .write_all(text.as_bytes())
    }

    /// Replaces `name` whole, so a kill leaves the old content or the new.
    ///
    /// Truncating a file just written can wait for the disk: on a busy XFS volume
    /// that took up to 0.8 s a case, all of it charged to the case's time limit.
    pub(super) fn replace(&self, name: &str, content: &[u8]) -> io::Result<()> {
        let temporary = format!("{name}.tmp");
        self.dir.write(&temporary, content)?;
        self.dir.rename(&temporary, &self.dir, name)
    }

    pub(super) fn exists(&self, name: &str) -> io::Result<bool> {
        self.dir.try_exists(name)
    }

    pub(super) fn read_if_present(&self, name: &str) -> io::Result<Option<String>> {
        if self.exists(name)? {
            self.dir.read_to_string(name).map(Some)
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
#[path = "case_store_tests.rs"]
mod tests;
