//! Files of the per-case record, and the readings written into them.
//!
//! `case_record` decides what to record and `case_log` formats and reads the
//! lines. This module owns the files, the order of the writes and the rule for
//! spotting an interrupted case. Each fact is appended as soon as it is known.
//! Nothing is synced, but completed writes survive `SIGKILL`. The files are:
//!
//! - `last-case.json`: input of the last case started (see `case_input`).
//! - `phases.log`: progress of that case. The first line, `outcomes N`, gives the
//!   length of `cases.jsonl` when the case began. Each later line holds the time in milliseconds since the epoch, the peak memory
//!   of the process so far in KiB (or `unknown`), and the phase entered.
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
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use cap_std::{
    ambient_authority,
    fs_utf8::{Dir, OpenOptions, camino::Utf8Path},
};

use super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE},
    case_log::{LoggedCase, Outcome, Reading, has_outcome, header},
};

pub(super) const PHASE_FILE: &str = "phases.log";
pub(super) const OUTCOME_FILE: &str = "cases.jsonl";
pub(super) const FIRST_FAILURE_PHASE_FILE: &str = "first-failure-phases.log";
const FAILURE_FILE: &str = "failure-seen";
const SAVING_INPUT: &str = "saving input";

/// Where a record's clock and memory readings come from.
#[derive(Clone, Copy)]
pub(super) struct Probes {
    pub(super) now: fn() -> SystemTime,
    pub(super) process_peak_kib: fn() -> Option<u64>,
}

impl Probes {
    /// The system clock, and Linux's high-water mark for this process.
    pub(super) const SYSTEM: Self = Self {
        now: SystemTime::now,
        process_peak_kib: linux_process_peak_kib,
    };
}

/// What the process starting a case knows about the case before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreviousCase {
    /// proptest judged it as its outcome says.
    AsRecorded,
    /// proptest may have failed it whatever its outcome says.
    MayHaveFailed,
}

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

    /// Settles the case before the next one, if there was one. Call this before
    /// [`Self::start_case`], which replaces that case's input and progress.
    ///
    /// It appends an `interrupted` outcome if the case never ended. It marks a
    /// failure if the case was interrupted or `previous` leaves it in doubt. Once
    /// a failure is marked, it sets the first such case aside. Stopping part way
    /// is safe: the next call finishes the work and counts nothing twice.
    ///
    /// A record that contradicts itself is an error, and is left as it was.
    pub(super) fn settle_previous(&self, previous: PreviousCase) -> io::Result<()> {
        let Some(log) = self.read_if_present(PHASE_FILE)? else {
            return Ok(());
        };
        let case = LoggedCase::parse(&log)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        self.record_if_interrupted(&case)?;
        if previous == PreviousCase::MayHaveFailed {
            self.mark_failure()?;
        }
        if self.has_failure()? && !self.dir.try_exists(FIRST_FAILURE_PHASE_FILE)? {
            self.keep_first_failure(&log)?;
        }
        Ok(())
    }

    /// Reports whether a settled case failed, may have failed or was interrupted.
    pub(super) fn has_failure(&self) -> io::Result<bool> {
        self.dir.try_exists(FAILURE_FILE)
    }

    /// Restarts the phase log and replaces the last-case input.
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
    fn mark_failure(&self) -> io::Result<()> {
        self.dir.write(FAILURE_FILE, "")
    }

    /// Records `case` if it never ended. Its time runs until now, so it includes
    /// starting the process that found it.
    fn record_if_interrupted(&self, case: &LoggedCase) -> io::Result<()> {
        let since = self.outcomes_since(case.outcomes_before)?;
        if !since.is_empty() && !since.ends_with('\n') {
            // End a line cut short, so that it spoils no other.
            self.append(OUTCOME_FILE, "\n")?;
        }
        if has_outcome(&since) {
            return Ok(());
        }
        let elapsed = self.reading().millis.saturating_sub(case.began);
        let after_failure = self.has_failure()?;
        self.mark_failure()?;
        let interrupted = Outcome {
            label: "interrupted",
            elapsed: Duration::from_millis(elapsed),
            after_failure,
            process_peak_kib: case.process_peak_kib,
        };
        self.append(OUTCOME_FILE, &interrupted.line())
    }

    /// Reads what `cases.jsonl` holds past `length` bytes.
    fn outcomes_since(&self, length: usize) -> io::Result<String> {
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

    /// Sets the case described by `log` aside. The log is written last, so its
    /// presence means that both files are in place.
    fn keep_first_failure(&self, log: &str) -> io::Result<()> {
        if let Some(input) = self.read_if_present(LAST_CASE_FILE)? {
            self.replace(FIRST_FAILURE_FILE, input.as_bytes())?;
        }
        self.replace(FIRST_FAILURE_PHASE_FILE, log.as_bytes())
    }

    fn reading(&self) -> Reading {
        let since_epoch = (self.probes.now)().duration_since(UNIX_EPOCH);
        Reading {
            // A clock before the epoch reads as zero.
            millis: u64::try_from(since_epoch.unwrap_or_default().as_millis()).unwrap_or(u64::MAX),
            process_peak_kib: (self.probes.process_peak_kib)(),
        }
    }

    fn append(&self, name: &str, text: &str) -> io::Result<()> {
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
    fn replace(&self, name: &str, content: &[u8]) -> io::Result<()> {
        let temporary = format!("{name}.tmp");
        self.dir.write(&temporary, content)?;
        self.dir.rename(&temporary, &self.dir, name)
    }

    fn read_if_present(&self, name: &str) -> io::Result<Option<String>> {
        if self.dir.try_exists(name)? {
            self.dir.read_to_string(name).map(Some)
        } else {
            Ok(None)
        }
    }
}

/// Peak resident memory of this process so far, where Linux reports it.
fn linux_process_peak_kib() -> Option<u64> {
    let status = Dir::open_ambient_dir("/proc/self", ambient_authority())
        .and_then(|dir| dir.read_to_string("status"))
        .ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
#[path = "case_store_tests.rs"]
mod tests;
