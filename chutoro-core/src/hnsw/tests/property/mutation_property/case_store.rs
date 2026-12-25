//! Files of the per-case record, and the readings written into them.
//!
//! `case_record` decides what to record; this module owns the file names, the
//! line formats and the rule for spotting an interrupted case. Each fact is
//! appended as soon as it is known. Nothing is synced: completed writes survive
//! `SIGKILL`, and a line is complete once its newline is written. The files are:
//!
//! - `last-case.json`: input of the last case started (see `case_input`).
//! - `phases.log`: progress of that case, ending in `done` once it completes.
//!   Each line holds the time in milliseconds since the epoch, the peak memory
//!   of the process so far in KiB (or `unknown`), and the phase entered.
//! - `cases.jsonl`: one line for each case that completed or was interrupted.
//! - `failure-seen`: present once a case failed or was interrupted, so later
//!   cases are marked as shrinking.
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

use super::case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE};

pub(super) const PHASE_FILE: &str = "phases.log";
pub(super) const OUTCOME_FILE: &str = "cases.jsonl";
pub(super) const FIRST_FAILURE_PHASE_FILE: &str = "first-failure-phases.log";
const FAILURE_FILE: &str = "failure-seen";
const SAVING_INPUT: &str = "saving input";
const COMPLETE: &str = "done";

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

/// How one case ended.
pub(super) struct Outcome {
    pub(super) label: &'static str,
    pub(super) elapsed: Duration,
    pub(super) after_failure: bool,
    /// Highest process peak read so far, not a peak of this case alone.
    pub(super) process_peak_kib: Option<u64>,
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

    /// Restarts the phase log and replaces the last-case input. Returns whether
    /// an earlier case failed or was interrupted.
    ///
    /// The log restarts first. A run killed before the input is replaced then
    /// reports `saving input`, never the previous case's phase beside a new input.
    pub(super) fn start_case(&self, input: &[u8]) -> io::Result<bool> {
        let log = self.read_if_present(PHASE_FILE)?;
        if let Some(case) = log.as_deref().and_then(Interrupted::find) {
            self.record_interruption(&case)?;
        }
        let after_failure = self.dir.try_exists(FAILURE_FILE)?;
        if after_failure && !self.dir.try_exists(FIRST_FAILURE_PHASE_FILE)? {
            self.keep_first_failure(&log.unwrap_or_default())?;
        }
        let restarted = self.progress_line(&SAVING_INPUT);
        self.replace(PHASE_FILE, restarted.as_bytes())?;
        self.replace(LAST_CASE_FILE, input)?;
        self.enter(&"started")?;
        Ok(after_failure)
    }

    /// Appends the phase a case is entering.
    pub(super) fn enter(&self, phase: &dyn fmt::Display) -> io::Result<()> {
        self.append(PHASE_FILE, &self.progress_line(phase))
    }

    /// Appends a case's outcome and ends its phase log.
    pub(super) fn finish_case(&self, outcome: &Outcome) -> io::Result<()> {
        if outcome.label == "failed" {
            self.dir.write(FAILURE_FILE, "")?;
        }
        self.append_outcome(outcome)?;
        self.enter(&COMPLETE)
    }

    /// Records a case that a later one found unfinished. Its time runs until
    /// now, so it includes starting the process that found it.
    fn record_interruption(&self, case: &Interrupted) -> io::Result<()> {
        let now = millis((self.probes.now)());
        let elapsed = case.began.map_or(0, |began| now.saturating_sub(began));
        self.append_outcome(&Outcome {
            label: "interrupted",
            elapsed: Duration::from_millis(elapsed),
            after_failure: self.dir.try_exists(FAILURE_FILE)?,
            process_peak_kib: case.process_peak_kib,
        })?;
        self.dir.write(FAILURE_FILE, "")
    }

    /// Sets the case described by `log` aside. The log is written last, so its
    /// presence means that both files are in place.
    fn keep_first_failure(&self, log: &str) -> io::Result<()> {
        if let Some(input) = self.read_if_present(LAST_CASE_FILE)? {
            self.replace(FIRST_FAILURE_FILE, input.as_bytes())?;
        }
        self.replace(FIRST_FAILURE_PHASE_FILE, log.as_bytes())
    }

    fn append_outcome(&self, outcome: &Outcome) -> io::Result<()> {
        let line = serde_json::json!({
            "outcome": outcome.label,
            "elapsed_us": outcome.elapsed.as_micros(),
            "after_failure": outcome.after_failure,
            "process_peak_kib": outcome.process_peak_kib,
        });
        self.append(OUTCOME_FILE, &format!("{line}\n"))
    }

    fn progress_line(&self, phase: &dyn fmt::Display) -> String {
        let now = millis((self.probes.now)());
        let peak = (self.probes.process_peak_kib)()
            .map_or_else(|| "unknown".to_owned(), |peak| peak.to_string());
        format!("{now} {peak} {phase}\n")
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

/// What a phase log shows of a case that never completed.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Interrupted {
    pub(super) began: Option<u64>,
    pub(super) process_peak_kib: Option<u64>,
}

impl Interrupted {
    /// Reads `log`, returning `None` if its case completed. A last line without
    /// its newline was cut short, so it is ignored.
    pub(super) fn find(log: &str) -> Option<Self> {
        let complete = log.rsplit_once('\n').map_or("", |(lines, _)| lines);
        let mut case = Self::default();
        let mut last_phase = "";
        for line in complete.lines() {
            let mut columns = line.splitn(3, ' ');
            let time = columns.next().and_then(|time| time.parse().ok());
            let peak = columns.next().and_then(|peak| peak.parse().ok());
            case.began = case.began.or(time);
            case.process_peak_kib = case.process_peak_kib.max(peak);
            last_phase = columns.next().unwrap_or_default();
        }
        (last_phase != COMPLETE).then_some(case)
    }
}

/// Milliseconds since the epoch. A clock before the epoch reads as zero.
fn millis(time: SystemTime) -> u64 {
    let since_epoch = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    u64::try_from(since_epoch.as_millis()).unwrap_or(u64::MAX)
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
