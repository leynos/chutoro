//! Text formats of the per-case record, without file access.
//!
//! `case_store` owns the files and decides when to write them; this module owns
//! what a line looks like and what a log says. A line is complete once its
//! newline is written, so a last line that was cut short is expected and
//! ignored. Anything else that does not fit the format is an error, because a
//! guess would change which case is counted or set aside.

use std::{fmt, time::Duration};

const OUTCOMES_BEFORE: &str = "outcomes";
const UNKNOWN_PEAK: &str = "unknown";

/// How one case ended.
pub(super) struct Outcome {
    pub(super) label: &'static str,
    pub(super) elapsed: Duration,
    pub(super) after_failure: bool,
    /// Highest process peak read so far, not a peak of this case alone.
    pub(super) process_peak_kib: Option<u64>,
}

impl Outcome {
    /// Formats the line that ends a case.
    pub(super) fn line(&self) -> String {
        let outcome = serde_json::json!({
            "outcome": self.label,
            "elapsed_us": self.elapsed.as_micros(),
            "after_failure": self.after_failure,
            "process_peak_kib": self.process_peak_kib,
        });
        format!("{outcome}\n")
    }
}

/// Reports whether `outcomes` holds a whole outcome.
///
/// An outcome that lacks only its newline counts. One cut short does not, even
/// if an earlier recovery ended its line and then stopped.
pub(super) fn has_outcome(outcomes: &str) -> bool {
    outcomes.lines().any(|line| {
        serde_json::from_str::<serde_json::Value>(line).is_ok_and(|value| value.is_object())
    })
}

/// A clock and memory reading, taken as a case enters a phase.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reading {
    /// Milliseconds since the epoch.
    pub(super) millis: u64,
    pub(super) process_peak_kib: Option<u64>,
}

impl Reading {
    /// Formats the line for a case entering `phase`.
    pub(super) fn progress_line(&self, phase: &dyn fmt::Display) -> String {
        let peak = self
            .process_peak_kib
            .map_or_else(|| UNKNOWN_PEAK.to_owned(), |peak| peak.to_string());
        format!("{} {peak} {phase}\n", self.millis)
    }
}

/// Formats the line that opens a phase log.
pub(super) fn header(outcomes_before: usize) -> String {
    format!("{OUTCOMES_BEFORE} {outcomes_before}\n")
}

/// Why a phase log cannot be read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(super) enum MalformedLog {
    #[error("malformed phase log: it does not open with an outcome count: {0:?}")]
    Header(String),
    #[error("malformed phase log: no phase follows the outcome count")]
    NoPhase,
    #[error("malformed phase log: not a time, a memory peak and a phase: {0:?}")]
    Progress(String),
}

/// What a phase log shows of its case.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct LoggedCase {
    /// Length of `cases.jsonl` when the case began.
    pub(super) outcomes_before: usize,
    /// Milliseconds since the epoch.
    pub(super) began: u64,
    pub(super) process_peak_kib: Option<u64>,
}

impl LoggedCase {
    /// Reads `log`, ignoring a last line that was cut short.
    ///
    /// The header and the first phase are written together, so a log without
    /// both is malformed, not cut short.
    pub(super) fn parse(log: &str) -> Result<Self, MalformedLog> {
        let complete = log.rsplit_once('\n').map_or("", |(lines, _)| lines);
        let mut lines = complete.lines();
        let outcomes_before = parse_header(lines.next().unwrap_or_default())?;
        let first = parse_progress(lines.next().ok_or(MalformedLog::NoPhase)?)?;
        let process_peak_kib = lines.try_fold(first.process_peak_kib, |peak, line| {
            parse_progress(line).map(|reading| peak.max(reading.process_peak_kib))
        })?;
        Ok(Self {
            outcomes_before,
            began: first.millis,
            process_peak_kib,
        })
    }
}

fn parse_header(line: &str) -> Result<usize, MalformedLog> {
    line.strip_prefix(OUTCOMES_BEFORE)
        .and_then(|rest| rest.strip_prefix(' '))
        .and_then(|length| length.parse().ok())
        .ok_or_else(|| MalformedLog::Header(line.to_owned()))
}

fn parse_progress(line: &str) -> Result<Reading, MalformedLog> {
    let malformed = || MalformedLog::Progress(line.to_owned());
    let mut columns = line.splitn(3, ' ');
    let mut column = || columns.next().ok_or_else(malformed);
    let (millis, peak, _phase) = (column()?, column()?, column()?);
    let process_peak_kib = if peak == UNKNOWN_PEAK {
        None
    } else {
        Some(peak.parse().map_err(|_| malformed())?)
    };
    Ok(Reading {
        millis: millis.parse().map_err(|_| malformed())?,
        process_peak_kib,
    })
}

#[cfg(test)]
#[path = "case_log_tests.rs"]
mod tests;
