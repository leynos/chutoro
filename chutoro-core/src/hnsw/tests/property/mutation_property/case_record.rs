//! Per-case record for the weekly mutation lane (#332).
//!
//! A forked proptest child runs many cases and can be killed in any of them, so
//! each fact is appended to a file as soon as it is known. Nothing is synced:
//! completed writes survive `SIGKILL`. With no directory configured the
//! recorder does nothing. The files in the directory are:
//!
//! - `last-case.json`: input of the last case started (see `case_input`).
//! - `phases.log`: progress of that case, ending in `done` once it completes.
//!   Each line holds the time in milliseconds since the epoch, the peak memory
//!   in KiB (or `unknown`) and the phase, so a stopped case can be measured.
//! - `cases.jsonl`: one line for each completed case.
//! - `failure-seen`: present once a case failed or was interrupted, so later
//!   cases are marked as shrinking.
//!
//! Scope: the HNSW mutation property only. One directory serves one process at
//! a time.

use std::{
    fmt,
    io::{self, Write as _},
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use cap_std::{
    ambient_authority,
    fs_utf8::{Dir, OpenOptions, camino::Utf8PathBuf},
};
use mockable::Env;
use proptest::test_runner::{TestCaseError, TestCaseResult};

use super::case_input::{LAST_CASE_FILE, encode};
use crate::hnsw::tests::property::types::{HnswFixture, MutationPlan};

/// Environment variable naming the record directory; unset disables recording.
pub(in crate::hnsw::tests::property) const CASE_RECORD_DIR_ENV_KEY: &str =
    "CHUTORO_HNSW_CASE_RECORD_DIR";
const PHASE_FILE: &str = "phases.log";
const OUTCOME_FILE: &str = "cases.jsonl";
const FAILURE_FILE: &str = "failure-seen";
const SAVING_INPUT: &str = "saving input";
const COMPLETE: &str = "done";

/// A step of one case, recorded as it is entered.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Build,
    BootstrapInvariants,
    Operation(usize),
    Invariants(usize),
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build => f.write_str("build"),
            Self::BootstrapInvariants => f.write_str("invariants bootstrap"),
            Self::Operation(step) => write!(f, "operation {step}"),
            Self::Invariants(step) => write!(f, "invariants {step}"),
        }
    }
}

/// Records cases into a directory, or does nothing when it has none.
pub(in crate::hnsw::tests::property) struct CaseRecorder {
    directory: Option<Utf8PathBuf>,
}

impl CaseRecorder {
    /// A recorder that writes nothing.
    pub(super) const fn disabled() -> Self {
        Self { directory: None }
    }

    /// Reads the record directory from `env`; an empty value disables it.
    pub(in crate::hnsw::tests::property) fn from_env(env: &dyn Env) -> Self {
        let directory = env
            .string(CASE_RECORD_DIR_ENV_KEY)
            .filter(|value| !value.is_empty())
            .map(Utf8PathBuf::from);
        Self { directory }
    }

    /// Runs `evaluate` on one case, recording its input, duration and outcome.
    ///
    /// A record that cannot be written fails the case.
    pub(super) fn evaluate(
        &self,
        fixture: &HnswFixture,
        plan: &MutationPlan,
        evaluate: impl FnOnce() -> TestCaseResult,
    ) -> TestCaseResult {
        if self.directory.is_none() {
            return evaluate();
        }
        let after_failure = self.begin(fixture, plan)?;
        let started = Instant::now();
        // A panic is a failure to proptest, so record it as one and re-raise.
        let outcome = catch_unwind(AssertUnwindSafe(evaluate));
        let label = match &outcome {
            Ok(Ok(())) => "passed",
            Ok(Err(TestCaseError::Reject(_))) => "rejected",
            Ok(Err(TestCaseError::Fail(_))) | Err(_) => "failed",
        };
        let recorded = self.complete(label, started.elapsed(), after_failure);
        match outcome {
            Ok(result) => match recorded {
                Ok(()) => result,
                Err(err) => Err(TestCaseError::fail(format!(
                    "{err}; unrecorded case result: {result:?}"
                ))),
            },
            Err(panic) => {
                if let Err(err) = recorded {
                    tracing::error!(%err, "panicking case was not recorded");
                }
                resume_unwind(panic)
            }
        }
    }

    /// Restarts the phase log and replaces the last-case input. Returns whether
    /// an earlier case failed or was interrupted.
    ///
    /// The log restarts first. A run killed before the input is replaced then
    /// reports `saving input`, never the previous case's phase beside a new input.
    pub(super) fn begin(
        &self,
        fixture: &HnswFixture,
        plan: &MutationPlan,
    ) -> Result<bool, TestCaseError> {
        self.write("start a case", |dir| {
            let was_interrupted = dir.try_exists(PHASE_FILE)?
                && !dir
                    .read_to_string(PHASE_FILE)?
                    .trim_end()
                    .ends_with(COMPLETE);
            if was_interrupted {
                dir.write(FAILURE_FILE, "")?;
            }
            dir.write(PHASE_FILE, progress_line(&SAVING_INPUT))?;
            let temporary = format!("{LAST_CASE_FILE}.tmp");
            dir.write(&temporary, encode(fixture, plan)?)?;
            dir.rename(&temporary, dir, LAST_CASE_FILE)?;
            append(dir, PHASE_FILE, &progress_line(&"started"))?;
            dir.try_exists(FAILURE_FILE)
        })
        .map(Option::unwrap_or_default)
    }

    /// Appends the phase a case is entering.
    pub(super) fn enter(&self, phase: Phase) -> Result<(), TestCaseError> {
        self.write("record a phase", |dir| {
            append(dir, PHASE_FILE, &progress_line(&phase))
        })
        .map(drop)
    }

    fn complete(
        &self,
        outcome: &str,
        elapsed: Duration,
        after_failure: bool,
    ) -> Result<(), TestCaseError> {
        let line = serde_json::json!({
            "outcome": outcome,
            "elapsed_us": elapsed.as_micros(),
            "after_failure": after_failure,
            "peak_rss_kib": peak_rss_kib(),
        });
        self.write("record an outcome", |dir| {
            if outcome == "failed" {
                dir.write(FAILURE_FILE, "")?;
            }
            append(dir, OUTCOME_FILE, &format!("{line}\n"))?;
            append(dir, PHASE_FILE, &progress_line(&COMPLETE))
        })
        .map(drop)
    }

    /// Applies `action` to the record directory, if one is configured.
    fn write<T>(
        &self,
        purpose: &str,
        action: impl FnOnce(&Dir) -> io::Result<T>,
    ) -> Result<Option<T>, TestCaseError> {
        let Some(path) = &self.directory else {
            return Ok(None);
        };
        Dir::create_ambient_dir_all(path, ambient_authority())
            .and_then(|()| Dir::open_ambient_dir(path, ambient_authority()))
            .and_then(|dir| action(&dir))
            .map(Some)
            .map_err(|err| {
                TestCaseError::fail(format!("case record: cannot {purpose} in {path}: {err}"))
            })
    }
}

/// One progress line. A clock before the epoch reads as zero.
fn progress_line(phase: &dyn fmt::Display) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let peak = peak_rss_kib().map_or_else(|| "unknown".to_owned(), |peak| peak.to_string());
    format!("{millis} {peak} {phase}\n")
}

fn append(dir: &Dir, name: &str, text: &str) -> io::Result<()> {
    let mut options = OpenOptions::new();
    options.append(true).create(true);
    dir.open_with(name, &options)?.write_all(text.as_bytes())
}

/// Peak resident memory of this process so far, where Linux reports it.
fn peak_rss_kib() -> Option<u64> {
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
#[path = "case_record_tests.rs"]
pub(super) mod tests;
