//! Per-case record for the weekly mutation lane (#332).
//!
//! A forked proptest child runs many cases and can be killed in any of them, so
//! the recorder writes each fact as soon as it is known. `case_store` describes
//! the files. With no directory configured the recorder does nothing.
//!
//! proptest judges a case after the recorder has written its outcome, so a case
//! recorded as passed can still fail. The next case therefore looks back and sets
//! the last one aside if proptest may have failed it:
//!
//! - in a new process, because proptest starts another only once a child has
//!   crashed or been killed for exceeding its limit; and
//! - in the same process, if the time around the last case exceeded the limit.
//!
//! Scope: the HNSW mutation property only. One directory serves one run, and one
//! process at a time.

use std::{
    cell::Cell,
    io,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    thread,
    time::{Duration, SystemTime},
};

use cap_std::fs_utf8::camino::Utf8PathBuf;
use mockable::Env;
use proptest::test_runner::{Config, TestCaseError, TestCaseResult};

use super::{
    case_input::encode,
    case_log::Outcome,
    case_recovery::{PreviousCase, settle_previous},
    case_store::CaseStore,
    phase::{Phase, PhaseObserver},
    probes::Probes,
};
use crate::hnsw::tests::property::types::{HnswFixture, MutationPlan};

/// Environment variable naming the record directory; unset disables recording.
pub(in crate::hnsw::tests::property) const CASE_RECORD_DIR_ENV_KEY: &str =
    "CHUTORO_HNSW_CASE_RECORD_DIR";

/// Records cases into a directory, or does nothing when it has none.
pub(in crate::hnsw::tests::property) struct CaseRecorder {
    directory: Option<Utf8PathBuf>,
    probes: Probes,
    limit: Option<Duration>,
    /// When this process last left a case, or else created the recorder.
    idle_since: Cell<SystemTime>,
    /// `idle_since` as it was when the last case began. proptest's own timing of
    /// that case cannot have started earlier.
    last_case_after: Cell<Option<SystemTime>>,
}

impl CaseRecorder {
    /// Reads the record directory from `env`; an empty value disables it. The time
    /// limit comes from `config`, which must be the one that runs the cases.
    pub(in crate::hnsw::tests::property) fn from_env(env: &dyn Env, config: &Config) -> Self {
        let directory = env
            .string(CASE_RECORD_DIR_ENV_KEY)
            .filter(|value| !value.is_empty())
            .map(Utf8PathBuf::from);
        Self::new(directory, Probes::SYSTEM).with_limit(config.timeout())
    }

    /// Creates a recorder without a time limit.
    fn new(directory: Option<Utf8PathBuf>, probes: Probes) -> Self {
        Self {
            directory,
            probes,
            limit: None,
            idle_since: Cell::new((probes.now)()),
            last_case_after: Cell::new(None),
        }
    }

    /// Sets the time a case may take, in milliseconds; zero means no limit.
    ///
    /// This must be proptest's own limit. proptest fails a case that passes too
    /// late, and the recorder cannot see that verdict, so it applies the same
    /// rule to label the case and to know which one to keep.
    fn with_limit(self, millis: u32) -> Self {
        let limit = (millis > 0).then(|| Duration::from_millis(millis.into()));
        Self { limit, ..self }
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
        // proptest's limit covers recording too, so the clock starts before it.
        let started = (self.probes.now)();
        let after_failure = self.begin(fixture, plan)?;
        // A panic is a failure to proptest, so record it as one and re-raise.
        let outcome: thread::Result<TestCaseResult> = catch_unwind(AssertUnwindSafe(evaluate));
        let elapsed = self.elapsed_since(started);
        let recorded = self.complete(&Outcome {
            label: label(&outcome, self.is_late(elapsed)),
            elapsed,
            after_failure,
            process_peak_kib: (self.probes.process_peak_kib)(),
        });
        self.idle_since.set((self.probes.now)());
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

    fn elapsed_since(&self, started: SystemTime) -> Duration {
        (self.probes.now)()
            .duration_since(started)
            .unwrap_or_default()
    }

    fn is_late(&self, elapsed: Duration) -> bool {
        self.limit.is_some_and(|limit| elapsed > limit)
    }

    /// Decides whether proptest may have failed the last case unseen.
    ///
    /// proptest times a case from after the one before it returned until before the
    /// next begins. That wider span is measured here, so no late case is missed.
    fn judge_previous(&self) -> PreviousCase {
        match self.last_case_after.get() {
            Some(after) if !self.is_late(self.elapsed_since(after)) => PreviousCase::AsRecorded,
            _ => PreviousCase::MayHaveFailed,
        }
    }

    /// Settles the last case, then records the start of this one. Returns whether
    /// an earlier case failed, may have failed or was interrupted.
    pub(super) fn begin(
        &self,
        fixture: &HnswFixture,
        plan: &MutationPlan,
    ) -> Result<bool, TestCaseError> {
        let previous = self.judge_previous();
        self.last_case_after.set(Some(self.idle_since.get()));
        self.write("start a case", |store| {
            let input = encode(fixture, plan)?;
            settle_previous(store, previous)?;
            let after_failure = store.has_failure()?;
            store.start_case(&input)?;
            Ok(after_failure)
        })
        .map(Option::unwrap_or_default)
    }

    fn complete(&self, outcome: &Outcome) -> Result<(), TestCaseError> {
        self.write("record an outcome", |store| store.finish_case(outcome))
            .map(drop)
    }

    /// Applies `action` to the record directory, if one is configured.
    fn write<T>(
        &self,
        purpose: &str,
        action: impl FnOnce(&CaseStore) -> io::Result<T>,
    ) -> Result<Option<T>, TestCaseError> {
        let Some(path) = &self.directory else {
            return Ok(None);
        };
        CaseStore::open(path, self.probes)
            .and_then(|store| action(&store))
            .map(Some)
            .map_err(|err| {
                TestCaseError::fail(format!("case record: cannot {purpose} in {path}: {err}"))
            })
    }
}

impl PhaseObserver for CaseRecorder {
    fn enter(&self, phase: Phase) -> Result<(), TestCaseError> {
        self.write("record a phase", |store| store.enter(&phase))
            .map(drop)
    }
}

/// Names an outcome as proptest would judge it.
const fn label(outcome: &thread::Result<TestCaseResult>, is_late: bool) -> &'static str {
    match outcome {
        Ok(Ok(())) if is_late => "failed",
        Ok(Ok(())) => "passed",
        Ok(Err(TestCaseError::Reject(_))) => "rejected",
        Ok(Err(TestCaseError::Fail(_))) | Err(_) => "failed",
    }
}

#[cfg(test)]
#[path = "case_record_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "case_record_process_tests.rs"]
mod process_tests;

#[cfg(test)]
#[path = "case_record_late_tests.rs"]
mod late_tests;
