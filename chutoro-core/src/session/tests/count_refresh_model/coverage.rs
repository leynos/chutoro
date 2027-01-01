//! Coverage requirements for the count-trigger transition model.
//!
//! The recorder observes model transitions after each operation. Deterministic
//! histories exercise rare failure-and-retry paths, while generated histories
//! add arbitrary bounded sequences to the same aggregate.

use proptest::test_runner::{TestCaseError, TestCaseResult};

use std::collections::BTreeSet;

/// State in the independent natural-number transition model.
#[derive(Clone, Copy, Debug)]
pub(super) struct ModelState {
    /// Constant automatic refresh threshold, when enabled.
    pub(super) threshold: Option<usize>,
    /// Points successfully inserted into the session.
    pub(super) points: usize,
    /// Points represented by the last published snapshot.
    pub(super) published: usize,
    /// Successful automatic refreshes.
    pub(super) automatic: usize,
    /// Successful explicit refreshes.
    pub(super) manual: usize,
}

impl ModelState {
    /// Builds the initial empty state for one fixed policy.
    pub(super) const fn new(threshold: Option<usize>) -> Self {
        Self {
            threshold,
            points: 0,
            published: 0,
            automatic: 0,
            manual: 0,
        }
    }

    /// Returns unpublished points from the model's natural-number state.
    pub(super) const fn backlog(self) -> usize {
        self.points.saturating_sub(self.published)
    }

    /// Applies an append transition using its contract inputs only.
    pub(super) fn append(
        &mut self,
        requested: usize,
        inserted: usize,
        refresh_succeeds: bool,
    ) -> AppendTransition {
        let before_automatic = self.automatic;
        self.points = self.points.saturating_add(inserted);

        if inserted < requested {
            return AppendTransition {
                succeeded: false,
                attempted_refresh: false,
                automatic_delta: 0,
                requested,
                inserted,
            };
        }

        let attempted_refresh = self
            .threshold
            .is_some_and(|threshold| self.backlog() >= threshold);
        if attempted_refresh && refresh_succeeds {
            self.published = self.points;
            self.automatic = self.automatic.saturating_add(1);
        }

        AppendTransition {
            succeeded: !attempted_refresh || refresh_succeeds,
            attempted_refresh,
            automatic_delta: self.automatic.saturating_sub(before_automatic),
            requested,
            inserted,
        }
    }

    /// Applies an explicit refresh, which either publishes all points or none.
    pub(super) fn refresh(&mut self, succeeds: bool) {
        if succeeds {
            self.published = self.points;
            self.manual = self.manual.saturating_add(1);
        }
    }
}

/// The observable facts about one model append transition.
#[derive(Clone, Copy, Debug)]
pub(super) struct AppendTransition {
    /// Whether the append returns success.
    pub(super) succeeded: bool,
    /// Whether a thresholded refresh was due after all insertions.
    pub(super) attempted_refresh: bool,
    /// Automatic refreshes published by this call, always zero or one.
    pub(super) automatic_delta: usize,
    /// Number of indices requested by the caller, including an invalid tail.
    pub(super) requested: usize,
    /// Number of indices the insertion loop accepted.
    pub(super) inserted: usize,
}

/// The eight history classes required by the approved plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Automatic,
    BelowThreshold,
    LargeBatch,
    DeferredByInsertion,
    FailedEmptyRetry,
    SuccessfulRetry,
    ManualReset,
    LargeManualBatch,
}

#[derive(Default)]
pub(super) struct Coverage {
    seen: BTreeSet<Class>,
    awaiting_retry: bool,
}

impl Coverage {
    /// A manual publication ends any outstanding automatic retry sequence.
    pub(super) fn manual_publication(&mut self, backlog: usize) {
        self.awaiting_retry = false;
        if backlog > 0 {
            self.seen.insert(Class::ManualReset);
        }
    }

    /// Classify a checked transition using the actual accepted batch size.
    pub(super) fn observe_append(&mut self, after: ModelState, event: AppendTransition) {
        let Some(n) = after.threshold else {
            if event.succeeded && event.inserted > 5 {
                self.seen.insert(Class::LargeManualBatch);
            }
            return;
        };
        if event.automatic_delta == 1 {
            self.automatic_publication(event.inserted, n);
        } else if event.succeeded {
            if (1..n).contains(&after.backlog()) {
                self.seen.insert(Class::BelowThreshold);
            }
        } else {
            self.failed_append(event, after.backlog() >= n);
        }
    }

    /// Attribute a publication to the batch and any earlier failed retry.
    fn automatic_publication(&mut self, inserted: usize, threshold: usize) {
        self.seen.insert(Class::Automatic);
        if self.awaiting_retry {
            self.seen.insert(Class::SuccessfulRetry);
            self.awaiting_retry = false;
        }
        if inserted >= threshold.saturating_mul(2) {
            self.seen.insert(Class::LargeBatch);
        }
    }

    /// Distinguish insertion failures from failed empty refresh attempts.
    fn failed_append(&mut self, event: AppendTransition, due: bool) {
        if event.inserted < event.requested && due {
            self.seen.insert(Class::DeferredByInsertion);
        }
        if event.requested == 0 && event.attempted_refresh {
            self.seen.insert(Class::FailedEmptyRetry);
            self.awaiting_retry = true;
        }
    }

    /// Merge observations without carrying retry state between histories.
    pub(super) fn merge(&mut self, other: Self) {
        self.seen.extend(other.seen);
    }

    pub(super) fn require_all(self) -> TestCaseResult {
        for class in [
            Class::Automatic,
            Class::BelowThreshold,
            Class::LargeBatch,
            Class::DeferredByInsertion,
            Class::FailedEmptyRetry,
            Class::SuccessfulRetry,
            Class::ManualReset,
            Class::LargeManualBatch,
        ] {
            if !self.seen.contains(&class) {
                return Err(TestCaseError::fail(format!(
                    "no history exercised {class:?}"
                )));
            }
        }
        Ok(())
    }
}
