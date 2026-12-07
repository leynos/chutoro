//! A self-pair-rejecting source for parallel-search ordering tests.
//!
//! HNSW only asks for `distance(query, query)` when it has to materialise the
//! query itself, and it always passes the active query as the left operand.
//! Rejecting selected self-pairs therefore fails exactly those searches while
//! recording which queries ran. The configurable wait lets an early failure
//! observe a later rejection first, so tests can establish source-event order
//! independently of scheduling. That ordering is evidence about the source,
//! not proof that the later search returned first; the collector tests record
//! completion order directly.
//!
//! The source starts with failures disabled so a test can build and seed an
//! index before arming it. Only queries served while failures are enabled are
//! recorded, which keeps setup traffic out of the observation.

use std::{
    collections::BTreeSet,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use super::NumericTestSource;
use crate::{DataSource, DataSourceError, MetricDescriptor};

/// How a [`SelfFailingSource`] arms its rejections and ordering witness.
pub(crate) struct SelfFailingConfig {
    /// Query indices whose self-pair must fail once failures are enabled.
    pub(crate) failing: Vec<usize>,
    /// Query that waits for [`SelfFailingConfig::late_failure`] before
    /// rejecting itself.
    pub(crate) early_failure: usize,
    /// Query whose rejection the early failure waits to observe.
    pub(crate) late_failure: usize,
    /// Bound on the early failure's wait, or `None` for a single-worker pool.
    pub(crate) ordering_wait: Option<Duration>,
}

/// A numeric source that rejects the self-pair distance for selected queries.
pub(crate) struct SelfFailingSource {
    /// Backing data and metric descriptor for the search stage.
    inner: NumericTestSource,
    /// Query indices whose self-pair must fail once failures are enabled.
    failing: Vec<usize>,
    /// Query that waits for [`Self::late_failure`] before rejecting itself.
    early_failure: usize,
    /// Query whose rejection the early failure waits to observe.
    late_failure: usize,
    /// Whether self-pair failures are currently armed.
    failures_enabled: AtomicBool,
    /// Query indices that reached this source while failures were enabled.
    served_queries: Mutex<BTreeSet<usize>>,
    /// Failing queries in the order their rejections were produced.
    rejections: Mutex<Vec<usize>>,
    /// When the late failure was rejected, if it has been.
    late_failure_at: Mutex<Option<Instant>>,
    /// Set only when the early failure saw the late rejection in time.
    ordering_witnessed: AtomicBool,
    /// Bound on the early failure's wait, or `None` for a single-worker pool.
    ordering_wait: Option<Duration>,
}

impl SelfFailingSource {
    /// Builds a source from its inner data and failure configuration.
    pub(crate) fn new(inner: NumericTestSource, config: SelfFailingConfig) -> Self {
        let SelfFailingConfig {
            failing,
            early_failure,
            late_failure,
            ordering_wait,
        } = config;
        Self {
            inner,
            failing,
            early_failure,
            late_failure,
            failures_enabled: AtomicBool::new(false),
            served_queries: Mutex::new(BTreeSet::new()),
            rejections: Mutex::new(Vec::new()),
            late_failure_at: Mutex::new(None),
            ordering_witnessed: AtomicBool::new(false),
            ordering_wait,
        }
    }

    /// Arms the configured self-pair failures and starts recording queries.
    pub(crate) fn enable_failures(&self) {
        self.failures_enabled.store(true, Ordering::SeqCst);
    }

    /// Returns the queries this source served while failures were enabled.
    pub(crate) fn served_queries(&self) -> BTreeSet<usize> {
        // A poisoned lock still holds a coherent set: each insertion is atomic
        // under the guard, so recovering the poison cannot hide a torn write.
        self.served_queries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Returns the failing queries in the order their rejections were produced.
    pub(crate) fn rejections(&self) -> Vec<usize> {
        self.rejections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Reports whether the early failure witnessed the late rejection in time.
    ///
    /// Unlike the late-failure flag itself, this is set only from inside the
    /// early failure's bounded wait. A late rejection that arrives after the
    /// deadline, or after the stage has returned, cannot set it. The witness
    /// orders source events; it does not prove which search returned first.
    pub(crate) fn ordering_witnessed(&self) -> bool {
        self.ordering_witnessed.load(Ordering::SeqCst)
    }

    /// Panics unless the early rejection observed the late one first.
    ///
    /// Call this only for a pool with at least two workers; a one-thread pool
    /// cannot produce the source-event order this witness exists to prove.
    /// Pair it with a collector test that records search completion, because
    /// this check alone does not establish which search returned first.
    pub(crate) fn assert_rejected_in_reverse_order(&self) {
        assert!(
            self.ordering_witnessed(),
            "query {} timed out waiting for query {}, so the lowest-index ordering was never \
             witnessed",
            self.early_failure,
            self.late_failure
        );
        assert_eq!(
            self.rejections(),
            vec![self.late_failure, self.early_failure],
            "query {} must be rejected before query {}",
            self.late_failure,
            self.early_failure
        );
    }

    /// Waits, within the configured bound, for the late failure to be seen.
    ///
    /// The witness compares the rejection timestamp with the deadline rather
    /// than the moment this worker noticed it, so neither a paused worker nor a
    /// sleep overshoot can turn a late rejection into an in-time witness. A
    /// timeout is not fatal here: the early query still rejects its own pair so
    /// the stage reaches its assertions, which then fail on the unset ordering
    /// witness rather than hanging the suite.
    fn await_late_failure(&self) {
        let Some(wait) = self.ordering_wait else {
            return;
        };
        let deadline = Instant::now() + wait;
        let Some(rejected_at) = self.wait_for_late_rejection(deadline) else {
            return;
        };
        if rejected_at <= deadline {
            self.ordering_witnessed.store(true, Ordering::SeqCst);
        }
    }

    /// Polls for the late rejection until it arrives or the deadline passes.
    fn wait_for_late_rejection(&self, deadline: Instant) -> Option<Instant> {
        loop {
            let rejected_at = *self
                .late_failure_at
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if rejected_at.is_some() {
                return rejected_at;
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl DataSource for SelfFailingSource {
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        self.inner.metric_descriptor()
    }

    fn distance(&self, left: usize, right: usize) -> Result<f32, DataSourceError> {
        if !self.failures_enabled.load(Ordering::SeqCst) {
            return self.inner.distance(left, right);
        }

        // HNSW always passes the active query as the left operand, so this set
        // proves which searches ran. The guard is released before any wait, and
        // a poisoned lock still holds a coherent set of whole insertions.
        self.served_queries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(left);
        if left == self.early_failure && right == self.early_failure {
            self.await_late_failure();
        }
        if left == right && self.failing.contains(&left) {
            // The rejection is logged before the wake-up flag is set, so the
            // recorded order cannot show the early failure first merely because
            // it woke up faster than the late failure finished logging.
            self.rejections
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(left);
            if left == self.late_failure {
                *self
                    .late_failure_at
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Instant::now());
            }
            // A synthetic rejection; the index is preserved in the error so
            // the test can prove which query produced it.
            return Err(DataSourceError::OutOfBounds { index: left });
        }
        self.inner.distance(left, right)
    }
}
