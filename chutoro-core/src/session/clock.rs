//! Monotonic clock seam for [`super::ClusteringSession`].
//!
//! Provides an injectable abstraction over [`std::time::Instant`] so that
//! per-point insertion latency recorded by [`super::ClusteringSession::append`]
//! is deterministic in tests. Only compiled when the `metrics` Cargo feature
//! is enabled.

use std::time::Instant;

/// Abstracts monotonic time measurement for dependency injection.
///
/// Implement this trait to replace wall-clock reads in
/// [`super::ClusteringSession::append`] with a controllable time source.
pub(crate) trait MonotonicClock: Send + Sync + std::fmt::Debug {
    /// Returns the current instant.
    fn now(&self) -> Instant;
}

/// Production implementation backed by [`std::time::Instant::now`].
#[derive(Debug, Default)]
pub(super) struct StdMonotonicClock;

impl MonotonicClock for StdMonotonicClock {
    #[inline]
    fn now(&self) -> Instant {
        Instant::now()
    }
}

/// Test double: returns pre-seeded [`Instant`]s in sequence.
///
/// Construct with [`FixedMonotonicClock::with_elapsed`]; calls to [`now`]
/// return `start` on the first call and `start + elapsed` on the second.
/// Subsequent calls panic to detect incorrect test setup.
#[cfg(test)]
#[derive(Debug)]
pub(super) struct FixedMonotonicClock {
    /// Seeded instants returned in call order.
    instants: std::sync::Mutex<std::collections::VecDeque<Instant>>,
}

#[cfg(test)]
impl FixedMonotonicClock {
    /// Constructs a clock that returns `start` then `start + elapsed` on
    /// successive calls to [`now`].
    pub(super) fn with_elapsed(elapsed: std::time::Duration) -> Self {
        let start = Instant::now();
        Self {
            instants: std::sync::Mutex::new([start, start + elapsed].into_iter().collect()),
        }
    }
}

#[cfg(test)]
impl MonotonicClock for FixedMonotonicClock {
    fn now(&self) -> Instant {
        let (next, recovered) = match self.instants.lock() {
            Ok(mut guard) => (guard.pop_front(), false),
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                (guard.pop_front(), true)
            }
        };
        if recovered {
            tracing::warn!(
                target: "chutoro::poison_recovery",
                resource = "session.monotonic_clock",
                "recovered from a poisoned lock"
            );
        }
        let Some(instant) = next else {
            panic!("FixedMonotonicClock: now() called more times than seeded instants");
        };
        instant
    }
}

#[cfg(test)]
mod tests {
    //! Regression coverage for poison recovery in the fixed clock.

    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        time::Duration,
    };

    use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
    use tracing::Level;
    use tracing_subscriber::layer::SubscriberExt;

    use super::*;

    #[test]
    fn fixed_monotonic_clock_poison_recovery_preserves_seeded_instants() {
        let clock = FixedMonotonicClock::with_elapsed(Duration::from_millis(25));
        let poisoned = catch_unwind(AssertUnwindSafe(|| {
            let _guard = clock.instants.lock().expect("fresh clock lock");
            panic!("poison the clock queue for this test");
        }));
        assert!(poisoned.is_err(), "the poisoning panic must unwind");
        assert!(
            clock.instants.is_poisoned(),
            "the fixture must actually poison the queue"
        );

        let _pin = pin_callsite_interest();
        let layer = RecordingLayer::default();
        let subscriber = tracing_subscriber::registry().with(layer.clone());
        let (first, second) =
            tracing::subscriber::with_default(subscriber, || (clock.now(), clock.now()));

        assert_eq!(
            second.duration_since(first),
            Duration::from_millis(25),
            "recovery must preserve the seeded instants in order"
        );

        let events = layer.events();
        let recovery_warnings = events
            .iter()
            .filter(|event| {
                event.level == Level::WARN
                    && event.target == "chutoro::poison_recovery"
                    && event
                        .fields
                        .get("resource")
                        .is_some_and(|value| value == "session.monotonic_clock")
                    && event
                        .fields
                        .get("message")
                        .is_some_and(|value| value == "recovered from a poisoned lock")
            })
            .count();
        assert_eq!(
            recovery_warnings, 2,
            "each recovered clock acquisition must emit its own warning; events: {events:?}"
        );
    }
}
