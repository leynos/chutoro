//! Regression tests for poison recovery in [`super::RecordingLayer`].
//!
//! The layer is test infrastructure, so a panic in one test must not stop it
//! capturing diagnostics for the next. These tests deliberately poison each
//! store and prove that recovery preserves retained records, that the warning
//! is observable, and that reporting from inside a layer callback terminates.

use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Mutex,
};

use tracing::Level;
use tracing_subscriber::layer::SubscriberExt;

use super::*;

/// The fixed message carried by every poison-recovery warning.
const MESSAGE: &str = "recovered from a poisoned lock";

/// The target every poison-recovery warning is emitted on.
const TARGET: &str = "chutoro::poison_recovery";

/// Poisons a mutex by panicking while its guard is alive.
fn poison_lock<T>(mutex: &Mutex<T>) {
    let poisoned = catch_unwind(AssertUnwindSafe(|| {
        let _guard = mutex.lock().expect("fresh lock must be available");
        panic!("poison the recording layer lock for this test");
    }));
    assert!(poisoned.is_err(), "the poisoning panic must unwind");
    assert!(mutex.is_poisoned(), "the fixture must poison the lock");
}

/// Returns whether `events` contains a recovery warning for `resource`.
fn has_recovery_warning(events: &[EventRecord], resource: &str) -> bool {
    events.iter().any(|event| {
        event.level == Level::WARN
            && event.target == TARGET
            && event
                .fields
                .get("resource")
                .is_some_and(|value| value == resource)
            && event
                .fields
                .get("message")
                .is_some_and(|value| value == MESSAGE)
    })
}

/// Installs `layer` as a scoped subscriber and runs `f` under it.
fn capture_with<R>(layer: &RecordingLayer, f: impl FnOnce() -> R) -> R {
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    tracing::subscriber::with_default(subscriber, f)
}

#[test]
fn recording_layer_poison_recovery_returns_retained_snapshots() {
    let subject = RecordingLayer::default();
    subject
        .spans
        .lock()
        .expect("fresh spans lock")
        .push(SpanRecord {
            name: "retained_span".to_owned(),
            fields: HashMap::new(),
        });
    subject
        .events
        .lock()
        .expect("fresh events lock")
        .push(EventRecord {
            level: Level::INFO,
            target: "retained".to_owned(),
            fields: HashMap::new(),
        });

    poison_lock(&subject.spans);
    poison_lock(&subject.events);

    let _pin = pin_callsite_interest();
    let capture = RecordingLayer::default();
    let (spans, events) = capture_with(&capture, || (subject.spans(), subject.events()));

    assert_eq!(
        spans.first().map(|span| span.name.as_str()),
        Some("retained_span"),
        "recovery must preserve the retained span"
    );
    assert_eq!(
        events.first().map(|event| event.target.as_str()),
        Some("retained"),
        "recovery must preserve the retained event"
    );

    let warnings = capture.events();
    assert!(
        has_recovery_warning(&warnings, "test_support.recording_layer.spans"),
        "the span-store recovery must be observable; events: {warnings:?}"
    );
    assert!(
        has_recovery_warning(&warnings, "test_support.recording_layer.events"),
        "the event-store recovery must be observable; events: {warnings:?}"
    );
}

#[test]
fn recording_layer_poison_recovery_in_event_callback_is_observable() {
    let subject = RecordingLayer::default();
    poison_lock(&subject.events);

    let _pin = pin_callsite_interest();
    // `tracing` suppresses events dispatched while a subscriber is already
    // handling one, so the callback can only mark the recovery as pending.
    capture_with(&subject, || {
        tracing::warn!("captured while the event store is poisoned");
    });

    // Reading the snapshot outside dispatch reports the deferred recovery to
    // whichever subscriber is installed for the read.
    let capture = RecordingLayer::default();
    let events = capture_with(&capture, || subject.events());
    assert!(
        events.iter().any(|event| event
            .fields
            .get("message")
            .is_some_and(|value| value == "captured while the event store is poisoned")),
        "the original event must still be recorded; events: {events:?}"
    );

    let warnings = capture.events();
    assert!(
        has_recovery_warning(&warnings, "test_support.recording_layer.events"),
        "the deferred callback recovery must be observable; events: {warnings:?}"
    );
    assert_eq!(
        warnings
            .iter()
            .filter(|event| event
                .fields
                .get("resource")
                .is_some_and(|value| value == "test_support.recording_layer.events"))
            .count(),
        1,
        "the recovery must be reported once, not once per capture"
    );
}

#[test]
fn recording_layer_poison_recovery_in_span_callback_preserves_the_span() {
    let subject = RecordingLayer::default();
    poison_lock(&subject.spans);

    let _pin = pin_callsite_interest();
    capture_with(&subject, || {
        tracing::info_span!("span_while_store_is_poisoned").in_scope(|| {});
    });

    let capture = RecordingLayer::default();
    let spans = capture_with(&capture, || subject.spans());
    assert!(
        spans
            .iter()
            .any(|span| span.name == "span_while_store_is_poisoned"),
        "the closed span must survive recovery; spans: {spans:?}"
    );
    let warnings = capture.events();
    assert!(
        has_recovery_warning(&warnings, "test_support.recording_layer.spans"),
        "the deferred span-store recovery must be observable; events: {warnings:?}"
    );
}
