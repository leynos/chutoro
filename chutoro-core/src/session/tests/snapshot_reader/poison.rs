//! Poison-recovery regression for the publication cell.
//!
//! A panic while a write guard is held poisons the shared `RwLock`. Both the
//! reader accessors and the writer's next publication must recover the inner
//! value with `PoisonError::into_inner` rather than propagating the poison, so
//! one panicking thread cannot permanently stop snapshot publication. The
//! developers' guide also requires every recovery to emit the standard
//! `chutoro::poison_recovery` warning, so this test captures the events.

use std::sync::Arc;

use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
use rstest::rstest;
use tracing::Level;
use tracing_subscriber::layer::SubscriberExt;

use super::super::common::{make_session, session_builder};
use crate::ChutoroBuilder;
use crate::session::SnapshotReader;

/// The target every poison-recovery warning is emitted on.
const TARGET: &str = "chutoro::poison_recovery";

/// The resource field naming the publication cell.
const RESOURCE: &str = "session.snapshot_publication";

/// The fixed message every poison-recovery warning carries.
const MESSAGE: &str = "recovered from a poisoned lock";

/// Counts every event on the poison-recovery target, whatever its fields.
fn poison_target_events(layer: &RecordingLayer) -> usize {
    layer
        .events()
        .iter()
        .filter(|event| event.target == TARGET)
        .count()
}

/// Counts the publication-cell recovery warnings recorded by the layer.
fn recovery_warnings(layer: &RecordingLayer) -> usize {
    layer
        .events()
        .iter()
        .filter(|event| {
            event.level == Level::WARN
                && event.target == TARGET
                && event
                    .fields
                    .get("resource")
                    .is_some_and(|value| value == RESOURCE)
                && event
                    .fields
                    .get("message")
                    .is_some_and(|value| value == MESSAGE)
        })
        .count()
}

/// Runs `operation` with the recording layer as the current subscriber.
fn captured<R>(layer: &RecordingLayer, operation: impl FnOnce() -> R) -> R {
    tracing::subscriber::with_default(
        tracing_subscriber::registry().with(layer.clone()),
        operation,
    )
}

/// Poisons the publication lock, requiring the poisoning panic to unwind.
fn poison_publication_lock(reader: &SnapshotReader) {
    let shared = Arc::clone(&reader.shared);
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = shared
            .write()
            .expect("the publication lock must start unpoisoned");
        panic!("poison the publication lock");
    }));
    assert!(poisoned.is_err(), "the write guard must be poisoned");
}

#[rstest]
fn poisoned_publication_lock_recovers_for_readers_and_writer(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session
        .append(&[0, 1])
        .expect("the first append must succeed");
    session.refresh().expect("the first refresh must publish");
    let reader = session.snapshot_reader();

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();

    // Unpoisoned access must stay silent, whatever a warning's fields say.
    let quiet = captured(&layer, || (reader.snapshot_version(), reader.snapshot()));
    assert_eq!(quiet.0, 1);
    assert_eq!(quiet.1.version(), 1);
    assert_eq!(
        poison_target_events(&layer),
        0,
        "an unpoisoned access must not emit any event on the poison-recovery target"
    );
    assert_eq!(
        recovery_warnings(&layer),
        0,
        "an unpoisoned access must not emit the publication-cell recovery warning"
    );

    poison_publication_lock(&reader);

    let (version, recovered) = captured(&layer, || (reader.snapshot_version(), reader.snapshot()));
    assert_eq!(version, 1);
    assert_eq!(recovered.version(), 1);
    assert_eq!(recovered.label_slice().len(), 2);
    assert_eq!(
        recovery_warnings(&layer),
        2,
        "each reader accessor must report its own recovery; events: {:?}",
        layer.events()
    );

    session
        .append(&[2, 3])
        .expect("the second append must succeed");
    captured(&layer, || {
        session
            .refresh()
            .expect("the writer must recover from the poisoned lock");
    });
    assert_eq!(session.snapshot_version(), 2);
    assert_eq!(
        recovery_warnings(&layer),
        3,
        "the publication must report its recovery; events: {:?}",
        layer.events()
    );

    let published = captured(&layer, || reader.snapshot());
    assert_eq!(published.version(), 2);
    assert_eq!(published.label_slice().len(), 4);
    assert_eq!(
        recovery_warnings(&layer),
        4,
        "a later poisoned read must report its own recovery"
    );
    assert_eq!(
        poison_target_events(&layer),
        4,
        "every event on the poison-recovery target must be a publication-cell recovery warning"
    );
}
