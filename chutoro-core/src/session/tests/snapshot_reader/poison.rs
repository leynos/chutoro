//! Poison-recovery regression for the publication cell.
//!
//! A panic while a write guard is held poisons the shared `RwLock`. Both the
//! reader accessors and the writer's next publication must recover the inner
//! value with `PoisonError::into_inner` rather than propagating the poison, so
//! one panicking thread cannot permanently stop snapshot publication.

use std::sync::Arc;

use rstest::rstest;

use super::super::common::{make_session, session_builder};
use crate::ChutoroBuilder;

#[rstest]
fn poisoned_publication_lock_recovers_for_readers_and_writer(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session
        .append(&[0, 1])
        .expect("the first append must succeed");
    session.refresh().expect("the first refresh must publish");
    let reader = session.snapshot_reader();

    let shared = Arc::clone(&reader.shared);
    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = shared
            .write()
            .expect("the publication lock must start unpoisoned");
        panic!("poison the publication lock");
    }));
    assert!(poisoned.is_err(), "the write guard must be poisoned");

    assert_eq!(reader.snapshot_version(), 1);
    let recovered = reader.snapshot();
    assert_eq!(recovered.version(), 1);
    assert_eq!(recovered.label_slice().len(), 2);

    session
        .append(&[2, 3])
        .expect("the second append must succeed");
    session
        .refresh()
        .expect("the writer must recover from the poisoned lock");
    assert_eq!(session.snapshot_version(), 2);
    let published = reader.snapshot();
    assert_eq!(published.version(), 2);
    assert_eq!(published.label_slice().len(), 4);
}
