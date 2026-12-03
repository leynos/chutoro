//! Writer-progress and blocking-contrast tests for snapshot readers.
//!
//! These tests hold a writer in a known state while reader-side operations
//! run: a parked reader holding a snapshot, a refresh paused before
//! publication, and the session-wide lock pattern this item replaces.

use std::sync::{Arc, RwLock, mpsc};

use rstest::rstest;

use super::super::common::{make_session, session_builder};
use super::{CONTRAST_TIMEOUT, HOLD_DEADLINE, PUBLISH_DEADLINE};
use crate::ChutoroBuilder;
use crate::session::refresh_impl::RefreshPause;

#[rstest]
fn writer_publishes_while_a_reader_holds_a_snapshot(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session
        .append(&[0, 1])
        .expect("the first append must succeed");
    session.refresh().expect("the first refresh must publish");
    let reader = session.snapshot_reader();
    let retained = reader.clone();

    let (holding_tx, holding_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let reader_thread = std::thread::spawn(move || {
        let snapshot = retained.snapshot();
        holding_tx
            .send(())
            .expect("the main thread must observe the held snapshot");
        if release_rx.recv_timeout(HOLD_DEADLINE).is_err() {
            // The main thread gave up or timed out; the snapshot is still a
            // valid result to return.
        }
        snapshot
    });
    holding_rx
        .recv_timeout(PUBLISH_DEADLINE)
        .expect("the reader must take a snapshot");

    let (done_tx, done_rx) = mpsc::channel();
    let writer = std::thread::spawn(move || {
        let result = session.append(&[2, 3]).and_then(|()| session.refresh());
        let version = session.snapshot_version();
        let label_count = session.labels().len();
        done_tx
            .send(result.map(|()| (version, label_count)))
            .expect("the main thread must await the writer");
    });

    let published = done_rx.recv_timeout(PUBLISH_DEADLINE);
    if let Ok(Ok((version, label_count))) = published {
        assert_eq!(version, 2);
        assert_eq!(label_count, 4);
    } else {
        panic!("the writer must publish while a reader holds a snapshot: {published:?}");
    }

    release_tx
        .send(())
        .expect("the reader thread must be waiting");
    let held = reader_thread
        .join()
        .expect("the reader thread must not panic");
    assert_eq!(held.version(), 1);
    assert_eq!(held.label_slice().len(), 2);
    writer.join().expect("the writer thread must not panic");
    assert_eq!(reader.snapshot().version(), 2);
}

#[rstest]
fn reader_loads_while_a_refresh_is_paused_before_publication(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session
        .append(&[0, 1])
        .expect("the first append must succeed");
    session.refresh().expect("the first refresh must publish");
    let reader = session.snapshot_reader();

    let (pause, paused_rx, release_tx) = RefreshPause::new();
    session.set_refresh_pause_for_test(pause);

    let (done_tx, done_rx) = mpsc::channel();
    let writer = std::thread::spawn(move || {
        let result = session.append(&[2, 3]).and_then(|()| session.refresh());
        done_tx
            .send(result)
            .expect("the main thread must await the writer");
    });

    let reached = paused_rx.recv_timeout(PUBLISH_DEADLINE);
    assert!(
        reached.is_ok(),
        "the refresh must reach the pause point: {reached:?}"
    );

    // The writer is mid-refresh and holds no publication lock, so both reads
    // complete against the previous publication.
    let observed = reader.snapshot();
    assert_eq!(observed.version(), 1);
    assert_eq!(observed.label_slice().len(), 2);
    assert_eq!(reader.snapshot_version(), 1);

    release_tx
        .send(())
        .expect("the refresh must still be paused");
    let completed = done_rx.recv_timeout(PUBLISH_DEADLINE);
    assert!(
        matches!(completed, Ok(Ok(()))),
        "the paused refresh must finish: {completed:?}"
    );
    let published = reader.snapshot();
    assert_eq!(published.version(), 2);
    assert_eq!(published.label_slice().len(), 4);
    writer.join().expect("the writer thread must not panic");
}

#[rstest]
fn shared_session_lock_blocks_the_writer_while_a_reader_holds_it(session_builder: ChutoroBuilder) {
    let (session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    let shared = Arc::new(RwLock::new(session));
    let (holding_tx, holding_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let reader_session = Arc::clone(&shared);
    let reader_thread = std::thread::spawn(move || {
        let guard = reader_session
            .read()
            .expect("the session read lock must not be poisoned");
        holding_tx
            .send(())
            .expect("the main thread must observe the held guard");
        if release_rx.recv_timeout(HOLD_DEADLINE).is_err() {
            // The main thread gave up; drop the guard so the writer proceeds.
        }
        drop(guard);
    });
    holding_rx
        .recv_timeout(PUBLISH_DEADLINE)
        .expect("the reader must hold the session read guard");

    let (done_tx, done_rx) = mpsc::channel();
    let writer_session = Arc::clone(&shared);
    let writer = std::thread::spawn(move || {
        let mut guard = writer_session
            .write()
            .expect("the session write lock must not be poisoned");
        let result = guard.append(&[0, 1]).and_then(|()| guard.refresh());
        done_tx
            .send(result)
            .expect("the main thread must await the writer");
    });

    let blocked = done_rx.recv_timeout(CONTRAST_TIMEOUT);
    release_tx
        .send(())
        .expect("the reader thread must be waiting");
    writer.join().expect("the writer thread must not panic");
    reader_thread
        .join()
        .expect("the reader thread must not panic");

    assert!(
        matches!(blocked, Err(mpsc::RecvTimeoutError::Timeout)),
        "a held session read guard must block the writer; observed {blocked:?}"
    );
}
