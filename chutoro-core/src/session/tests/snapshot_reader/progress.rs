//! Writer-progress and blocking-contrast tests for snapshot readers.
//!
//! These tests hold a writer in a known state while reader-side operations
//! run: a parked reader holding a snapshot, a refresh paused before
//! publication, and the session-wide lock pattern this item replaces.

use std::sync::{Arc, RwLock, mpsc};

use rstest::rstest;

use super::super::common::{make_session, session_builder};
use super::{CONTRAST_TIMEOUT, PUBLISH_DEADLINE, READ_DEADLINE};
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
        let _released = release_rx.recv();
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
fn reader_loads_complete_while_a_refresh_is_paused_mid_computation(
    session_builder: ChutoroBuilder,
) {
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

    // Each read runs on its own worker thread with a deadline. A regression
    // that held a publication lock across the computation therefore blocks a
    // read only until the deadline instead of hanging the whole test.
    let (snapshot_tx, snapshot_rx) = mpsc::channel();
    let snapshot_reader = reader.clone();
    let snapshot_thread = std::thread::spawn(move || {
        let snapshot = snapshot_reader.snapshot();
        snapshot_tx
            .send((snapshot.version(), snapshot.label_slice().len()))
            .expect("the main thread must await the snapshot read");
    });
    let (version_tx, version_rx) = mpsc::channel();
    let version_reader = reader.clone();
    let version_thread = std::thread::spawn(move || {
        version_tx
            .send(version_reader.snapshot_version())
            .expect("the main thread must await the version read");
    });

    let snapshot_observed = snapshot_rx.recv_timeout(READ_DEADLINE);
    let version_observed = version_rx.recv_timeout(READ_DEADLINE);

    // Release, then assert the bounded completion results before joining, so
    // a stalled worker is reported instead of blocking an unbounded join.
    let released = release_tx.send(());
    let completed = done_rx.recv_timeout(PUBLISH_DEADLINE);

    assert!(
        reached.is_ok(),
        "the refresh must reach its mid-computation pause: {reached:?}"
    );
    assert!(
        released.is_ok(),
        "the paused refresh must still be waiting for release"
    );
    assert_eq!(snapshot_observed, Ok((1, 2)));
    assert_eq!(version_observed, Ok(1));
    assert!(
        matches!(completed, Ok(Ok(()))),
        "the paused refresh must finish: {completed:?}"
    );

    snapshot_thread
        .join()
        .expect("the snapshot reader must not panic");
    version_thread
        .join()
        .expect("the version reader must not panic");
    writer.join().expect("the writer thread must not panic");
    let published = reader.snapshot();
    assert_eq!(published.version(), 2);
    assert_eq!(published.label_slice().len(), 4);
}

#[rstest]
fn concurrent_versions_match_the_last_publication(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session
        .append(&[0, 1])
        .expect("the first append must succeed");
    session.refresh().expect("the first refresh must publish");
    session
        .append(&[2, 3])
        .expect("appending without refreshing must succeed");
    let reader = session.snapshot_reader();
    let expected = session.snapshot_version();
    assert_eq!(expected, 1);

    let (tx, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let reader_handle = reader.clone();
            let sender = tx.clone();
            scope.spawn(move || {
                sender
                    .send((
                        reader_handle.snapshot_version(),
                        reader_handle.snapshot().version(),
                    ))
                    .expect("the main thread must collect every observation");
            });
        }
        let session_ref = &session;
        let sender = tx.clone();
        scope.spawn(move || {
            sender
                .send((
                    session_ref.snapshot_version(),
                    session_ref.snapshot().version(),
                ))
                .expect("the main thread must collect the session observation");
        });
    });
    drop(tx);

    let observations: Vec<(u64, u64)> = rx.iter().collect();
    assert_eq!(observations.len(), 9);
    for observed in observations {
        assert_eq!(observed, (expected, expected));
    }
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
        let _released = release_rx.recv();
        drop(guard);
    });
    holding_rx
        .recv_timeout(PUBLISH_DEADLINE)
        .expect("the reader must hold the session read guard");

    let (done_tx, done_rx) = mpsc::channel();
    let (attempt_tx, attempt_rx) = mpsc::channel();
    let writer_session = Arc::clone(&shared);
    let writer = std::thread::spawn(move || {
        attempt_tx
            .send(())
            .expect("the main thread must await the write attempt");
        let mut guard = writer_session
            .write()
            .expect("the session write lock must not be poisoned");
        let result = guard.append(&[0, 1]).and_then(|()| guard.refresh());
        done_tx
            .send(result)
            .expect("the main thread must await the writer");
    });
    attempt_rx
        .recv_timeout(PUBLISH_DEADLINE)
        .expect("the writer must reach the write lock");

    let blocked = done_rx.recv_timeout(CONTRAST_TIMEOUT);
    release_tx
        .send(())
        .expect("the reader thread must be waiting");
    let completed = done_rx.recv_timeout(PUBLISH_DEADLINE);

    assert!(
        matches!(blocked, Err(mpsc::RecvTimeoutError::Timeout)),
        "a held session read guard must block the writer; observed {blocked:?}"
    );
    assert!(
        matches!(completed, Ok(Ok(()))),
        "the writer must complete once the read guard is released: {completed:?}"
    );

    writer.join().expect("the writer thread must not panic");
    reader_thread
        .join()
        .expect("the reader thread must not panic");
}
