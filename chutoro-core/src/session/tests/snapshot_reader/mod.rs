//! Concurrency tests for the published snapshot reader.
//!
//! The parent module proves two observable claims of the reader contract:
//!
//! - many readers observe paired, monotone snapshots while the writer
//!   publishes, and every reader sees every publication; and
//! - the compact `Debug` renderings pin the published version and label count.
//!
//! The writer-progress, pause-hook and blocking-contrast tests live in
//! [`progress`].

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use pretty_assertions::assert_eq;
use rstest::rstest;

use super::common::{make_session, session_builder};
use crate::test_utils::NumericTestSource;
use crate::{ChutoroBuilder, ClusteringSession, ClusteringSnapshot, SnapshotReader};

mod progress;

/// Number of reader threads in the concurrent-publication test.
const READERS: usize = 4;
/// Publication cycles the writer runs.
const CYCLES: usize = 4;
/// Points appended per publication cycle.
const POINTS_PER_CYCLE: usize = 2;
/// Deadline for one reader to observe a requested version.
const SPIN_DEADLINE: Duration = Duration::from_secs(10);
/// Deadline for a writer to publish while a reader holds a snapshot.
const PUBLISH_DEADLINE: Duration = Duration::from_secs(30);
/// Deadline for one reader load during a paused refresh.
///
/// Kept well below nextest's 60-second slow-timeout so a blocked load is
/// reported as a failed assertion, not as a killed test.
pub(super) const READ_DEADLINE: Duration = Duration::from_secs(5);
/// Deadline for a reader thread to hold its snapshot before release.
const HOLD_DEADLINE: Duration = Duration::from_secs(30);
/// Timeout that proves a held session read guard blocks the writer.
const CONTRAST_TIMEOUT: Duration = Duration::from_millis(200);

/// The per-reader subset of the concurrent-publication protocol.
struct ReaderHarness<'a> {
    /// Handle used to load the latest published snapshot.
    reader: &'a SnapshotReader,
    /// Channel on which the reader acknowledges each observed phase.
    acks: mpsc::Sender<u64>,
    /// Set when the writer stops before completing every cycle.
    done: &'a AtomicBool,
}

impl ReaderHarness<'_> {
    /// Runs the reader through the initial rendezvous and every cycle.
    fn run(&self) -> Result<Vec<u64>, String> {
        let mut seen = Vec::with_capacity(CYCLES + 1);
        self.observe_until(0, &mut seen)?;
        self.ack(0)?;
        for cycle in 1..=CYCLES {
            let target =
                u64::try_from(cycle).map_err(|_| "the cycle count must fit u64".to_owned())?;
            self.observe_until(target, &mut seen)?;
            self.ack(target)?;
        }
        Ok(seen)
    }

    /// Spins until the published version reaches `target`.
    ///
    /// Every load checks that version and labels belong to one publication and
    /// that the observed version never decreases.
    fn observe_until(&self, target: u64, seen: &mut Vec<u64>) -> Result<(), String> {
        let deadline = Instant::now() + SPIN_DEADLINE;
        loop {
            if self.done.load(Ordering::Acquire) {
                return Err(format!(
                    "the writer stopped before version {target} was published"
                ));
            }
            let snapshot = self.reader.snapshot();
            record_snapshot(&snapshot, seen)?;
            if snapshot.version() >= target {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "timed out waiting for version {target}; saw {seen:?}"
                ));
            }
            std::thread::yield_now();
        }
    }

    /// Acknowledges that the reader observed a phase's publication.
    fn ack(&self, version: u64) -> Result<(), String> {
        self.acks
            .send(version)
            .map_err(|_| format!("the writer stopped before version {version} was acknowledged"))
    }
}

/// Records `snapshot` in `seen` after checking the paired-read invariants.
fn record_snapshot(snapshot: &ClusteringSnapshot, seen: &mut Vec<u64>) -> Result<(), String> {
    let version = snapshot.version();
    let label_count = u64::try_from(snapshot.label_slice().len())
        .map_err(|_| "the label count must fit u64".to_owned())?;
    let expected = version.saturating_mul(2);
    if label_count != expected {
        return Err(format!(
            "torn read: version {version} carried {label_count} labels, expected {expected}"
        ));
    }
    let last = seen.last().copied();
    if let Some(previous) = last
        && version < previous
    {
        return Err(format!("version decreased from {previous} to {version}"));
    }
    if last != Some(version) {
        seen.push(version);
    }
    Ok(())
}

/// Appends one cycle's points, publishes, and waits for every reader.
fn run_writer(
    session: &mut ClusteringSession<NumericTestSource>,
    acks: &[mpsc::Receiver<u64>],
    done: &AtomicBool,
) -> Result<(), String> {
    await_acks(acks, 0)?;
    for cycle in 0..CYCLES {
        let base = cycle * POINTS_PER_CYCLE;
        session
            .append(&[base, base + 1])
            .map_err(|error| format!("append failed in cycle {cycle}: {error}"))?;
        session
            .refresh()
            .map_err(|error| format!("refresh failed in cycle {cycle}: {error}"))?;
        let published =
            u64::try_from(cycle + 1).map_err(|_| "the cycle count must fit u64".to_owned())?;
        await_acks(acks, published)?;
    }
    done.store(true, Ordering::Release);
    Ok(())
}

/// Signals readers that the writer stopped, including when it panics.
struct DoneGuard<'a> {
    /// Shared stop flag the readers poll.
    done: &'a AtomicBool,
}

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

/// Waits for every reader to acknowledge a version at least `expected`.
fn await_acks(acks: &[mpsc::Receiver<u64>], expected: u64) -> Result<(), String> {
    for (index, receiver) in acks.iter().enumerate() {
        let observed = receiver.recv_timeout(SPIN_DEADLINE).map_err(|error| {
            format!("reader {index} did not acknowledge version {expected}: {error}")
        })?;
        if observed < expected {
            return Err(format!(
                "reader {index} acknowledged version {observed}, expected at least {expected}"
            ));
        }
    }
    Ok(())
}

#[rstest]
fn concurrent_readers_see_paired_monotone_snapshots(session_builder: ChutoroBuilder) {
    let (mut session, _) = make_session(
        session_builder.with_min_cluster_size(2),
        CYCLES * POINTS_PER_CYCLE,
    )
    .expect("the session must build");
    let reader = session.snapshot_reader();
    let done = AtomicBool::new(false);
    let channels: Vec<_> = (0..READERS).map(|_| mpsc::channel()).collect();
    let (ack_senders, ack_receivers): (Vec<_>, Vec<_>) = channels.into_iter().unzip();

    let (writer_result, reader_results) = std::thread::scope(|scope| {
        let handles: Vec<_> = ack_senders
            .into_iter()
            .map(|acks| {
                let reader_ref = &reader;
                let done_ref = &done;
                scope.spawn(move || {
                    ReaderHarness {
                        reader: reader_ref,
                        acks,
                        done: done_ref,
                    }
                    .run()
                })
            })
            .collect();
        let done_guard = DoneGuard { done: &done };
        let writer_result = run_writer(&mut session, &ack_receivers, &done);
        if writer_result.is_err() {
            done.store(true, Ordering::Release);
        }
        drop(done_guard);
        let reader_results = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err("a reader thread panicked".to_owned()))
            })
            .collect::<Vec<Result<Vec<u64>, String>>>();
        (writer_result, reader_results)
    });

    assert!(
        writer_result.is_ok(),
        "the writer must publish every cycle: {writer_result:?}"
    );
    let last_cycle = u64::try_from(CYCLES).expect("the cycle count must fit u64");
    let expected: Vec<u64> = (0..=last_cycle).collect();
    for (index, result) in reader_results.into_iter().enumerate() {
        let seen = result.unwrap_or_else(|error| panic!("reader {index} failed: {error}"));
        assert_eq!(
            seen, expected,
            "reader {index} did not see every publication"
        );
    }
}

#[rstest]
fn debug_output_pins_the_published_version_and_label_count(session_builder: ChutoroBuilder) {
    let (mut session, _) =
        make_session(session_builder.with_min_cluster_size(2), 4).expect("the session must build");
    session.append(&[0, 1, 2, 3]).expect("append must succeed");
    session.refresh().expect("refresh must publish");
    let reader = session.snapshot_reader();

    assert_eq!(
        format!("{:?}", session.snapshot()),
        "ClusteringSnapshot { version: 1, label_count: 4 }"
    );
    assert_eq!(format!("{reader:?}"), "SnapshotReader { version: 1 }");
}
