//! Immutable clustering snapshots and their single-writer publication cell.
//!
//! A refresh computes a new label vector and publishes it as one immutable,
//! versioned value. Readers must be able to obtain the most recently published
//! value without waiting for a refresh, and the writer must never wait for
//! reader code or for a snapshot a reader still holds.
//!
//! This module supplies the pieces of that contract that exist today:
//!
//! - [`ClusteringSnapshot`], the immutable value a refresh publishes;
//! - [`SnapshotPublisher`], the session-owned writer that replaces the
//!   published value; and
//! - the version arithmetic shared by both.
//!
//! The publisher keeps a writer-local copy of the latest snapshot, so the
//! session's own accessors never take the shared lock and a publication never
//! has to read the shared cell before replacing it. The shared cell is a
//! standard `RwLock` whose critical sections do nothing but replace one
//! pointer (the writer) or clone one `Arc` (a reader). The previous snapshot is
//! dropped after the write guard is released, so freeing it never happens
//! under the lock.

use std::{
    fmt,
    sync::{Arc, PoisonError, RwLock},
};

/// An immutable, versioned record of one published clustering state.
///
/// The version advances once per successful refresh, and the labels cover the
/// points `[0, labels.len())` that had been appended when the refresh
/// published. All fields are private: roadmap item 12.1.1 extends this type
/// (design §13.1) without breaking callers.
///
/// `Eq` is deliberately not derived, so a later floating-point field can be
/// added; `PartialEq` remains useful for tests.
#[derive(Clone, PartialEq)]
pub(crate) struct ClusteringSnapshot {
    /// Monotonic version assigned by the publisher, starting at zero.
    version: u64,
    /// Flat cluster labels, one per point appended before the publication.
    labels: Arc<Vec<usize>>,
}

impl ClusteringSnapshot {
    /// Constructs the value a publication records.
    ///
    /// Only the publisher and crate tests construct snapshots; readers can
    /// only obtain one that was already published.
    pub(super) fn new(version: u64, labels: Vec<usize>) -> Self {
        Self {
            version,
            labels: Arc::new(labels),
        }
    }

    /// Returns the publication version, starting at zero for a fresh session.
    #[must_use]
    pub(crate) const fn version(&self) -> u64 {
        self.version
    }

    /// Returns the label vector this publication recorded.
    #[must_use]
    pub(crate) fn labels(&self) -> Arc<Vec<usize>> {
        Arc::clone(&self.labels)
    }
}

impl fmt::Debug for ClusteringSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClusteringSnapshot")
            .field("version", &self.version)
            .field("label_count", &self.labels.len())
            .finish()
    }
}

/// Returns the version of the snapshot that follows `current`.
///
/// Versions advance by exactly one per successful refresh and saturate at
/// `u64::MAX`. Reaching the limit needs 2^64 successful refreshes on one
/// session, and the only alternative — a new error variant for an unreachable
/// state — is forbidden by the plan's interface tolerance, so the boundary is
/// documented rather than rejected. At the limit a refresh republishes the
/// snapshot without advancing the counter.
const fn next_snapshot_version(current: u64) -> u64 {
    current.saturating_add(1)
}

/// The session-owned single writer for published clustering snapshots.
///
/// The publisher is created once, by the session constructor, and never
/// replaced: [`Self::publish_next`] takes `&mut self`, so the compiler rejects
/// concurrent writers, and replacing the publisher would freeze every reader
/// that already cloned its shared cell.
#[derive(Debug)]
pub(super) struct SnapshotPublisher {
    /// Writer-local copy of the published snapshot.
    ///
    /// The session's own accessors read this copy, so they take no lock and
    /// [`Self::publish_next`] never has to load the shared cell before storing
    /// to it.
    latest: Arc<ClusteringSnapshot>,
    /// Publication cell shared with every reader handle.
    shared: Arc<RwLock<Arc<ClusteringSnapshot>>>,
}

impl SnapshotPublisher {
    /// Creates a publisher whose published snapshot is version 0 with no
    /// labels.
    #[must_use]
    pub(super) fn new() -> Self {
        let initial = Arc::new(ClusteringSnapshot::new(0, Vec::new()));
        Self {
            latest: Arc::clone(&initial),
            shared: Arc::new(RwLock::new(initial)),
        }
    }

    /// Returns the most recently published snapshot from the writer-local
    /// copy.
    #[must_use]
    pub(super) const fn latest(&self) -> &Arc<ClusteringSnapshot> {
        &self.latest
    }

    /// Publishes `labels` as the next snapshot version.
    ///
    /// The next snapshot is built before the lock is taken, the shared cell is
    /// replaced under a write guard, the guard is released, and only then is
    /// the previous snapshot dropped and the writer-local copy updated. Each
    /// critical section therefore copies or replaces a single pointer, and
    /// freeing an old snapshot never happens under the lock.
    ///
    /// Neither critical section can panic, but a poisoned lock is still
    /// recovered with [`PoisonError::into_inner`]: propagating a poisoned lock
    /// from an infallible publication would be worse than the poison itself.
    pub(super) fn publish_next(&mut self, labels: Vec<usize>) {
        let next = Arc::new(ClusteringSnapshot::new(
            next_snapshot_version(self.latest.version()),
            labels,
        ));
        let previous = {
            let mut published = self.shared.write().unwrap_or_else(PoisonError::into_inner);
            std::mem::replace(&mut *published, Arc::clone(&next))
        };
        drop(previous);
        self.latest = next;
    }

    /// Seeds the published snapshot for tests that cannot reach a boundary by
    /// refreshing.
    ///
    /// The version must not move backwards: readers rely on the published
    /// sequence never decreasing, so a regression here would hide a real
    /// monotonicity defect behind a test fixture.
    #[cfg(test)]
    pub(super) fn seed_for_test(&mut self, snapshot: ClusteringSnapshot) {
        debug_assert!(
            snapshot.version() >= self.latest.version(),
            "test seeding must not decrease the published version"
        );
        let seeded = Arc::new(snapshot);
        {
            let mut published = self.shared.write().unwrap_or_else(PoisonError::into_inner);
            *published = Arc::clone(&seeded);
        }
        self.latest = seeded;
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for snapshot construction and version arithmetic.

    use pretty_assertions::assert_eq;
    use rstest::rstest;

    use super::{ClusteringSnapshot, SnapshotPublisher, next_snapshot_version};

    #[rstest]
    #[case::zero_advances(0, 1)]
    #[case::one_advances(1, 2)]
    #[case::ordinary_value(41, 42)]
    #[case::below_the_limit(u64::MAX - 1, u64::MAX)]
    #[case::at_the_limit_stays(u64::MAX, u64::MAX)]
    fn next_snapshot_version_cases(#[case] current: u64, #[case] expected: u64) {
        assert_eq!(next_snapshot_version(current), expected);
    }

    #[test]
    fn fresh_publisher_holds_an_empty_version_zero_snapshot() {
        let publisher = SnapshotPublisher::new();
        let latest: &std::sync::Arc<ClusteringSnapshot> = publisher.latest();
        assert_eq!(latest.version(), 0);
        assert!(latest.labels().is_empty());
    }
}
