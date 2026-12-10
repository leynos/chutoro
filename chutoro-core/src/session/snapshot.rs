//! Immutable clustering snapshots and their single-writer publication cell.
//!
//! A refresh computes a new label vector and publishes it as one immutable,
//! versioned value. Readers obtain the most recently published value through
//! [`super::SnapshotReader`] without waiting for a refresh, and the writer
//! never waits for reader code or for a snapshot a reader still holds.
//!
//! This module supplies:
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

use super::snapshot_reader::SnapshotReader;

/// An immutable, versioned record of one published clustering state.
///
/// The version advances once per successful refresh. The labels cover the
/// points `[0, label count)` that had been appended when the refresh
/// published: after [`crate::ClusteringSession::append`] without a following
/// refresh, the snapshot is shorter than
/// [`crate::ClusteringSession::point_count`], so index labels by the snapshot
/// length rather than by the point count.
///
/// All fields are private. Roadmap item 12.1.1 extends this type (design
/// §13.1) without breaking callers. `Eq` is deliberately not derived, so a
/// later floating-point field can be added; `PartialEq` remains useful for
/// tests.
#[derive(Clone, PartialEq)]
pub struct ClusteringSnapshot {
    /// Monotonic version assigned by the publisher, starting at zero.
    version: u64,
    /// Flat cluster labels, one per point appended before the publication.
    labels: Arc<Vec<usize>>,
}

impl ClusteringSnapshot {
    /// Constructs the value a publication records.
    ///
    /// Only the publisher and crate tests construct snapshots; callers can
    /// only obtain one that was already published.
    pub(super) fn new(version: u64, labels: Vec<usize>) -> Self {
        Self {
            version,
            labels: Arc::new(labels),
        }
    }

    /// Returns the publication version, starting at zero for a fresh session.
    ///
    /// The version belongs to the same publication as [`Self::labels`] (design
    /// §13.1); roadmap item 12.1.1 may add a dedicated version newtype.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use chutoro_core::{
    /// #     ChutoroBuilder, ChutoroError, DataSource, DataSourceError,
    /// #     MetricDescriptor,
    /// # };
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
    /// # }
    /// # fn main() -> Result<(), ChutoroError> {
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 3.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .build_session(source)?;
    ///
    /// let empty = session.snapshot();
    /// assert_eq!(empty.version(), 0);
    ///
    /// session.append(&[0, 1, 2, 3])?;
    /// session.refresh()?;
    /// assert_eq!(session.snapshot().version(), 1);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }

    /// Returns the label vector this publication recorded.
    ///
    /// The returned `Arc` is the same allocation the session and every reader
    /// observe for this publication, so holding it keeps that exact label
    /// vector alive. Its length is the snapshot's point coverage, not
    /// necessarily the session's current point count.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use chutoro_core::{
    /// #     ChutoroBuilder, ChutoroError, DataSource, DataSourceError,
    /// #     MetricDescriptor,
    /// # };
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
    /// # }
    /// # fn main() -> Result<(), ChutoroError> {
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 3.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .build_session(source)?;
    /// session.append(&[0, 1, 2, 3])?;
    /// session.refresh()?;
    ///
    /// let labels = session.snapshot().labels();
    /// assert_eq!(labels.len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn labels(&self) -> Arc<Vec<usize>> {
        Arc::clone(&self.labels)
    }

    /// Returns the recorded labels as a borrowed slice.
    ///
    /// Use this when the caller only reads labels; it avoids an `Arc` clone.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use std::sync::Arc;
    /// # use chutoro_core::{
    /// #     ChutoroBuilder, ChutoroError, DataSource, DataSourceError,
    /// #     MetricDescriptor,
    /// # };
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
    /// # }
    /// # fn main() -> Result<(), ChutoroError> {
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 3.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .build_session(source)?;
    /// session.append(&[0, 1, 2, 3])?;
    /// session.refresh()?;
    ///
    /// let snapshot = session.snapshot();
    /// assert_eq!(snapshot.label_slice().len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn label_slice(&self) -> &[usize] {
        self.labels.as_slice()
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

    /// Creates a reader handle over this publisher's shared cell.
    #[must_use]
    pub(super) fn reader(&self) -> SnapshotReader {
        SnapshotReader {
            shared: Arc::clone(&self.shared),
        }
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
    /// recovered with [`PoisonError::into_inner`] and reported with the
    /// standard `chutoro::poison_recovery` warning: propagating a poisoned
    /// lock from an infallible publication would be worse than the poison
    /// itself.
    pub(super) fn publish_next(&mut self, labels: Vec<usize>) {
        let next = Arc::new(ClusteringSnapshot::new(
            next_snapshot_version(self.latest.version()),
            labels,
        ));
        let (previous, recovered) = {
            let (mut published, recovered) = match self.shared.write() {
                Ok(guard) => (guard, false),
                Err(poisoned) => (PoisonError::into_inner(poisoned), true),
            };
            let previous = std::mem::replace(&mut *published, Arc::clone(&next));
            drop(published);
            (previous, recovered)
        };
        if recovered {
            report_poison_recovery();
        }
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
        let recovered = {
            let (mut published, recovered) = match self.shared.write() {
                Ok(guard) => (guard, false),
                Err(poisoned) => (PoisonError::into_inner(poisoned), true),
            };
            *published = Arc::clone(&seeded);
            drop(published);
            recovered
        };
        if recovered {
            report_poison_recovery();
        }
        self.latest = seeded;
    }
}

/// The `resource` field naming the publication cell in recovery warnings.
pub(super) const PUBLICATION_RESOURCE: &str = "session.snapshot_publication";

/// Emits the repository-standard warning for a recovered publication lock.
///
/// The developers' guide requires every acquisition that recovers a poisoned
/// lock to report on the `chutoro::poison_recovery` target, with the fixed
/// message and a `resource` naming the lock.
pub(super) fn report_poison_recovery() {
    tracing::warn!(
        target: "chutoro::poison_recovery",
        resource = PUBLICATION_RESOURCE,
        "recovered from a poisoned lock"
    );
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
