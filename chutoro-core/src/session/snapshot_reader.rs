//! The public reader handle for published clustering snapshots.
//!
//! [`SnapshotReader`] is a cloneable, `Send + Sync + 'static` handle over the
//! publication cell that [`super::snapshot::SnapshotPublisher`] writes. It
//! never borrows the session, so a program can hand clones to any number of
//! worker threads while one writer keeps appending and refreshing.
//!
//! A reader's critical section is one `Arc` clone under a shared lock. It never
//! waits for a refresh, and the writer never waits for reader code or for a
//! snapshot a reader still holds.

use std::{
    fmt,
    sync::{Arc, PoisonError, RwLock},
};

use super::snapshot::{ClusteringSnapshot, report_poison_recovery};

/// A cloneable handle that reads the latest published clustering snapshot.
///
/// Handles are created by [`crate::ClusteringSession::snapshot_reader`] and can
/// be cloned freely, including into other threads. A handle keeps working
/// after its session is dropped, returning the final published snapshot.
///
/// Prefer [`Self::snapshot`] when version and labels are both needed: it
/// returns one consistent value. [`Self::snapshot_version`] is a cheap
/// "has anything changed?" check and cannot be paired with a later load.
///
/// A panic while the publication lock is held poisons it. Each accessor
/// recovers the last published snapshot and reports the recovery with the
/// standard `chutoro::poison_recovery` warning, whose `resource` is
/// `session.snapshot_publication`, so one panicking thread cannot stop
/// readers.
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
/// let reader = session.snapshot_reader();
/// session.append(&[0, 1, 2, 3])?;
/// session.refresh()?;
///
/// let snapshot = reader.snapshot();
/// assert_eq!(snapshot.version(), 1);
/// assert_eq!(snapshot.label_slice().len(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct SnapshotReader {
    /// Publication cell shared with the session's publisher.
    ///
    /// The field is visible to the session module so the publisher can
    /// construct a handle; callers only ever receive one from
    /// [`crate::ClusteringSession::snapshot_reader`].
    pub(super) shared: Arc<RwLock<Arc<ClusteringSnapshot>>>,
}

impl SnapshotReader {
    /// Returns the most recently published snapshot as one consistent value.
    ///
    /// The version and labels always come from the same publication, even if
    /// the writer publishes again while the caller works with the result. The
    /// returned `Arc` keeps that publication alive, unchanged, for as long as
    /// the caller holds it.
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
    /// let reader = session.snapshot_reader();
    ///
    /// let empty = reader.snapshot();
    /// assert_eq!(empty.version(), 0);
    /// assert!(empty.label_slice().is_empty());
    ///
    /// session.append(&[0, 1, 2, 3])?;
    /// session.refresh()?;
    /// assert_eq!(reader.snapshot().version(), 1);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn snapshot(&self) -> Arc<ClusteringSnapshot> {
        let (published, recovered) = match self.shared.read() {
            Ok(guard) => (guard, false),
            Err(poisoned) => (PoisonError::into_inner(poisoned), true),
        };
        let snapshot = Arc::clone(&published);
        drop(published);
        if recovered {
            report_poison_recovery();
        }
        snapshot
    }

    /// Returns the version of the most recently published snapshot.
    ///
    /// This is a cheap change check: it reads one `u64` under a shared lock and
    /// releases the lock before returning. It cannot be paired with a later
    /// [`Self::snapshot`] call, because a refresh may publish in between; use
    /// [`Self::snapshot`] when version and labels must agree.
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
    /// let source = Arc::new(Dummy(vec![0.0, 1.0]));
    /// let session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .build_session(source)?;
    /// let reader = session.snapshot_reader();
    /// assert_eq!(reader.snapshot_version(), 0);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn snapshot_version(&self) -> u64 {
        let (version, recovered) = {
            let (published, recovered) = match self.shared.read() {
                Ok(guard) => (guard, false),
                Err(poisoned) => (PoisonError::into_inner(poisoned), true),
            };
            (published.version(), recovered)
        };
        if recovered {
            report_poison_recovery();
        }
        version
    }
}

impl fmt::Debug for SnapshotReader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let version = self.snapshot_version();
        formatter
            .debug_struct("SnapshotReader")
            .field("version", &version)
            .finish()
    }
}
