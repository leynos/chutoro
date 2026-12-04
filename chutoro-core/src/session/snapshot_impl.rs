//! Snapshot accessors for [`super::ClusteringSession`].
//!
//! The session struct and its lightweight read accessors stay in
//! `session/mod.rs`; this module holds the two snapshot-read methods and their
//! threaded example, which keeps `mod.rs` below the repository's per-file size
//! cap.

use std::sync::Arc;

use super::{ClusteringSession, ClusteringSnapshot, SnapshotReader};
use crate::DataSource;

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Returns the most recent published snapshot.
    ///
    /// This reads the session's writer-local copy and takes no lock. The
    /// returned `Arc` is the same allocation a reader's [`SnapshotReader::snapshot`]
    /// call returns, so [`Self::labels`] and a reader load never disagree while
    /// no refresh runs.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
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
    /// session.append(&[0, 1, 2, 3])?;
    /// session.refresh()?;
    ///
    /// let snapshot = session.snapshot();
    /// assert_eq!(snapshot.version(), session.snapshot_version());
    /// assert_eq!(snapshot.label_slice().len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn snapshot(&self) -> Arc<ClusteringSnapshot> {
        Arc::clone(self.published.latest())
    }

    /// Returns a detached reader handle for the latest published snapshot.
    ///
    /// The returned [`SnapshotReader`] is `Clone + Send + Sync + 'static` and
    /// does not borrow the session, so clones can live on worker threads while
    /// this thread keeps calling [`Self::append`] and [`Self::refresh`]. A
    /// reader never waits for a refresh, and publication never waits for
    /// reader code or for a snapshot a reader still holds.
    ///
    /// The handle reads the session's publication cell for its whole life.
    /// After the session is dropped it keeps returning the final published
    /// snapshot.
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
    /// let (published_tx, published_rx) = std::sync::mpsc::channel();
    /// std::thread::scope(|scope| {
    ///     scope.spawn(move || {
    ///         published_rx.recv().expect("the writer must signal publication");
    ///         let snapshot = reader.snapshot();
    ///         assert_eq!(snapshot.version(), 1);
    ///         assert_eq!(snapshot.label_slice().len(), 4);
    ///     });
    ///
    ///     session.append(&[0, 1, 2, 3])?;
    ///     session.refresh()?;
    ///     published_tx.send(()).expect("the reader thread must be listening");
    ///     Ok::<(), ChutoroError>(())
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn snapshot_reader(&self) -> SnapshotReader {
        self.published.reader()
    }
}
