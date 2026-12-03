//! CPU-backed session types for incremental clustering workflows.
//!
//! This module provides the public session surface used by the roadmap's
//! incremental clustering work. The session owns configuration, an allocated
//! HNSW index, and the backing data source. It currently supports append-only
//! insertion and buffers harvested candidate edges for later refresh work.

use std::sync::Arc;

use crate::{CandidateEdge, CpuHnsw, DataSource, DataSourceError, MetricDescriptor};

pub use config::{SessionConfig, SessionRefreshPolicy};
pub use snapshot::ClusteringSnapshot;
pub use snapshot_reader::SnapshotReader;

/// A live clustering session for append-oriented incremental clustering.
///
/// The current implementation allocates an empty HNSW index and records the
/// configuration and backing source. Calls to [`Self::append`] insert point
/// indices through the public HNSW edge-harvesting path and retain harvested
/// candidate edges for the next [`Self::refresh`], which republishes the label
/// snapshot returned by [`Self::labels`]. Bootstrap and seeded constructors
/// arrive with later roadmap items.
///
/// ## Concurrency model
///
/// `append` and `refresh` require `&mut self`, so exactly one writer mutates
/// the live index and edge buffers. [`Self::snapshot_reader`] returns a
/// cloneable [`SnapshotReader`] that does not borrow the session: clones can
/// move to any number of threads while the writer keeps appending and
/// refreshing.
///
/// A reader's [`SnapshotReader::snapshot`] call returns the version and labels
/// of one publication as a single [`ClusteringSnapshot`], so a reader cannot
/// observe a torn pair. Publication replaces one `Arc` inside a short write
/// critical section, and each reader load clones one `Arc` inside a short read
/// critical section; neither side waits for a refresh or for the other side's
/// work. A snapshot a reader still holds stays unchanged and never delays the
/// writer. [`Self::labels`] and [`Self::snapshot_version`] read the writer's
/// own copy and take no lock.
///
/// The progress tests in `session/tests/snapshot_reader.rs` verify that a
/// writer publishes while another thread holds a snapshot, and that the
/// session-wide `RwLock` pattern this contract replaces does block the writer.
///
/// ## `pending_edges` memory usage
///
/// `pending_edges` accumulates [`CandidateEdge`] values as points are
/// inserted. Each `CandidateEdge` has a raw field payload of
/// `2 × size_of::<usize>() + size_of::<f32>() + size_of::<u64>()` bytes (two
/// endpoint indices, one `f32` distance, and one `u64` sequence). The struct is
/// then rounded up to its 8-byte alignment, which makes it 32 bytes on 64-bit
/// targets.
/// In the worst case a session that has inserted *N* points
/// will hold at most *N* × *M* edges, where *M* is the HNSW `max_connections`
/// parameter (default 16). For 10 000 points with `M = 16`, the
/// 10 000 × 16 × 32-byte buffer is ~5.12 MB — modest for a transient buffer,
/// but callers must be aware that
/// `pending_edges` grows without bound until a future `refresh()` call
/// (roadmap item 11.1.4) drains it. Long-lived sessions inserting very many
/// points should plan for a periodic refresh cadence or monitor the per-point
/// harvest volume via the `chutoro.session.harvested_edges` counter (enabled
/// with the `metrics` Cargo feature).
///
/// # Examples
/// ```rust,no_run
/// use std::sync::Arc;
///
/// use chutoro_core::{
///     ChutoroBuilder, ChutoroError, ClusteringSession, DataSource,
///     DataSourceError, MetricDescriptor,
/// };
///
/// struct Dummy(Vec<f32>);
///
/// impl DataSource for Dummy {
///     fn len(&self) -> usize { self.0.len() }
///     fn name(&self) -> &str { "dummy" }
///     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
///         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
///         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
///         Ok((a - b).abs())
///     }
///     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
/// }
///
/// # fn main() -> Result<(), ChutoroError> {
/// let source = Arc::new(Dummy(vec![0.0, 1.0]));
/// let mut session: ClusteringSession<Dummy> = ChutoroBuilder::new()
///     .build_session(source)?;
///
/// session.append(&[0, 1])?;
///
/// assert_eq!(session.point_count(), 2);
/// assert_eq!(session.snapshot_version(), 0);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct ClusteringSession<D: DataSource + Send + Sync> {
    /// Validated clustering and refresh configuration.
    config: SessionConfig,
    /// Incrementally maintained nearest-neighbour index.
    index: CpuHnsw,
    /// Core-distance value for each appended point.
    core_distances: Vec<f32>,
    /// Marks core-distance slots that require recomputation.
    dirty_core_distances: Vec<bool>,
    /// Raw candidate edges retained by the most recent refresh.
    ///
    /// Once a real rebuild has run this holds the selected MST edges. During
    /// warm-up it holds the harvested candidate pool instead: no tree exists
    /// below `min_cluster_size`, and discarding the pool would lose edges HNSW
    /// never re-harvests.
    mst_backbone: Vec<CandidateEdge>,
    /// Retained non-MST candidate edges; empty until roadmap item 11.2.5.
    historical_edges: Vec<CandidateEdge>,
    /// Candidate edges harvested since the prior refresh.
    pending_edges: Vec<CandidateEdge>,
    /// Single-writer publication cell for the label snapshot.
    ///
    /// The publisher owns the writer-local copy every session accessor reads
    /// and the shared cell reader handles observe. It is created once, here in
    /// the constructor path, and never replaced; see
    /// [`snapshot::SnapshotPublisher`] for the publication contract.
    published: snapshot::SnapshotPublisher,
    /// Test-only pause that fires inside the next refresh computation.
    ///
    /// The reader-side non-blocking regression installs it so a refresh can be
    /// held after its core-distance recompute and before its rebuild, proving
    /// a reader load completes while the writer is mid-computation. A
    /// regression that held a publication lock across the computation would
    /// block the reader and fail that test's deadline.
    #[cfg(test)]
    refresh_pause: Option<refresh_impl::RefreshPause>,
    /// Backing data source used by HNSW and clustering computations.
    source: Arc<D>,
    /// Input length at the most recent refresh snapshot.
    last_refresh_len: usize,
    /// Monotonic clock used to measure optional session metrics.
    #[cfg(feature = "metrics")]
    clock: std::sync::Arc<dyn clock::MonotonicClock>,
}

// Verify ClusteringSession is Send + Sync when its DataSource is Send + Sync.
// _DummySrc is Send by default (no non-Send fields); the compiler enforces the
// bound at the call site of assert_send_sync.
const _: fn() = || {
    const fn assert_send_sync<T: Send + Sync>() {}

    struct _DummySrc;

    impl DataSource for _DummySrc {
        fn len(&self) -> usize {
            0
        }

        fn name(&self) -> &'static str {
            "_dummy"
        }

        fn distance(&self, _i: usize, _j: usize) -> std::result::Result<f32, DataSourceError> {
            Ok(0.0)
        }

        fn metric_descriptor(&self) -> MetricDescriptor {
            MetricDescriptor::new("_dummy")
        }
    }

    assert_send_sync::<ClusteringSession<_DummySrc>>();
};

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Returns the validated configuration used by the session.
    #[must_use]
    pub const fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// Returns the number of points currently inserted into the session.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.index.len()
    }

    /// Returns the most recent published snapshot version.
    ///
    /// Reading the version takes no lock: it reads the writer-local copy in
    /// the session's publication cell. The version is part of the published
    /// snapshot rather than a separate field, so it always belongs to the same
    /// publication as [`Self::labels`].
    #[must_use]
    pub fn snapshot_version(&self) -> u64 {
        self.published.latest().version()
    }

    /// Returns the label snapshot published by the most recent refresh.
    ///
    /// The vector has one entry per appended point; its length equals
    /// [`Self::point_count`] after every successful [`Self::refresh`]. The
    /// snapshot is immutable and reference-counted, so reading it never blocks
    /// a writer, and a refresh publishes a new snapshot by swapping the `Arc`
    /// rather than mutating this one. Before the first successful refresh the
    /// snapshot is empty.
    ///
    /// # Examples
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
    /// assert_eq!(session.labels().len(), 4);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn labels(&self) -> Arc<Vec<usize>> {
        self.published.latest().labels()
    }

    /// Returns the recomputed core distance for `point`.
    ///
    /// Returns `None` when `point` has not been inserted into the session,
    /// when it is out of range for the internal source-indexed storage, or
    /// when its dirty bit is set because a recompute has not filled the cell
    /// since insertion. Non-finite cells are also treated as unavailable.
    ///
    /// # Examples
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
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(1)
    ///     .build_session(source)?;
    ///
    /// session.append(&[0, 1, 2])?;
    /// assert_eq!(session.core_distance(0), None);
    ///
    /// session.recompute_core_distances()?;
    /// assert_eq!(session.core_distance(0), Some(1.0));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn core_distance(&self, point: usize) -> Option<f32> {
        debug_assert_eq!(self.dirty_core_distances.len(), self.core_distances.len());
        if self
            .dirty_core_distances
            .get(point)
            .copied()
            .unwrap_or(true)
        {
            return None;
        }
        self.core_distances
            .get(point)
            .copied()
            .filter(|distance| distance.is_finite())
    }
}

#[cfg(feature = "metrics")]
mod clock;
mod config;
mod core_distance;
mod core_updates;
mod refresh;
mod refresh_impl;
mod session_impl;
mod snapshot;
mod snapshot_impl;
mod snapshot_reader;

#[cfg(test)]
mod tests;
