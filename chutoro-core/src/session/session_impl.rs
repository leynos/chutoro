//! Append and construction implementation for [`super::ClusteringSession`].
//!
//! The session struct and accessors remain in `session/mod.rs`; this module
//! holds the mutating behaviour that wires [`super::SessionConfig`],
//! [`crate::CpuHnsw`], the backing [`crate::DataSource`], and optional metrics
//! timing together. That split keeps the public session surface small while
//! preserving the same inherent methods for callers.

use std::sync::Arc;

use super::{ClusteringSession, SessionConfig, snapshot::SnapshotPublisher};
use crate::{ChutoroError, CpuHnsw, DataSource, DataSourceError, HnswError, Result};
use tracing::{debug, instrument, warn};

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Build the data-source bounds error for an invalid append index.
    fn append_index_error(&self, index: usize) -> ChutoroError {
        ChutoroError::DataSource {
            data_source: Arc::from(self.source.name()),
            error: DataSourceError::OutOfBounds { index },
        }
    }

    /// Map an HNSW operation failure into this session's domain error.
    pub(super) fn map_hnsw_error(&self, error: HnswError) -> ChutoroError {
        error.into_chutoro_error(Arc::from(self.source.name()))
    }

    /// Convert an HNSW allocation failure into a structured session error.
    fn map_index_allocation_error(source: &D, error: HnswError) -> ChutoroError {
        let chutoro_error = error.into_chutoro_error(Arc::from(source.name()));
        warn!(
            error = ?chutoro_error,
            "CpuHnsw index allocation failed; returning CpuHnswFailure"
        );
        chutoro_error
    }

    /// Describe metrics emitted by session mutation and core-distance recompute.
    #[cfg(feature = "metrics")]
    fn describe_session_metrics() {
        metrics::describe_counter!(
            "chutoro.session.append.errors_total",
            "Total number of append failures, labelled by reason."
        );
        metrics::describe_counter!(
            "chutoro.session.append.auto_refreshes_total",
            "Successful automatic snapshot publications from append."
        );
        metrics::describe_histogram!(
            "chutoro.session.append.point_seconds",
            metrics::Unit::Seconds,
            "Per-point HNSW insertion latency in seconds."
        );
        metrics::describe_counter!(
            "chutoro.session.harvested_edges",
            metrics::Unit::Count,
            "Total harvested candidate edges buffered for refresh."
        );
        metrics::describe_counter!(
            "chutoro.session.core_distance.queries_total",
            "Total HNSW searches used for session core-distance recompute."
        );
        metrics::describe_counter!(
            "chutoro.session.core_distance.recomputed_existing",
            "Total existing points recomputed after appearing near new points."
        );
        metrics::describe_counter!(
            "chutoro.session.core_distance.appends_left_dirty_total",
            "Recompute calls that started with one or more dirty core distances."
        );
        metrics::describe_counter!(
            "chutoro.session.core_distance.errors_total",
            "Total number of core-distance recompute failures, labelled by reason."
        );
        metrics::describe_histogram!(
            "chutoro.session.core_distance.touched_existing_per_recompute",
            metrics::Unit::Count,
            "Existing-point fan-out touched by incremental core-distance recompute."
        );
        metrics::describe_histogram!(
            "chutoro.session.core_distance.recompute_seconds",
            metrics::Unit::Seconds,
            "Session core-distance recompute duration in seconds."
        );
        metrics::describe_histogram!(
            "chutoro.session.refresh.seconds",
            metrics::Unit::Seconds,
            "Session refresh duration in seconds, including core-distance recompute."
        );
        metrics::describe_counter!(
            "chutoro.session.refresh.errors_total",
            "Total number of refresh failures, labelled by reason."
        );
        metrics::describe_histogram!(
            "chutoro.session.refresh.candidate_edges",
            metrics::Unit::Count,
            "Candidate edges merged by a refresh: backbone, historical, and pending."
        );
        metrics::describe_histogram!(
            "chutoro.session.refresh.cluster_count",
            metrics::Unit::Count,
            "Distinct labels in the snapshot published by a refresh."
        );
    }

    /// Construct a session from an already attempted HNSW allocation.
    fn new_with_index_result(
        config: SessionConfig,
        source: Arc<D>,
        index_result: std::result::Result<CpuHnsw, HnswError>,
    ) -> Result<Self> {
        let index = index_result
            .map_err(|error| Self::map_index_allocation_error(source.as_ref(), error))?;
        debug!(
            min_cluster_size = %config.min_cluster_size(),
            "ClusteringSession allocated: empty HNSW index ready"
        );

        #[cfg(feature = "metrics")]
        Self::describe_session_metrics();

        Ok(Self {
            config,
            index,
            core_distances: Vec::with_capacity(source.len()),
            dirty_core_distances: Vec::with_capacity(source.len()),
            mst_backbone: Vec::new(),
            historical_edges: Vec::new(),
            pending_edges: Vec::new(),
            published: SnapshotPublisher::new(),
            #[cfg(test)]
            refresh_pause: None,
            source,
            #[cfg(feature = "metrics")]
            clock: std::sync::Arc::new(super::clock::StdMonotonicClock),
        })
    }

    /// Allocate an HNSW index at `capacity` and construct its session.
    fn new_with_capacity(config: SessionConfig, source: Arc<D>, capacity: usize) -> Result<Self> {
        let index = CpuHnsw::with_capacity(config.hnsw_params().clone(), capacity);
        Self::new_with_index_result(config, source, index)
    }

    /// Construct an empty session using the source length as its capacity.
    pub(crate) fn new(config: SessionConfig, source: Arc<D>) -> Result<Self> {
        let capacity = source.len().max(1);
        Self::new_with_capacity(config, source, capacity)
    }

    #[cfg(test)]
    pub(crate) fn new_failing_for_test(config: SessionConfig, source: Arc<D>) -> Result<Self> {
        Self::new_with_index_result(
            config,
            source,
            Err(HnswError::InvalidParameters {
                reason: "test-injected HNSW construction failure".to_owned(),
            }),
        )
    }

    /// Replaces the clock used for per-point latency metrics.
    ///
    /// Only available under `#[cfg(all(feature = "metrics", test))]` so the
    /// production constructor signature is unchanged.
    #[cfg(all(feature = "metrics", test))]
    pub(crate) fn with_clock_for_test(
        mut self,
        clock: std::sync::Arc<dyn super::clock::MonotonicClock>,
    ) -> Self {
        self.clock = clock;
        self
    }

    /// Derive the backlog from the same snapshot that readers observe.
    fn refresh_backlog(&self) -> usize {
        self.point_count()
            .saturating_sub(self.published.latest().label_slice().len())
    }

    /// Check once at the batch boundary, including on an empty retry.
    fn refresh_if_due(&mut self) -> Result<()> {
        let policy = self.config.refresh_policy();
        let Some(threshold) = policy.refresh_every_n() else {
            return Ok(());
        };
        let backlog = self.refresh_backlog();
        if !policy.is_refresh_due(backlog) {
            return Ok(());
        }

        debug!(backlog, %threshold, "automatic session refresh due");
        if let Err(error) = self.refresh() {
            warn!(backlog, %threshold, ?error, "automatic session refresh failed");
            #[cfg(feature = "metrics")]
            metrics::counter!(
                "chutoro.session.append.errors_total",
                "reason" => "auto_refresh"
            )
            .increment(1);
            return Err(error);
        }
        #[cfg(feature = "metrics")]
        metrics::counter!("chutoro.session.append.auto_refreshes_total").increment(1);
        Ok(())
    }

    /// Inserts a batch and refreshes once if the configured threshold is due.
    ///
    /// ## Automatic refresh
    ///
    /// The default policy leaves publication to the caller. With a threshold
    /// of `n`, a successful call leaves fewer than `n` points unpublished.
    /// After all insertions succeed, even an empty batch triggers one
    /// [`Self::refresh`] if at least `n` points await publication. Such a
    /// backlog on entry is possible only after an earlier error. A successful
    /// manual or automatic refresh restarts the count. To publish at each
    /// boundary, start with no backlog and append `indices.chunks(n)` one
    /// chunk at a time.
    ///
    /// A triggering append may take as long as a `refresh()`. It runs searches
    /// on the Rayon pool and reprocesses the whole edge set. Each automatic
    /// publication requires at least `n` new points since the last publication.
    /// This bounds frequency only. Small thresholds can be expensive.
    ///
    /// ## Contiguity requirement
    ///
    /// Across the session's lifetime the appended indices must form the
    /// contiguous prefix `[0, point_count)`. HNSW node ids are the source
    /// indices, and both core-distance storage and label extraction are
    /// indexed by them, so this method accepts a non-contiguous sequence such
    /// as `&[0, 1, 3]` while [`Self::refresh`] then rejects the session with
    /// [`crate::ChutoroError::CpuMstFailure`] carrying `INVALID_NODE_ID`.
    /// Append contiguous prefixes, including after a partial failure, so the
    /// session stays refreshable.
    ///
    /// # Errors
    ///
    /// Returns [`ChutoroError::DataSource`] when the backing source rejects an
    /// index or distance query. Returns [`ChutoroError::CpuHnswFailure`] when
    /// the HNSW adapter reports a structural failure — including duplicate
    /// indices (detected by [`CpuHnsw::insert_harvesting`] and mapped from
    /// `HnswError::DuplicateNode`), non-finite distances, lock poisoning, or
    /// graph invariant violations. A poisoned lock requires a new session.
    ///
    /// An insertion failure skips refresh. An automatic refresh propagates
    /// any [`Self::refresh`] error and leaves the previous snapshot visible.
    /// Both failures retain successful insertions and buffered edges. A gap
    /// causes repeated refresh failures until you append the missing index
    /// or rebuild the session.
    ///
    /// Save `before = session.point_count()` before calling this method. On
    /// error, `inserted = session.point_count() - before` equals `indices.len()`
    /// for a refresh failure and is smaller for an insertion failure.
    /// Correct an input rejected before graph mutation and resume with
    /// `session.append(&indices[inserted..])`. An empty suffix retries a due
    /// refresh without reinserting points. The count cannot prove rollback.
    /// Rebuild after lock poisoning, a graph invariant violation, or any
    /// insertion error that may have left the graph partially updated.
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
    /// let policy = chutoro_core::SessionRefreshPolicy::manual()
    ///     .with_refresh_every_n(std::num::NonZeroUsize::new(2));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .with_session_refresh_policy(policy)
    ///     .build_session(source)?;
    ///
    /// session.append(&[0, 1])?;
    /// assert_eq!(session.snapshot_version(), 1);
    /// assert_eq!(session.labels().len(), 2);
    /// # Ok(())
    /// # }
    /// ```
    #[instrument(skip(self, indices), fields(count = indices.len()), level = "debug")]
    pub fn append(&mut self, indices: &[usize]) -> Result<()> {
        for &index in indices {
            self.insert_point(index)?;
        }
        self.refresh_if_due()
    }

    /// Retain the edges and dirty state for one successful insertion.
    fn insert_point(&mut self, index: usize) -> Result<()> {
        if index >= self.source.len() {
            warn!(
                index,
                source_len = self.source.len(),
                "append rejected: index out of bounds"
            );
            #[cfg(feature = "metrics")]
            metrics::counter!(
                "chutoro.session.append.errors_total",
                "reason" => "out_of_bounds"
            )
            .increment(1);
            return Err(self.append_index_error(index));
        }

        #[cfg(feature = "metrics")]
        let t0 = self.clock.now();

        let edges = self
            .index
            .insert_harvesting(index, self.source.as_ref())
            .map_err(|error| {
                let chutoro_error = self.map_hnsw_error(error);
                warn!(
                    index,
                    error = ?chutoro_error,
                    "append rejected: HNSW insertion failed"
                );
                #[cfg(feature = "metrics")]
                metrics::counter!(
                    "chutoro.session.append.errors_total",
                    "reason" => "hnsw_failure"
                )
                .increment(1);
                chutoro_error
            })?;

        #[cfg(feature = "metrics")]
        metrics::histogram!("chutoro.session.append.point_seconds")
            .record(self.clock.now().duration_since(t0).as_secs_f64());

        let harvested = edges.len();
        self.pending_edges.extend(edges);
        self.mark_core_distance_dirty(index);

        #[cfg(feature = "metrics")]
        metrics::counter!("chutoro.session.harvested_edges").increment(harvested as u64);

        debug!(
            index,
            harvested, "append: point inserted and edges buffered"
        );
        Ok(())
    }
}
