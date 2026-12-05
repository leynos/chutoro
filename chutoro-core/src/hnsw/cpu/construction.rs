//! Constructors and bulk-build entry points for [`CpuHnsw`].

use std::{
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use rand::{SeedableRng, rngs::SmallRng};
use rayon::prelude::*;
use tracing::{field, info_span};

use crate::{
    DataSource,
    hnsw::{
        EdgeHarvest,
        distance_cache::DistanceCache,
        error::HnswError,
        graph::{Graph, NodeContext},
        params::HnswParams,
        validate::validate_distance,
    },
};

use super::{CpuHnsw, rng::build_worker_rngs};

/// Constructor operations measured by [`record_constructor`].
#[derive(Clone, Copy, Debug)]
enum ConstructorOperation {
    /// [`CpuHnsw::build`].
    Build,
    /// [`CpuHnsw::build_with_edges`].
    BuildWithEdges,
    /// [`CpuHnsw::with_capacity`].
    WithCapacity,
}

impl ConstructorOperation {
    /// Return the stable span and metric label for this operation.
    const fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::BuildWithEdges => "build_with_edges",
            Self::WithCapacity => "with_capacity",
        }
    }
}

/// Record one constructor's span, completion event, and latency metric.
///
/// The span and event are INFO-level, so the default `warn` filter hides them
/// on a normal run and `RUST_LOG=info` opts in. The closure is synchronous by
/// construction: the bulk constructors never hold a runtime across an await.
/// Duration and outcome are recorded after the closure returns, including an
/// early error that never reached the graph.
fn record_constructor<T>(
    operation: ConstructorOperation,
    construct: impl FnOnce() -> Result<T, HnswError>,
) -> Result<T, HnswError> {
    let span = info_span!(
        "hnsw.constructor",
        operation = operation.as_str(),
        outcome = field::Empty,
        duration_seconds = field::Empty,
    );
    let started = Instant::now();
    let result = span.in_scope(construct);
    let elapsed = started.elapsed();
    let outcome = if result.is_ok() { "ok" } else { "error" };
    span.record("outcome", outcome);
    span.record("duration_seconds", elapsed.as_secs_f64());
    tracing::info!(
        parent: &span,
        operation = operation.as_str(),
        outcome,
        duration_seconds = elapsed.as_secs_f64(),
        "HNSW constructor completed"
    );
    record_constructor_duration(operation, outcome, elapsed);
    result
}

/// Record the constructor latency histogram when the `metrics` feature is on.
///
/// `with_capacity` is a nested component of `build` and `build_with_edges`:
/// those constructors call it through their shared initial setup, so one build
/// emits both samples. The labels let consumers select one operation rather
/// than summing them.
#[cfg(feature = "metrics")]
fn record_constructor_duration(
    operation: ConstructorOperation,
    outcome: &'static str,
    elapsed: Duration,
) {
    metrics::describe_histogram!(
        "chutoro.hnsw.constructor.duration_seconds",
        metrics::Unit::Seconds,
        "Wall time of a bulk HNSW constructor in seconds, labelled by operation \
         (`build`, `build_with_edges`, `with_capacity`) and outcome (`ok`, \
         `error`). `with_capacity` is a nested component when a build calls it."
    );
    metrics::histogram!(
        "chutoro.hnsw.constructor.duration_seconds",
        "operation" => operation.as_str(),
        "outcome" => outcome,
    )
    .record(elapsed.as_secs_f64());
}

/// Discard constructor latency when metrics are not compiled.
#[cfg(not(feature = "metrics"))]
const fn record_constructor_duration(
    _operation: ConstructorOperation,
    _outcome: &'static str,
    _elapsed: Duration,
) {
}

impl CpuHnsw {
    /// Builds a new HNSW index from the provided [`DataSource`].
    ///
    /// The first item seeds the entry point; remaining items are dispatched
    /// across Rayon workers, with each insertion serialized by the internal
    /// insert mutex (single-writer semantics). This method uses the
    /// non-harvesting collector path, whose `WANTS_EDGES = false` flag skips
    /// `extract_candidate_edges`, so no per-insert edge vector is allocated.
    ///
    /// Use [`Self::build_with_edges`] if you need candidate edges for MST
    /// construction.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{CpuHnsw, DataSource, DataSourceError, HnswParams, MetricDescriptor};
    ///
    /// struct Dummy(Vec<f32>);
    /// impl DataSource for Dummy {
    ///     fn len(&self) -> usize { self.0.len() }
    ///     fn name(&self) -> &str { "dummy" }
    ///     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    ///         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    ///         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    ///         Ok((a - b).abs())
    ///     }
    ///     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("test") }
    /// }
    ///
    /// let params = HnswParams::new(2, 4).expect("params must be valid");
    /// let index = CpuHnsw::build(&Dummy(vec![0.0, 1.0, 2.0]), params)
    ///     .expect("build must succeed");
    /// assert_eq!(index.len(), 3);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] when initialization or a source-backed insertion
    /// fails.
    pub fn build<D: DataSource + Sync>(source: &D, params: HnswParams) -> Result<Self, HnswError> {
        record_constructor(ConstructorOperation::Build, || {
            let index = Self::build_initial(source, params)?;
            let items = source.len();

            // Non-harvesting path: `try_for_each` discards per-node results, and
            // the `NoopCollector` insertion reports `WANTS_EDGES = false`, so
            // neither candidate edges nor a per-insert edge vector are ever
            // built.
            if items > 1 {
                (1..items)
                    .into_par_iter()
                    .try_for_each(|node| index.insert(node, source))?;
            }

            Ok(index)
        })
    }

    /// Builds an HNSW index and returns candidate edges for MST construction.
    ///
    /// The first item seeds the entry point (no edges harvested for it).
    /// Remaining items are dispatched across Rayon workers (each insertion
    /// is serialized by the internal insert mutex), with edges accumulated
    /// via `map` → `reduce` into a global edge list.
    ///
    /// The returned edges are sorted by insertion sequence for deterministic
    /// ordering, then by the natural `Ord` (distance, source, target, sequence).
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{CpuHnsw, DataSource, DataSourceError, HnswParams, MetricDescriptor};
    ///
    /// struct Dummy(Vec<f32>);
    /// impl DataSource for Dummy {
    ///     fn len(&self) -> usize { self.0.len() }
    ///     fn name(&self) -> &str { "dummy" }
    ///     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    ///         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    ///         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    ///         Ok((a - b).abs())
    ///     }
    ///     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("test") }
    /// }
    ///
    /// let params = HnswParams::new(2, 4).expect("params");
    /// let (index, edges) = CpuHnsw::build_with_edges(&Dummy(vec![0.0, 1.0, 2.0]), params)
    ///     .expect("build");
    ///
    /// assert_eq!(index.len(), 3);
    /// // Edges connect nodes discovered during insertion
    /// assert!(edges.iter().all(|e| e.source() < 3 && e.target() < 3));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] when initialization, insertion, or edge harvesting
    /// fails.
    pub fn build_with_edges<D: DataSource + Sync>(
        source: &D,
        params: HnswParams,
    ) -> Result<(Self, EdgeHarvest), HnswError> {
        record_constructor(ConstructorOperation::BuildWithEdges, || {
            let index = Self::build_initial(source, params)?;
            let items = source.len();

            // Node 0 has no edges to harvest (it's the entry point with no prior
            // nodes).
            let edges = if items > 1 {
                EdgeHarvest::from_parallel_inserts(&index, source, items)?
            } else {
                EdgeHarvest::default()
            };

            Ok((index, edges))
        })
    }

    /// Shared initial setup for both `build` and `build_with_edges`.
    ///
    /// Creates the index and installs the entry point (node 0) while still
    /// running single-threaded, before either caller dispatches any Rayon
    /// work. The entry point is written directly through the graph write lock
    /// and does not take `insert_mutex`, because no other thread can observe
    /// the index yet.
    ///
    /// Both callers then insert nodes `1..items` on Rayon workers. Each of
    /// those insertions is serialized by `insert_mutex`, so Rayon provides
    /// worker dispatch rather than concurrent graph mutation.
    fn build_initial<D: DataSource + Sync>(
        source: &D,
        params: HnswParams,
    ) -> Result<Self, HnswError> {
        let items = source.len();
        if items == 0 {
            return Err(HnswError::EmptyBuild);
        }
        let index = Self::with_capacity(params, items)?;
        let level = index.sample_level()?;
        let sequence = index.allocate_sequence();
        let node_ctx = NodeContext {
            node: 0,
            level,
            sequence,
        };
        validate_distance(
            Some(&index.distance_cache),
            source,
            node_ctx.node,
            node_ctx.node,
        )?;
        index.write_graph(|graph| Self::insert_initial(graph, node_ctx))?;
        index.len.store(1, Ordering::Relaxed);

        Ok(index)
    }

    /// Creates an empty index with the desired capacity.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{CpuHnsw, HnswParams};
    /// let params = HnswParams::new(2, 8).expect("params");
    /// let index = CpuHnsw::with_capacity(params, 16).expect("capacity must be > 0");
    /// assert!(index.is_empty());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HnswError::InvalidParameters`] when `capacity` is zero.
    pub fn with_capacity(params: HnswParams, capacity: usize) -> Result<Self, HnswError> {
        record_constructor(ConstructorOperation::WithCapacity, || {
            if capacity == 0 {
                return Err(HnswError::InvalidParameters {
                    reason: "capacity must be greater than zero".into(),
                });
            }
            #[cfg(feature = "metrics")]
            {
                metrics::describe_counter!(
                    "chutoro.hnsw.reconciliation.healed_nodes_total",
                    metrics::Unit::Count,
                    "Nodes re-linked to the entry after removed-edge \
                     reconciliation isolated them at the base layer."
                );
                metrics::describe_counter!(
                    "chutoro.hnsw.reconciliation.orphan_scrubs_total",
                    metrics::Unit::Count,
                    "Orphaned forward edges removed by deferred scrubs, \
                     labelled by base or upper layer."
                );
                metrics::describe_counter!(
                    "chutoro.hnsw.trim.jobs_submitted_total",
                    metrics::Unit::Count,
                    "Trim jobs submitted for scoring at the insertion boundary, \
                     counted once per non-empty batch. A batch that fails scoring \
                     still counts every job it was given."
                );
                metrics::describe_histogram!(
                    "chutoro.hnsw.trim.duration_seconds",
                    metrics::Unit::Seconds,
                    "Wall time to score one batch of trim jobs on the thread \
                     holding the insertion mutex."
                );
            }

            let base_seed = params.rng_seed();
            let worker_rngs = build_worker_rngs(base_seed);

            let cache = DistanceCache::new(*params.distance_cache_config());
            let graph = Graph::with_capacity(params.clone(), capacity);

            Ok(Self {
                rng: Mutex::new(SmallRng::seed_from_u64(base_seed)),
                worker_rngs,
                graph: Arc::new(RwLock::new(graph)),
                distance_cache: cache,
                insert_mutex: Mutex::new(()),
                next_sequence: AtomicU64::new(0),
                len: AtomicUsize::new(0),
                graph_poison_reported: AtomicBool::new(false),
                params,
            })
        })
    }
}
