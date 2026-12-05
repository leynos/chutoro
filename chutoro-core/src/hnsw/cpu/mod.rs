//! CPU-resident HNSW implementation that drives insertion, search, and
//! invariant checking for the chutoro graph. Coordinates Rayon workers,
//! sharded RNGs, and the shared distance cache while exposing the public
//! `CpuHnsw` API used by the CLI and tests.

mod collectors;
mod construction;
pub(super) mod internal;
pub(super) mod rng;
pub(super) mod trim;

#[cfg(test)]
pub(super) mod test_helpers;

use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
};

use rand::rngs::SmallRng;

use crate::DataSource;

use super::{
    distance_cache::DistanceCache,
    error::HnswError,
    graph::{ApplyContext, Graph, NodeContext, SearchContext},
    helpers::{EnsureQueryArgs, ensure_query_present, normalize_neighbour_order},
    insert::{PlanningInputs, extract_candidate_edges},
    invariants::HnswInvariantChecker,
    params::HnswParams,
    types::{CandidateEdge, Neighbour},
};

use self::collectors::{EdgeCollector, NoopCollector, VecCollector};

/// Parallel CPU HNSW index coordinating insertions through two-phase locking.
#[derive(Debug)]
pub struct CpuHnsw {
    /// Immutable HNSW configuration shared by insertions and searches.
    pub(super) params: HnswParams,
    /// Concurrent graph protected by reader-writer locking.
    pub(super) graph: Arc<RwLock<Graph>>,
    /// Fallback generator used outside Rayon worker threads.
    rng: Mutex<SmallRng>,
    /// Per-worker generators that avoid contention during level sampling.
    worker_rngs: Vec<Mutex<SmallRng>>,
    /// Shared cache of distances computed during graph operations.
    distance_cache: DistanceCache,
    /// Serializes each whole insertion, giving the index single-writer
    /// semantics: one worker samples, plans, applies, scores, and commits
    /// while the others wait. Rayon supplies worker dispatch, not concurrent
    /// graph mutation.
    ///
    /// The lock is intentionally not narrowed. No benchmark has identified it
    /// as a bottleneck at the input sizes the HNSW build benchmark exercises,
    /// and finer-grained coordination would add complexity without a
    /// demonstrated gain. The rationale is recorded in the concurrency model
    /// of `docs/chutoro-design.md` (§6.1); §12.6 depends on this
    /// serialization.
    insert_mutex: Mutex<()>,
    /// Monotonic sequence assigning deterministic order to inserted nodes.
    next_sequence: AtomicU64,
    /// Number of nodes currently committed to the graph.
    len: AtomicUsize,
    /// Whether a diagnostic invariant pass has reported a poisoned graph lock.
    ///
    /// Invariant checks recover from a poisoned graph rather than returning
    /// [`HnswError::LockPoisoned`]; the flag keeps that recovery to one
    /// warning per index because the poison flag is never cleared.
    pub(super) graph_poison_reported: AtomicBool,
}

impl CpuHnsw {
    /// Inserts a node into the graph, performing search under a shared lock.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{CpuHnsw, DataSource, DataSourceError, HnswParams, MetricDescriptor};
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor {
    /// #         MetricDescriptor::new("test")
    /// #     }
    /// # }
    /// let params = HnswParams::new(2, 4).expect("params");
    /// let data = Dummy(vec![0.0, 2.0, 4.0]);
    /// let index = CpuHnsw::with_capacity(params, data.len()).expect("index must allocate");
    ///
    /// // The first insertion seeds the entry point; the second links to it.
    /// index.insert(0, &data).expect("first insert must succeed");
    /// index.insert(1, &data).expect("second insert must succeed");
    /// assert_eq!(index.len(), 2);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] when the source, graph, or insertion operation
    /// cannot complete.
    pub fn insert<D: DataSource + Sync>(&self, node: usize, source: &D) -> Result<(), HnswError> {
        self.insert_with_collector(node, source, &mut NoopCollector)
    }

    /// Inserts a node and returns the candidate edges discovered during planning.
    ///
    /// This is used internally by
    /// [`crate::hnsw::EdgeHarvest::from_parallel_inserts`] to
    /// accumulate edges via Rayon `map` → `reduce` for MST construction.
    fn insert_with_edges<D: DataSource + Sync>(
        &self,
        node: usize,
        source: &D,
    ) -> Result<Vec<CandidateEdge>, HnswError> {
        let mut collector = VecCollector::new();
        self.insert_with_collector(node, source, &mut collector)?;
        Ok(collector.into_inner())
    }

    /// Inserts a node into the graph and returns harvested candidate edges.
    ///
    /// This method performs the same insertion as [`Self::insert`], but returns
    /// the candidate edges discovered during the HNSW search phase. These edges
    /// can be used for incremental MST updates in clustering workflows.
    ///
    /// The first node inserted into an empty index returns an empty vector
    /// because there are no prior nodes to connect to. Subsequent insertions
    /// return edges connecting the new node to its nearest neighbours at each
    /// layer of the HNSW graph.
    ///
    /// # Errors
    ///
    /// Returns [`HnswError::DuplicateNode`] if the node has already been
    /// inserted. Returns other [`HnswError`] variants for invalid parameters,
    /// lock poisoning, or data source failures.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_core::{CpuHnsw, DataSource, DataSourceError, HnswParams};
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> chutoro_core::MetricDescriptor {
    /// #         chutoro_core::MetricDescriptor::new("test")
    /// #     }
    /// # }
    /// let params = HnswParams::new(2, 4).expect("params");
    /// let data = Dummy(vec![0.0, 2.0, 4.0]);
    /// let index = CpuHnsw::with_capacity(params, data.len()).expect("index must allocate");
    ///
    /// // Seed the entry point, then insert a new node and harvest candidate edges.
    /// let first_edges = index.insert_harvesting(0, &data).expect("first insert must succeed");
    /// assert!(first_edges.is_empty(), "entry point insert should not harvest edges");
    ///
    /// let edges = index.insert_harvesting(1, &data).expect("insert must succeed");
    /// assert!(!edges.is_empty(), "inserted node should have candidate edges");
    /// ```
    pub fn insert_harvesting<D: DataSource + Sync>(
        &self,
        node: usize,
        source: &D,
    ) -> Result<Vec<CandidateEdge>, HnswError> {
        self.insert_with_edges(node, source)
    }

    /// Core insertion logic parameterized by edge collection strategy.
    ///
    /// [`EdgeCollector::WANTS_EDGES`] is checked before edge extraction, so a
    /// collector that does not observe edges — [`NoopCollector`], used by
    /// `CpuHnsw::build` — skips `extract_candidate_edges` entirely and
    /// allocates no per-insert edge vector. The insertion itself remains
    /// single-writer: `insert_mutex` is held across planning, apply, trim
    /// scoring, and commit.
    fn insert_with_collector<D: DataSource + Sync, C: EdgeCollector>(
        &self,
        node: usize,
        source: &D,
        collector: &mut C,
    ) -> Result<(), HnswError> {
        let _insertion_guard = self
            .insert_mutex
            .lock()
            .map_err(|_| HnswError::LockPoisoned {
                resource: "insert mutex",
            })?;
        let level = self.sample_level()?;
        let sequence = self.allocate_sequence();
        let node_ctx = NodeContext {
            node,
            level,
            sequence,
        };
        if self.try_insert_initial(node_ctx, source)? {
            self.len.store(1, Ordering::Relaxed);
            return Ok(());
        }

        let cache = &self.distance_cache;
        let plan = self.read_graph(|graph| {
            graph.insertion_planner().plan(&PlanningInputs {
                ctx: node_ctx,
                params: &self.params,
                source,
                cache: Some(cache),
            })
        })?;

        // Extract candidate edges before consuming the plan. Collectors
        // that never observe edges skip both the extraction allocation and
        // the collect call; the constant lets each monomorphization elide
        // the branch.
        if C::WANTS_EDGES {
            let edges = extract_candidate_edges(node, sequence, &plan);
            collector.collect(edges);
        }

        let (prepared, trim_jobs) = self.write_graph(|graph| {
            let mut executor = graph.insertion_executor();
            executor.apply(
                node_ctx,
                ApplyContext {
                    params: &self.params,
                    plan,
                },
            )
        })?;
        let trim_results = self.score_trim_jobs_with_metrics(trim_jobs, source)?;
        self.write_graph(|graph| {
            let mut executor = graph.insertion_executor();
            executor.commit(prepared, trim_results)
        })?;
        self.len.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Searches the index for the `ef` closest neighbours of `query`.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{CpuHnsw, DataSource, DataSourceError, HnswParams};
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// # }
    /// let params = HnswParams::new(2, 4).expect("params");
    /// let data = Dummy(vec![0.0, 1.0, 3.5]);
    /// let index = CpuHnsw::build(&data, params).expect("build must succeed");
    /// let neighbours = index
    ///     .search(&data, 0, std::num::NonZeroUsize::new(2).unwrap())
    ///     .expect("search must succeed");
    /// assert_eq!(neighbours[0].id, 0);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`HnswError`] when the graph is empty, its lock cannot be
    /// acquired, or the source cannot provide a required distance.
    pub fn search<D: DataSource + Sync>(
        &self,
        source: &D,
        query: usize,
        ef: NonZeroUsize,
    ) -> Result<Vec<Neighbour>, HnswError> {
        let graph = self.read_graph_guard()?;
        let entry = graph.entry().ok_or(HnswError::GraphEmpty)?;
        let searcher = graph.searcher();
        let mut current = entry.node;
        for level in (1..=entry.level).rev() {
            current = searcher.greedy_search_layer(
                Some(&self.distance_cache),
                source,
                SearchContext {
                    query,
                    entry: current,
                    level,
                },
            )?;
        }
        let mut neighbours = searcher.search_layer(
            Some(&self.distance_cache),
            source,
            SearchContext {
                query,
                entry: current,
                level: 0,
            }
            .with_ef(ef.get()),
        )?;
        normalize_neighbour_order(&mut neighbours);
        ensure_query_present(
            &self.distance_cache,
            EnsureQueryArgs {
                source,
                query,
                ef,
                neighbours: &mut neighbours,
            },
        )?;
        Ok(neighbours)
    }

    /// Returns the number of nodes that have been inserted.
    #[must_use]
    #[rustfmt::skip]
    pub fn len(&self) -> usize { self.len.load(Ordering::Relaxed) }

    /// Returns whether the index currently stores no nodes.
    #[must_use]
    #[rustfmt::skip]
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// Returns a handle for checking structural invariants.
    #[must_use]
    pub const fn invariants(&self) -> HnswInvariantChecker<'_> {
        HnswInvariantChecker::new(self)
    }
}

#[cfg(test)]
mod collector_tests;

#[cfg(test)]
mod construction_tests;

#[cfg(test)]
mod trim_tests;

#[cfg(test)]
mod unit_tests;
