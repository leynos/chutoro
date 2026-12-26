//! Builder utilities for configuring Chutoro orchestration.
//!
//! Exposes the execution strategy selection surface and builder validation used before constructing [`Chutoro`] instances.

use std::num::NonZeroUsize;

#[cfg(feature = "cpu")]
use std::sync::Arc;

#[cfg(feature = "cpu")]
use crate::{ClusteringSession, DataSource, HnswParams, SessionConfig, SessionRefreshPolicy};
use crate::{Result, chutoro::Chutoro, error::ChutoroError, execution_config::ExecutionConfig};
#[cfg(feature = "cpu")]
use tracing::debug;
use tracing::warn;

/// Indicates how [`Chutoro`] selects a compute backend when [`Chutoro::run`] is
/// invoked.
///
/// `Auto` resolves backends deterministically. Today it runs the CPU backend
/// (enabled by the default `cpu` feature). Once a real GPU backend ships, it
/// will select the GPU implementation when available and fall back to the CPU
/// otherwise so behaviour stays stable across builds.
///
/// # Examples
/// ```
/// use chutoro_core::ExecutionStrategy;
///
/// let strategy = ExecutionStrategy::Auto;
/// assert!(matches!(strategy, ExecutionStrategy::Auto));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionStrategy {
    /// Allow the library to select an appropriate backend automatically.
    Auto,
    /// Restrict execution to the CPU implementation.
    CpuOnly,
    /// Prefer a GPU implementation if one is available.
    GpuPreferred,
}

/// Configures and constructs [`Chutoro`] instances.
///
/// # Examples
/// ```
/// use chutoro_core::{ChutoroBuilder, ExecutionStrategy};
///
/// let chutoro = ChutoroBuilder::new()
///     .with_min_cluster_size(8)
///     .with_execution_strategy(ExecutionStrategy::CpuOnly)
///     .build()
///     .expect("builder configuration is valid");
/// assert_eq!(chutoro.min_cluster_size().get(), 8);
/// assert_eq!(chutoro.execution_strategy(), ExecutionStrategy::CpuOnly);
/// ```
#[derive(Debug, Clone)]
pub struct ChutoroBuilder {
    /// Requested minimum number of items per resulting cluster.
    min_cluster_size: usize,
    /// Whether the whole dataset may be returned as one cluster.
    allow_single_cluster: bool,
    /// Backend-selection policy used by constructed orchestrators.
    execution_strategy: ExecutionStrategy,
    /// Optional upper bound for estimated peak memory usage.
    max_bytes: Option<u64>,
    #[cfg(feature = "cpu")]
    /// HNSW construction parameters carried into CPU sessions.
    hnsw_params: HnswParams,
    #[cfg(feature = "cpu")]
    /// Policy controlling CPU-session refreshes after inserts.
    session_refresh_policy: SessionRefreshPolicy,
}

/// Reason a GPU-preferred configuration cannot be constructed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuRejectionReason {
    /// The build does not include a GPU backend.
    BackendNotCompiled,
    #[cfg(feature = "cpu")]
    /// Clustering sessions have only a CPU implementation.
    SessionsCpuOnly,
}

impl GpuRejectionReason {
    /// Return the stable explanation used in diagnostics.
    #[rustfmt::skip]
    const fn as_str(self) -> &'static str {
        match self {
            Self::BackendNotCompiled => "GPU backend unavailable",
            #[cfg(feature = "cpu")]
            Self::SessionsCpuOnly => "sessions are unconditionally CPU-only",
        }
    }
}

impl Default for ChutoroBuilder {
    fn default() -> Self {
        Self {
            min_cluster_size: 5,
            allow_single_cluster: false,
            execution_strategy: ExecutionStrategy::Auto,
            max_bytes: None,
            #[cfg(feature = "cpu")]
            hnsw_params: HnswParams::default(),
            #[cfg(feature = "cpu")]
            session_refresh_policy: SessionRefreshPolicy::manual(),
        }
    }
}

impl ChutoroBuilder {
    /// Creates a builder populated with default parameters.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{ChutoroBuilder, ExecutionStrategy};
    ///
    /// let builder = ChutoroBuilder::new();
    /// assert_eq!(builder.min_cluster_size(), 5);
    /// assert_eq!(builder.execution_strategy(), ExecutionStrategy::Auto);
    /// ```
    #[rustfmt::skip]
    #[must_use]
    pub fn new() -> Self { Self::default() }

    /// Overrides the minimum cluster size.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// let builder = ChutoroBuilder::new().with_min_cluster_size(10);
    /// assert_eq!(builder.min_cluster_size(), 10);
    /// ```
    #[must_use]
    pub const fn with_min_cluster_size(mut self, size: usize) -> Self {
        self.min_cluster_size = size;
        self
    }

    /// Returns the configured minimum cluster size.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// let builder = ChutoroBuilder::new().with_min_cluster_size(3);
    /// assert_eq!(builder.min_cluster_size(), 3);
    /// ```
    #[rustfmt::skip]
    #[must_use]
    pub const fn min_cluster_size(&self) -> usize { self.min_cluster_size }

    /// Sets whether the whole dataset may be returned as one cluster.
    ///
    /// Off by default, because stability scoring favours the whole dataset.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// let builder = ChutoroBuilder::new().with_allow_single_cluster(true);
    /// assert!(builder.allow_single_cluster());
    /// ```
    #[must_use]
    pub const fn with_allow_single_cluster(mut self, allow: bool) -> Self {
        self.allow_single_cluster = allow;
        self
    }

    /// Returns whether the whole dataset may be returned as one cluster.
    #[rustfmt::skip]
    #[must_use]
    pub const fn allow_single_cluster(&self) -> bool { self.allow_single_cluster }

    /// Sets the execution strategy to use when running the algorithm.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{ChutoroBuilder, ExecutionStrategy};
    ///
    /// let builder = ChutoroBuilder::new().with_execution_strategy(ExecutionStrategy::CpuOnly);
    /// assert_eq!(builder.execution_strategy(), ExecutionStrategy::CpuOnly);
    /// ```
    #[must_use]
    pub const fn with_execution_strategy(mut self, strategy: ExecutionStrategy) -> Self {
        self.execution_strategy = strategy;
        self
    }

    /// Returns the currently configured execution strategy.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{ChutoroBuilder, ExecutionStrategy};
    ///
    /// let builder = ChutoroBuilder::new().with_execution_strategy(ExecutionStrategy::CpuOnly);
    /// assert_eq!(builder.execution_strategy(), ExecutionStrategy::CpuOnly);
    /// ```
    #[rustfmt::skip]
    #[must_use]
    pub const fn execution_strategy(&self) -> ExecutionStrategy { self.execution_strategy }

    /// Sets an upper bound on estimated peak memory (in bytes).
    ///
    /// When set, [`Chutoro::run`] will compute a pre-flight estimate and
    /// return [`ChutoroError::MemoryLimitExceeded`] if the estimate exceeds
    /// this limit.  Omit this call to leave the guard disabled (the default).
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// let builder = ChutoroBuilder::new().with_max_bytes(1_073_741_824);
    /// assert_eq!(builder.max_bytes(), Some(1_073_741_824));
    /// ```
    #[must_use]
    pub const fn with_max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Returns the configured memory limit, if any.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// assert_eq!(ChutoroBuilder::new().max_bytes(), None);
    /// ```
    #[rustfmt::skip]
    #[must_use]
    pub const fn max_bytes(&self) -> Option<u64> { self.max_bytes }

    /// Sets the HNSW parameters used by CPU execution and sessions.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::{ChutoroBuilder, HnswParams};
    ///
    /// let params = HnswParams::new(8, 32).expect("params must be valid");
    /// let builder = ChutoroBuilder::new().with_hnsw_params(params.clone());
    /// assert_eq!(builder.hnsw_params(), &params);
    /// ```
    #[cfg(feature = "cpu")]
    #[must_use]
    pub const fn with_hnsw_params(mut self, params: HnswParams) -> Self {
        self.hnsw_params = params;
        self
    }

    /// Returns the HNSW parameters used by CPU execution and sessions.
    #[cfg(feature = "cpu")]
    #[must_use]
    pub const fn hnsw_params(&self) -> &HnswParams {
        &self.hnsw_params
    }

    /// Sets the refresh policy carried into clustering sessions.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    ///
    /// use chutoro_core::{ChutoroBuilder, SessionRefreshPolicy};
    ///
    /// let policy = SessionRefreshPolicy::manual()
    ///     .with_refresh_every_n(NonZeroUsize::new(16));
    /// let builder = ChutoroBuilder::new().with_session_refresh_policy(policy);
    /// assert_eq!(builder.session_refresh_policy(), &policy);
    /// ```
    #[cfg(feature = "cpu")]
    #[must_use]
    pub const fn with_session_refresh_policy(mut self, policy: SessionRefreshPolicy) -> Self {
        self.session_refresh_policy = policy;
        self
    }

    /// Returns the refresh policy used for session construction.
    #[cfg(feature = "cpu")]
    #[must_use]
    pub const fn session_refresh_policy(&self) -> &SessionRefreshPolicy {
        &self.session_refresh_policy
    }

    /// Validates the configuration and constructs a [`Chutoro`] instance.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::ChutoroBuilder;
    ///
    /// let chutoro = ChutoroBuilder::new().build().expect("configuration is valid");
    /// assert_eq!(chutoro.min_cluster_size().get(), 5);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ChutoroError`] when the configured cluster size or execution
    /// strategy is invalid for the enabled backends.
    pub fn build(self) -> Result<Chutoro> {
        let min_cluster_size = self.validate_min_cluster_size()?;
        let gpu_rejection_reason =
            (!cfg!(feature = "gpu")).then_some(GpuRejectionReason::BackendNotCompiled);
        self.validate_execution_strategy(gpu_rejection_reason)?;

        #[cfg(feature = "cpu")]
        let execution_config = ExecutionConfig::new(min_cluster_size, self.hnsw_params);
        #[cfg(not(feature = "cpu"))]
        let execution_config = ExecutionConfig::new(min_cluster_size);

        Ok(Chutoro::new(
            execution_config.with_allow_single_cluster(self.allow_single_cluster),
            self.execution_strategy,
            self.max_bytes,
        ))
    }

    /// Constructs an empty [`ClusteringSession`] from the current builder
    /// configuration.
    ///
    /// The session is initialized without seeding the HNSW index or performing a
    /// batch bootstrap; [`ClusteringSession::point_count`] and
    /// [`ClusteringSession::snapshot_version`] will both be `0` on the returned
    /// session. Empty and undersized sources are accepted — source length is not
    /// validated against `min_cluster_size` at construction time.
    ///
    /// Sessions are CPU-only. Calling this method with
    /// [`ExecutionStrategy::GpuPreferred`] returns an error regardless of compiled
    /// features.
    ///
    /// # Errors
    ///
    /// Returns [`ChutoroError::InvalidMinClusterSize`] when `min_cluster_size` is
    /// `0` (i.e. when [`ChutoroBuilder::with_min_cluster_size`] was called with
    /// `0`).
    ///
    /// Returns [`ChutoroError::BackendUnavailable`] when the builder's execution
    /// strategy is [`ExecutionStrategy::GpuPreferred`]; sessions are
    /// unconditionally CPU-only.
    ///
    /// Returns [`ChutoroError::CpuHnswFailure`] when the underlying `CpuHnsw`
    /// index cannot be allocated (e.g. the HNSW library reports an internal
    /// construction error).
    #[cfg(feature = "cpu")]
    pub fn build_session<D: DataSource + Send + Sync>(
        self,
        source: Arc<D>,
    ) -> Result<ClusteringSession<D>> {
        let min_cluster_size = self.validate_min_cluster_size()?;
        self.validate_execution_strategy(Some(GpuRejectionReason::SessionsCpuOnly))?;
        let execution_config = ExecutionConfig::new(min_cluster_size, self.hnsw_params)
            .with_allow_single_cluster(self.allow_single_cluster);
        let config = SessionConfig::new(execution_config, self.session_refresh_policy);
        debug!(
            min_cluster_size = %config.min_cluster_size(),
            "build_session: constructing empty ClusteringSession"
        );

        ClusteringSession::new(config, source)
    }

    /// Convert the configured cluster size to its required non-zero form.
    fn validate_min_cluster_size(&self) -> Result<NonZeroUsize> {
        NonZeroUsize::new(self.min_cluster_size).ok_or_else(|| {
            warn!(
                got = self.min_cluster_size,
                "build rejected: min_cluster_size must be non-zero"
            );
            ChutoroError::InvalidMinClusterSize {
                got: self.min_cluster_size,
            }
        })
    }

    /// Reject a GPU-preferred strategy when its required backend is unavailable.
    fn validate_execution_strategy(
        &self,
        gpu_rejection_reason: Option<GpuRejectionReason>,
    ) -> Result<()> {
        if matches!(self.execution_strategy, ExecutionStrategy::GpuPreferred)
            && let Some(reason) = gpu_rejection_reason
        {
            warn!(
                requested = ?ExecutionStrategy::GpuPreferred,
                rejection_reason = %reason.as_str(),
                "build rejected: GpuPreferred strategy requested but {}",
                reason.as_str()
            );
            return Err(ChutoroError::BackendUnavailable {
                requested: ExecutionStrategy::GpuPreferred,
            });
        }

        Ok(())
    }
}
