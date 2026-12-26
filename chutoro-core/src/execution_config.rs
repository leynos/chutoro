//! Validated execution policy shared by batch and session construction.
//!
//! `ExecutionConfig` is an internal composition value. The builder creates it
//! once after validation, then passes it to either `Chutoro` or `SessionConfig`
//! so both execution paths preserve the same clustering policy.

use std::num::NonZeroUsize;

#[cfg(feature = "cpu")]
use crate::{HierarchyConfig, HnswParams};

/// Validated clustering settings shared by all execution paths.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ExecutionConfig {
    /// Validated minimum number of items required for a retained cluster.
    min_cluster_size: NonZeroUsize,
    /// Whether the whole dataset may be returned as one cluster.
    allow_single_cluster: bool,
    #[cfg(feature = "cpu")]
    /// Validated HNSW construction and search policy for CPU execution.
    hnsw_params: HnswParams,
}

impl ExecutionConfig {
    /// Creates a configuration from values already validated by the builder.
    #[cfg(feature = "cpu")]
    pub(crate) const fn new(min_cluster_size: NonZeroUsize, hnsw_params: HnswParams) -> Self {
        Self {
            min_cluster_size,
            allow_single_cluster: false,
            hnsw_params,
        }
    }

    /// Creates a configuration from values already validated by the builder.
    #[cfg(not(feature = "cpu"))]
    pub(crate) const fn new(min_cluster_size: NonZeroUsize) -> Self {
        Self {
            min_cluster_size,
            allow_single_cluster: false,
        }
    }

    /// Sets whether the whole dataset may be returned as one cluster.
    #[must_use]
    pub(crate) const fn with_allow_single_cluster(mut self, allow: bool) -> Self {
        self.allow_single_cluster = allow;
        self
    }

    /// Returns whether the whole dataset may be returned as one cluster.
    pub(crate) const fn allow_single_cluster(&self) -> bool {
        self.allow_single_cluster
    }

    /// Returns the label-extraction settings for batch runs and sessions.
    #[cfg(feature = "cpu")]
    pub(crate) const fn hierarchy_config(&self) -> HierarchyConfig {
        HierarchyConfig::new(self.min_cluster_size)
            .with_allow_single_cluster(self.allow_single_cluster)
    }

    /// Returns the validated minimum cluster size.
    pub(crate) const fn min_cluster_size(&self) -> NonZeroUsize {
        self.min_cluster_size
    }

    /// Returns the HNSW parameters for CPU execution.
    #[cfg(feature = "cpu")]
    pub(crate) const fn hnsw_params(&self) -> &HnswParams {
        &self.hnsw_params
    }
}
