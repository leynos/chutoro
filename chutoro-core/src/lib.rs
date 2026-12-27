//! Chutoro core library.

mod backend;
#[cfg(feature = "metrics")]
mod batch_metrics;
mod builder;
mod chutoro;
mod clustering_quality;
#[cfg(feature = "cpu")]
mod core_distance;
#[cfg(feature = "cpu")]
mod cpu_pipeline;
mod datasource;
mod distance;
mod error;
mod execution_config;
#[cfg(feature = "cpu")]
mod hierarchy;
#[cfg(feature = "cpu")]
mod hnsw;
mod memory;
#[cfg(feature = "cpu")]
mod mst;
#[cfg(feature = "cpu")]
mod ordered_results;
mod result;
#[cfg(feature = "cpu")]
mod session;

pub use crate::{
    builder::{ChutoroBuilder, ExecutionStrategy},
    chutoro::Chutoro,
    clustering_quality::{
        ClusteringQualityError, ClusteringQualityScore, adjusted_rand_index,
        clustering_quality_score, normalized_mutual_information,
    },
    datasource::{DataSource, MetricDescriptor, PointPair},
    distance::{
        CosineNorms, Distance, DistanceError, Norm, Result as DistanceResult, VectorKind,
        cosine_distance, euclidean_distance,
    },
    error::{ChutoroError, ChutoroErrorCode, DataSourceError, DataSourceErrorCode, Result},
    memory::{estimate_peak_bytes, format_bytes},
    result::{ClusterId, ClusteringResult, NonContiguousClusterIds},
};

#[cfg(feature = "cpu")]
pub use crate::memory::{
    batch_search_width, estimate_peak_bytes_for_hnsw_params,
    estimate_peak_bytes_for_hnsw_params_with_concurrency,
};

#[cfg(feature = "cpu")]
/// Shared core-distance selection rule; requires the `cpu` feature.
pub use crate::core_distance::core_distance_from_neighbours;

#[cfg(feature = "cpu")]
/// CPU-accelerated HNSW index components; requires the `cpu` feature.
pub use crate::hnsw::{
    CandidateEdge, CpuHnsw, DistanceCacheConfig, EdgeHarvest, HnswError, HnswErrorCode,
    HnswInvariant, HnswInvariantChecker, HnswInvariantViolation, HnswParams, Neighbour,
};

#[cfg(feature = "cpu")]
/// CPU minimum spanning tree (MST) utilities; requires the `cpu` feature.
pub use crate::mst::{MinimumSpanningForest, MstEdge, MstError, MstErrorCode, parallel_kruskal};

#[cfg(feature = "cpu")]
/// Hierarchy extraction utilities for the CPU pipeline; requires the `cpu` feature.
pub use crate::hierarchy::{
    HierarchyConfig, HierarchyError, HierarchyErrorCode, extract_labels_from_mst,
};

#[cfg(feature = "cpu")]
/// CPU incremental clustering session types; requires the `cpu` feature.
pub use crate::session::{
    ClusteringSession, ClusteringSnapshot, SessionConfig, SessionRefreshPolicy, SnapshotReader,
};

#[doc(hidden)]
#[cfg(all(feature = "bench-internals", not(kani)))]
pub mod bench_internals {
    //! Kernels for this workspace's instruction-count benchmarks: sequential
    //! steps measured apart from Rayon work. Unsupported.

    pub use crate::mst::bench_seam::{PreparedMstEdges, accept_mst_edges, prepare_mst_edges};
}

#[cfg(test)]
pub(crate) mod test_utils;
