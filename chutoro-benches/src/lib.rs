//! Benchmark support crate for chutoro.
//!
//! Provides synthetic data sources and parameter types used by Criterion
//! benchmarks for the four CPU pipeline stages: HNSW build, edge harvest,
//! MST computation, and hierarchy extraction.

pub mod clustering_quality;
pub mod criterion_support;
pub mod dense_distance;
pub mod ef_sweep;
pub mod error;
pub mod neighbour_scoring;
pub mod params;
pub mod pipeline_profile;
pub mod profiling;
pub mod recall;
mod report_file;
pub mod source;
