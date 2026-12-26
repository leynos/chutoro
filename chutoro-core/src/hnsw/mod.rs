//! CPU implementation of the Hierarchical Navigable Small World (HNSW) graph.
//!
//! The implementation mirrors the concurrency model described in the design
//! documents: the build seed (node 0) is written before any worker is
//! dispatched and without the insert mutex, then Rayon dispatches the
//! remaining insertions across workers. Every dispatched insertion is
//! serialized by the index's insert mutex, so only one worker mutates the
//! graph at a time. Every search acquires a shared lock on the graph, and
//! write access is limited to the mutation window when inserting a node.

mod cpu;
mod distance_cache;
mod edge_harvest;
mod error;
mod graph;
mod helpers;
mod insert;
mod invariants;
mod node;
mod params;
mod search;
mod types;
mod validate;

pub use self::{
    cpu::CpuHnsw,
    distance_cache::DistanceCacheConfig,
    edge_harvest::EdgeHarvest,
    error::{HnswError, HnswErrorCode},
    invariants::{HnswInvariant, HnswInvariantChecker, HnswInvariantViolation},
    params::HnswParams,
    types::{CandidateEdge, Neighbour},
};

#[cfg(test)]
pub(crate) use self::cpu::trim_probe::{DroppedLink, capture_dropped_links};

#[cfg(test)]
mod tests;

#[cfg(kani)]
mod kani_proofs;
