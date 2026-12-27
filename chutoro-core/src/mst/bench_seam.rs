//! Split preparation from acceptance so benchmarks can count each alone.
//!
//! Preparation uses Rayon, which Valgrind serializes, so the instruction-count
//! benchmarks run it as uncounted setup and measure only the sequential
//! acceptance that `parallel_kruskal` also runs.

use crate::EdgeHarvest;

use super::accept::accept_edges;
use super::{MinimumSpanningForest, MstEdge, MstError, prepare_edge_list};

/// A candidate edge list already validated, sorted and deduplicated.
#[derive(Debug)]
pub struct PreparedMstEdges {
    /// Number of nodes the edges join.
    node_count: usize,
    /// Canonical edges in acceptance order.
    edges: Vec<MstEdge>,
}

/// Validate, canonicalize, sort and deduplicate harvested edges.
///
/// # Errors
///
/// Returns the same errors as [`crate::parallel_kruskal`] reports for invalid
/// candidate edges or an empty graph.
pub fn prepare_mst_edges(
    node_count: usize,
    harvest: &EdgeHarvest,
) -> Result<PreparedMstEdges, MstError> {
    if node_count == 0 {
        return Err(MstError::EmptyGraph);
    }
    let edges = prepare_edge_list(harvest.as_slice(), node_count)?;
    Ok(PreparedMstEdges { node_count, edges })
}

/// Run the sequential union-find acceptance over prepared edges.
///
/// # Errors
///
/// Returns an error if the union-find rejects an edge.
pub fn accept_mst_edges(prepared: &PreparedMstEdges) -> Result<MinimumSpanningForest, MstError> {
    accept_edges(prepared.node_count, &prepared.edges)
}
