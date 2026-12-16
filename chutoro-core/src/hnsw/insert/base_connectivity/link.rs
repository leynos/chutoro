//! Level-0 link mutation used by connectivity repair.
//!
//! Repair adds one reciprocal edge between the reachable part and an
//! unreachable component. When either endpoint's list is full, a non-bridge
//! edge is removed first. Both directions are removed and both directions of
//! the repair edge are added, so the level-0 reciprocity invariant holds.

use crate::hnsw::{error::HnswError, graph::Graph};

use super::support::invariant;

/// One endpoint selected to receive a repair edge.
#[derive(Clone, Copy, Debug)]
pub(super) struct RepairEndpoint {
    /// Node whose level-0 list gains the repair edge.
    pub(super) node: usize,
    /// Existing neighbour removed to make room, when the list was full.
    pub(super) evicted: Option<usize>,
}

/// Two endpoints and the degree bound for one repair edge.
#[derive(Clone, Copy, Debug)]
pub(super) struct RepairConnection {
    /// Endpoint in the unreachable component.
    pub(super) endpoint: RepairEndpoint,
    /// Endpoint in the reachable component, usually the entry point.
    pub(super) target: RepairEndpoint,
    /// Level-0 degree bound applied to both lists.
    pub(super) limit: usize,
}

/// Links the two endpoints, evicting the selected non-bridge edges.
pub(super) fn connect(
    graph: &mut Graph,
    connection: RepairConnection,
    changed: &mut Vec<usize>,
) -> Result<(), HnswError> {
    let RepairConnection {
        endpoint,
        target,
        limit,
    } = connection;
    if endpoint.node == target.node {
        return Err(invariant(
            "repair endpoints must belong to different components",
        ));
    }
    if let Some(evicted) = endpoint.evicted {
        remove_reciprocal_edge(graph, endpoint.node, evicted);
        changed.extend([endpoint.node, evicted]);
    }
    if let Some(evicted) = target.evicted {
        remove_reciprocal_edge(graph, target.node, evicted);
        changed.extend([target.node, evicted]);
    }
    if degree(graph, endpoint.node)? >= limit || degree(graph, target.node)? >= limit {
        return Err(invariant(
            "base-layer repair could not make room for the repair edge",
        ));
    }
    push_unique(graph, endpoint.node, target.node)?;
    push_unique(graph, target.node, endpoint.node)?;
    changed.extend([endpoint.node, target.node]);
    Ok(())
}

/// Returns the level-0 degree of one populated node.
pub(super) fn degree(graph: &Graph, node: usize) -> Result<usize, HnswError> {
    Ok(require_node(graph, node)?.neighbours(0).len())
}

/// Removes both directions of a level-0 edge when present.
fn remove_reciprocal_edge(graph: &mut Graph, left: usize, right: usize) {
    if let Some(neighbours) = graph.node_mut(left).and_then(|node| node.neighbours_mut(0)) {
        neighbours.retain(|candidate| *candidate != right);
    }
    if let Some(neighbours) = graph
        .node_mut(right)
        .and_then(|node| node.neighbours_mut(0))
    {
        neighbours.retain(|candidate| *candidate != left);
    }
}

/// Appends `target` to `origin`'s level-0 list when absent.
fn push_unique(graph: &mut Graph, origin: usize, target: usize) -> Result<(), HnswError> {
    let neighbours = graph
        .node_mut(origin)
        .and_then(|node| node.neighbours_mut(0))
        .ok_or_else(|| invariant(format!("node {origin} lacks a level-0 list")))?;
    if !neighbours.contains(&target) {
        neighbours.push(target);
    }
    Ok(())
}

/// Returns one populated node or an invariant violation.
fn require_node(graph: &Graph, node: usize) -> Result<&crate::hnsw::node::Node, HnswError> {
    graph.node(node).ok_or_else(|| {
        invariant(format!(
            "node {node} is not populated during connectivity repair"
        ))
    })
}
