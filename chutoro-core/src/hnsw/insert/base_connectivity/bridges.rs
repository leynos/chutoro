//! Bridge classification for level-0 connectivity repair.
//!
//! Repair must remove an edge without splitting the component it is about to
//! reconnect. Callers first look for a node below the degree bound; when every
//! node is full, the component contains a cycle and therefore at least one
//! non-bridge edge. This module finds that edge with an iterative Tarjan walk,
//! avoiding recursion depth proportional to the graph size.

use std::collections::BTreeSet;

use crate::hnsw::{error::HnswError, graph::Graph};

use super::{removals::canonical_edge, support::invariant};

/// Returns the first non-bridge level-0 edge in a connected component.
///
/// Nodes are scanned in the order supplied; callers pass component identifiers
/// in ascending order so the chosen edge is deterministic. A self-loop is
/// never returned.
///
/// # Errors
///
/// Returns [`HnswError::GraphInvariantViolation`] when a level-0 edge names an
/// unpopulated slot.
pub(super) fn first_non_bridge_edge(
    graph: &Graph,
    component: &[usize],
) -> Result<Option<(usize, usize)>, HnswError> {
    if component.is_empty() {
        return Ok(None);
    }
    let mut search = BridgeSearch::new(graph);
    search.run(component)?;

    for &node in component {
        for &target in node_or_error(graph, node)?.neighbours(0) {
            if target != node && !search.is_bridge(node, target) {
                return Ok(Some((node, target)));
            }
        }
    }
    Ok(None)
}

/// Iterative depth-first state for one bridge classification pass.
struct BridgeSearch<'graph> {
    /// Graph whose level-0 edges are classified.
    graph: &'graph Graph,
    /// Discovery times; zero means unvisited.
    discovery: Vec<usize>,
    /// Lowest discovery time reachable through a back edge.
    low: Vec<usize>,
    /// Level-0 edges that are bridges.
    bridges: BTreeSet<(usize, usize)>,
    /// Next discovery time to assign.
    time: usize,
}

impl<'graph> BridgeSearch<'graph> {
    /// Allocates traversal state for the graph's node capacity.
    fn new(graph: &'graph Graph) -> Self {
        let capacity = graph.capacity();
        Self {
            graph,
            discovery: vec![0; capacity],
            low: vec![0; capacity],
            bridges: BTreeSet::new(),
            time: 0,
        }
    }

    /// Runs the depth-first walk over every node in `component`.
    fn run(&mut self, component: &[usize]) -> Result<(), HnswError> {
        for &root in component {
            if self.discovery(root)? != 0 {
                continue;
            }
            self.discover(root)?;
            let mut stack = vec![DfsFrame::new(root, None)];
            while !stack.is_empty() {
                self.advance(&mut stack)?;
            }
        }
        Ok(())
    }

    /// Processes one neighbour of the frame at the top of the stack.
    fn advance(&mut self, stack: &mut Vec<DfsFrame>) -> Result<(), HnswError> {
        let Some(frame) = stack.last() else {
            return Ok(());
        };
        let (node, next, parent, skipped_parent) =
            (frame.node, frame.next, frame.parent, frame.skipped_parent);
        let Some(&target) = node_or_error(self.graph, node)?.neighbours(0).get(next) else {
            return self.finish(stack);
        };

        let Some(next_frame) = stack.last_mut() else {
            return Ok(());
        };
        next_frame.next += 1;
        if Some(target) == parent && !skipped_parent {
            next_frame.skipped_parent = true;
            return Ok(());
        }

        self.validate_edge(node, target)?;
        if self.discovery(target)? == 0 {
            self.discover(target)?;
            stack.push(DfsFrame::new(target, Some(node)));
            return Ok(());
        }
        let target_discovery = self.discovery(target)?;
        self.set_low(node, self.low(node)?.min(target_discovery))
    }

    /// Pops a finished frame and classifies its tree edge to the parent.
    fn finish(&mut self, stack: &mut Vec<DfsFrame>) -> Result<(), HnswError> {
        let Some(finished) = stack.pop() else {
            return Ok(());
        };
        let Some(parent) = stack.last().map(|frame| frame.node) else {
            return Ok(());
        };
        let finished_low = self.low(finished.node)?;
        self.set_low(parent, self.low(parent)?.min(finished_low))?;
        if finished_low > self.discovery(parent)? {
            self.bridges.insert(canonical_edge(parent, finished.node));
        }
        Ok(())
    }

    /// Reports whether an undirected edge is a bridge.
    fn is_bridge(&self, left: usize, right: usize) -> bool {
        self.bridges.contains(&canonical_edge(left, right))
    }

    /// Assigns the next discovery time to `node`.
    fn discover(&mut self, node: usize) -> Result<(), HnswError> {
        self.time += 1;
        let time = self.time;
        *self
            .discovery
            .get_mut(node)
            .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))? = time;
        *self
            .low
            .get_mut(node)
            .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))? = time;
        Ok(())
    }

    /// Returns a node's discovery time.
    fn discovery(&self, node: usize) -> Result<usize, HnswError> {
        self.discovery
            .get(node)
            .copied()
            .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))
    }

    /// Returns a node's lowest reachable discovery time.
    fn low(&self, node: usize) -> Result<usize, HnswError> {
        self.low
            .get(node)
            .copied()
            .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))
    }

    /// Updates a node's lowest reachable discovery time.
    fn set_low(&mut self, node: usize, value: usize) -> Result<(), HnswError> {
        *self
            .low
            .get_mut(node)
            .ok_or_else(|| invariant(format!("node {node} is outside graph capacity")))? = value;
        Ok(())
    }

    /// Rejects a level-0 edge that names an unpopulated slot.
    fn validate_edge(&self, origin: usize, target: usize) -> Result<(), HnswError> {
        if target >= self.graph.capacity() || self.graph.node(target).is_none() {
            return Err(invariant(format!(
                "level-0 edge {origin}->{target} names an unpopulated slot"
            )));
        }
        Ok(())
    }
}

/// One frame of the iterative depth-first walk.
struct DfsFrame {
    /// Node being expanded.
    node: usize,
    /// Node that discovered this one, if any.
    parent: Option<usize>,
    /// Next neighbour index to inspect.
    next: usize,
    /// Whether the edge back to the parent was already skipped.
    skipped_parent: bool,
}

impl DfsFrame {
    /// Creates a frame positioned at the start of `node`'s neighbour list.
    const fn new(node: usize, parent: Option<usize>) -> Self {
        Self {
            node,
            parent,
            next: 0,
            skipped_parent: false,
        }
    }
}

/// Returns one populated node or an invariant violation.
fn node_or_error(graph: &Graph, node: usize) -> Result<&crate::hnsw::node::Node, HnswError> {
    graph.node(node).ok_or_else(|| {
        invariant(format!(
            "node {node} is not populated during bridge classification"
        ))
    })
}
