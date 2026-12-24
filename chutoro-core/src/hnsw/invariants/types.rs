//! Public invariant and violation types for the CPU HNSW checker.

use std::fmt;

use thiserror::Error;

/// Enumerates the structural invariants enforced by the CPU HNSW graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum HnswInvariant {
    /// Ensures nodes referenced at a layer are initialized for that layer and
    /// all lower layers.
    LayerConsistency,
    /// Enforces the per-layer degree bounds described in the design docs.
    DegreeBounds,
    /// Guarantees every inserted node is reachable from the entry point
    /// through edges at any layer.
    ///
    /// This is weaker than the normative base-layer requirement: a level-0
    /// split bridged by an upper-layer edge passes, and is rejected only by
    /// `BaseReachability`. See `docs/chutoro-design.md` §6.5.1.
    Reachability,
    /// Ensures edges are bidirectional at every layer.
    BidirectionalLinks,
    /// Reject self-loops and repeated targets within a layer.
    NeighbourIntegrity,
    /// Require the entry to occupy the highest populated level.
    MaximalEntry,
    /// Require traversal from the entry using only level-zero links.
    BaseReachability,
}

impl HnswInvariant {
    /// Returns all invariants in the order they should be evaluated.
    ///
    /// # Examples
    /// ```
    /// use chutoro_core::HnswInvariant;
    /// let invariants = HnswInvariant::all();
    /// assert_eq!(invariants.len(), 7);
    /// assert!(matches!(invariants[0], HnswInvariant::LayerConsistency));
    /// assert!(matches!(
    ///     invariants[3],
    ///     HnswInvariant::BidirectionalLinks
    /// ));
    /// ```
    #[must_use]
    pub const fn all() -> [Self; 7] {
        [
            Self::LayerConsistency,
            Self::DegreeBounds,
            Self::Reachability,
            Self::BidirectionalLinks,
            Self::NeighbourIntegrity,
            Self::MaximalEntry,
            Self::BaseReachability,
        ]
    }
}

/// Reason describing why a layer-consistency check failed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerConsistencyDetail {
    /// The referenced node slot was never initialized.
    MissingNode,
    /// The referenced node exists but exposes fewer layers than required.
    MissingLayer {
        /// Number of layers exposed by the referenced node.
        available: usize,
    },
}

impl fmt::Display for LayerConsistencyDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingNode => f.write_str("target node is missing"),
            Self::MissingLayer { available } => {
                write!(f, "target node exposes only {available} level(s)")
            }
        }
    }
}

/// Reports an invariant violation surfaced by [`super::HnswInvariantChecker`].
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum HnswInvariantViolation {
    /// A node references a neighbour at a level the neighbour does not expose.
    #[error("node {origin} references {target} at layer {layer}, but {detail}")]
    LayerConsistency {
        /// Node that emitted the invalid reference.
        origin: usize,
        /// Referenced neighbour identifier.
        target: usize,
        /// Layer index of the reference.
        layer: usize,
        /// Detailed failure reason.
        detail: LayerConsistencyDetail,
    },
    /// A node exceeded the configured degree bound for a specific layer.
    #[error("node {node} has {degree} connection(s) on layer {layer}, exceeding limit {limit}")]
    DegreeBounds {
        /// Node whose adjacency exceeded the allowed bound.
        node: usize,
        /// Layer containing the overflow.
        layer: usize,
        /// Actual neighbouring nodes counted.
        degree: usize,
        /// Maximum permitted neighbours for the layer.
        limit: usize,
    },
    /// Configuration was invalid and prevented the invariant from running.
    #[error("invalid HNSW configuration: {message}")]
    ConfigError {
        /// Human-friendly explanation of the configuration issue.
        message: String,
    },
    /// Reported when a populated graph lacks an entry point.
    #[error("graph entry point missing despite populated nodes")]
    MissingEntryPoint,
    /// A node cannot be reached from the entry point using any layer.
    #[error("node {node} is unreachable from the entry point")]
    UnreachableNode {
        /// Identifier of the unreachable node.
        node: usize,
    },
    /// A node links to itself.
    #[error("node {node} links to itself at layer {layer}")]
    SelfLoop {
        /// Origin of the loop.
        node: usize,
        /// Affected layer.
        layer: usize,
    },
    /// A target occurs more than once in an adjacency list.
    #[error("node {node} repeats neighbour {target} at layer {layer}")]
    DuplicateNeighbour {
        /// List owner.
        node: usize,
        /// Repeated target.
        target: usize,
        /// Affected layer.
        layer: usize,
    },
    /// The entry does not occupy the graph's highest layer.
    #[error("entry level {level} is below the maximum {maximum}")]
    NonMaximalEntry {
        /// Recorded entry level.
        level: usize,
        /// Highest populated level.
        maximum: usize,
    },
    /// No level-zero path exists from the entry.
    #[error("node {node} is unreachable at level zero")]
    BaseUnreachable {
        /// Unreachable node.
        node: usize,
    },
    /// A directed edge is missing its counterpart at the same layer.
    #[error("edge {origin}->{target} at layer {layer} is missing the reverse link")]
    MissingBacklink {
        /// Source node that exposes the one-way edge.
        origin: usize,
        /// Target node lacking the reverse edge.
        target: usize,
        /// Layer index containing the asymmetric edge.
        layer: usize,
    },
}
