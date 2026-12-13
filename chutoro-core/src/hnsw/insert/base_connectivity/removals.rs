//! Level-0 edges removed while one insertion was committed.
//!
//! Pairs are undirected and canonicalised, so the two reconciliation paths
//! that remove an edge (forward edge and reverse edge) do not record it twice.
//! The commit hands the set to the cut check once all updates are written.

use std::collections::BTreeSet;

/// Level-0 edges removed while one insertion was committed.
#[derive(Debug, Default)]
pub(crate) struct BaseLayerRemovals {
    /// Canonical `(smaller, larger)` endpoint pairs.
    edges: BTreeSet<(usize, usize)>,
}

impl BaseLayerRemovals {
    /// Creates an empty removal record.
    pub(crate) const fn new() -> Self {
        Self {
            edges: BTreeSet::new(),
        }
    }

    /// Records that an undirected level-0 edge was removed.
    pub(crate) fn record(&mut self, left: usize, right: usize) {
        if left != right {
            self.edges.insert(canonical_edge(left, right));
        }
    }

    /// Merges removals recorded by another reconciler stage.
    pub(crate) fn merge(&mut self, other: Self) {
        for (left, right) in other.edges {
            self.record(left, right);
        }
    }

    /// Reports whether any level-0 edge was removed.
    pub(crate) fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Returns the number of distinct removed edges.
    pub(crate) fn len(&self) -> usize {
        self.edges.len()
    }

    /// Iterates over the recorded canonical endpoint pairs.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.edges.iter().copied()
    }
}

/// Orders an undirected edge pair for identity comparisons.
pub(super) const fn canonical_edge(left: usize, right: usize) -> (usize, usize) {
    if left < right {
        (left, right)
    } else {
        (right, left)
    }
}
