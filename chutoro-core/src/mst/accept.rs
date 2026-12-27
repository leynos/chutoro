//! Sequential acceptance of a prepared edge list into a spanning forest.
//!
//! This is the single-threaded half of Kruskal: the input is already validated,
//! canonical, sorted and deduplicated, and only union-find decisions remain.
//! Keeping it apart from the parallel preparation lets the instruction-count
//! benchmarks measure exactly the production code.

use std::cmp::Ordering;

use super::union_find::ConcurrentUnionFind;
use super::{MinimumSpanningForest, MstEdge, MstError};

/// Accept the minimum-weight non-cycling edges of a sorted, deduplicated list.
pub(super) fn accept_edges(
    node_count: usize,
    edge_list: &[MstEdge],
) -> Result<MinimumSpanningForest, MstError> {
    let union_find = ConcurrentUnionFind::new(node_count);
    let mut forest_edges = Vec::with_capacity(node_count.saturating_sub(1));

    for group in edge_list.chunk_by(|left, right| {
        matches!(
            left.weight.partial_cmp(&right.weight),
            Some(Ordering::Equal)
        )
    }) {
        extend_with_accepted_edges(group, &union_find, &mut forest_edges)?;

        if is_mst_complete(node_count, &union_find, &forest_edges) {
            break;
        }
    }

    forest_edges.sort_unstable();
    Ok(MinimumSpanningForest {
        edges: forest_edges,
        component_count: union_find.components(),
    })
}

/// Append non-cycling edges from one equal-weight group deterministically.
///
/// `group` arrives sorted by `(weight, source, target, sequence)`. Scanning it
/// sequentially and appending accepted edges straight to `forest_edges` keeps
/// that order deterministic and allocates nothing per weight group.
///
/// The forest is reused across groups, so a group's accepted edges are added to
/// whatever earlier groups already contributed. The bound that holds is on the
/// *increase*, not on the resulting total length.
///
/// # Examples
///
/// ```ignore
/// // An earlier equal-weight group already accepted the `(0, 1)` edge, so the
/// // forest is not empty when this group is processed.
/// let union_find = ConcurrentUnionFind::new(3);
/// union_find.try_union(first_edge.source(), first_edge.target())?;
/// let mut forest_edges = vec![first_edge];
///
/// // `(0, 2)` joins the last node; `(1, 2)` would close a cycle.
/// let joins_last_node = edge_between(0, 2);
/// let closes_cycle = edge_between(1, 2);
/// let group = [joins_last_node, closes_cycle];
/// let before = forest_edges.len();
///
/// extend_with_accepted_edges(&group, &union_find, &mut forest_edges)?;
///
/// // Only the first edge was appended, and the bound is on the increase
/// // rather than on the resulting total length.
/// assert_eq!(forest_edges.len(), before + 1);
/// assert_eq!(forest_edges.last(), Some(&joins_last_node));
/// assert!(forest_edges.len() - before <= group.len());
/// ```
fn extend_with_accepted_edges(
    group: &[MstEdge],
    union_find: &ConcurrentUnionFind,
    forest_edges: &mut Vec<MstEdge>,
) -> Result<(), MstError> {
    for edge in group {
        if union_find.try_union(edge.source, edge.target)? {
            forest_edges.push(*edge);
        }
    }
    Ok(())
}

/// Report whether a forest contains the edge count of a spanning tree.
fn is_mst_complete(
    node_count: usize,
    union_find: &ConcurrentUnionFind,
    forest_edges: &[MstEdge],
) -> bool {
    union_find.components() == 1 && forest_edges.len() == node_count.saturating_sub(1)
}
