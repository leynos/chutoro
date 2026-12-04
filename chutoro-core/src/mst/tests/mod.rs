//! Unit tests for the parallel Kruskal MST implementation.
//!
//! Exercises [`parallel_kruskal`] and its `prepare_edge_list` front end
//! directly: per-edge validation precedence and original orientation,
//! `EmptyGraph` precedence, and the forest invariants compared against the
//! sequential reference. Child modules hold the deterministic error-selection
//! regressions and the exhaustive equivalence tests for the sequential Kani
//! model.

use rstest::rstest;

use crate::{CandidateEdge, EdgeHarvest};

use super::{MstEdge, MstError, parallel_kruskal};

fn harvest(edges: &[(usize, usize, f32, u64)]) -> EdgeHarvest {
    EdgeHarvest::new(
        edges
            .iter()
            .map(|(source, target, weight, sequence)| {
                CandidateEdge::new(*source, *target, *weight, *sequence)
            })
            .collect(),
    )
}

/// Finds a union-find root while compressing parent links.
///
/// For example, node `2` in `[0, 0, 1]` resolves to root `0`.
fn union_find_root(parent: &mut [usize], node: usize) -> usize {
    let mut current = node;
    while let Some(&current_parent) = parent.get(current) {
        if current_parent == current {
            break;
        }
        let Some(&grandparent) = parent.get(current_parent) else {
            break;
        };
        let Some(current_slot) = parent.get_mut(current) else {
            break;
        };
        *current_slot = grandparent;
        current = grandparent;
    }
    current
}

fn union_find_merge(parent: &mut [usize], left: usize, right: usize) -> bool {
    let left_root = union_find_root(parent, left);
    let right_root = union_find_root(parent, right);
    if left_root == right_root {
        return false;
    }
    let Some(root) = parent.get_mut(right_root) else {
        return false;
    };
    *root = left_root;
    true
}

fn check_forest_invariants(node_count: usize, edges: &[MstEdge]) -> usize {
    let mut parent: Vec<usize> = (0..node_count).collect();

    for edge in edges {
        assert!(edge.source() < node_count);
        assert!(edge.target() < node_count);
        assert!(edge.source() < edge.target());
        assert!(edge.weight().is_finite());
        assert!(union_find_merge(&mut parent, edge.source(), edge.target()));
    }

    let mut roots = (0..node_count)
        .map(|node| union_find_root(&mut parent, node))
        .collect::<Vec<_>>();
    roots.sort_unstable();
    roots.dedup();
    roots.len()
}

#[rstest]
#[case::empty_graph(0, &[], MstError::EmptyGraph)]
#[case::invalid_node_id(
    3,
    &[(0, 3, 1.0, 0)],
    MstError::InvalidNodeId {
        node: 3,
        node_count: 3,
    }
)]
#[case::nan_weight(
    2,
    &[(0, 1, f32::NAN, 0)],
    MstError::NonFiniteWeight { left: 0, right: 1 }
)]
#[case::pos_infinite_weight(
    2,
    &[(0, 1, f32::INFINITY, 0)],
    MstError::NonFiniteWeight { left: 0, right: 1 }
)]
#[case::neg_infinite_weight(
    2,
    &[(0, 1, f32::NEG_INFINITY, 0)],
    MstError::NonFiniteWeight { left: 0, right: 1 }
)]
#[case::source_bound_precedes_target_and_finiteness(
    2,
    &[(5, 7, f32::NAN, 0)],
    MstError::InvalidNodeId {
        node: 5,
        node_count: 2,
    }
)]
#[case::target_bound_precedes_finiteness(
    2,
    &[(1, 7, f32::NAN, 0)],
    MstError::InvalidNodeId {
        node: 7,
        node_count: 2,
    }
)]
#[case::finiteness_precedes_self_loop(
    2,
    &[(1, 1, f32::NAN, 0)],
    MstError::NonFiniteWeight { left: 1, right: 1 }
)]
#[case::non_finite_reports_original_orientation(
    2,
    &[(1, 0, f32::INFINITY, 0)],
    MstError::NonFiniteWeight { left: 1, right: 0 }
)]
#[case::empty_graph_precedes_invalid_edges(
    0,
    &[(0, 1, 1.0, 0), (9, 9, f32::NAN, 1)],
    MstError::EmptyGraph
)]
fn rejects_invalid_inputs(
    #[case] node_count: usize,
    #[case] edges: &[(usize, usize, f32, u64)],
    #[case] expected_error: MstError,
) {
    let edge_harvest = harvest(edges);
    let result = parallel_kruskal(node_count, &edge_harvest);
    assert_eq!(
        result.expect_err("input should be rejected"),
        expected_error
    );
}

#[test]
fn ignores_self_edges() {
    let node_count = 2;
    let edges = harvest(&[(0, 0, 1.0, 0), (0, 1, 2.0, 1)]);
    let result = parallel_kruskal(node_count, &edges).expect("valid graph must succeed");
    assert_eq!(result.component_count(), 1);
    assert!(
        result.is_tree(),
        "MST of a connected graph should be a tree"
    );
    assert_eq!(
        result.edges().len(),
        node_count - 1,
        "MST of a connected graph should have N-1 edges"
    );
    assert_eq!(result.edges().len(), 1);
    let edge = result
        .edges()
        .first()
        .expect("a connected two-node MST has one edge");
    assert_eq!(edge.source(), 0);
    assert_eq!(edge.target(), 1);
}

#[test]
fn returns_empty_forest_when_no_edges_are_usable() {
    let node_count = 2;
    let edges = harvest(&[(0, 0, 1.0, 0), (1, 1, 2.0, 1)]);
    let result = parallel_kruskal(node_count, &edges).expect("graph must be accepted");
    assert_eq!(result.component_count(), node_count);
    assert!(!result.is_tree());
    assert_eq!(result.edges(), []);
}

#[test]
fn empty_edges_with_populated_graph_yield_a_singleton_forest() {
    let node_count = 3;
    let edges = harvest(&[]);
    let result = parallel_kruskal(node_count, &edges).expect("graph must be accepted");

    assert_eq!(
        result.component_count(),
        node_count,
        "every node is its own component when no edges are supplied"
    );
    assert!(
        !result.is_tree(),
        "a forest of isolated nodes is not a spanning tree"
    );
    assert_eq!(result.edges(), []);
}

#[test]
fn undirected_edges_are_canonicalized_and_deduplicated() {
    // Two nodes (0 and 1) with two parallel undirected edges between them:
    // (0, 1, w, s1) and (1, 0, w, s2). These should canonicalize to the same
    // undirected edge and be deduplicated down to a single MST edge.
    let node_count = 2;
    let edges = harvest(&[(0, 1, 1.0, 10), (1, 0, 1.0, 20)]);
    let result = parallel_kruskal(node_count, &edges).expect("graph must be accepted");

    assert_eq!(result.component_count(), 1);
    assert!(
        result.is_tree(),
        "MST of a connected graph should be a tree"
    );
    assert_eq!(
        result.edges().len(),
        node_count - 1,
        "MST of a connected graph should have N-1 edges"
    );

    let edge = result
        .edges()
        .first()
        .expect("a connected two-node MST has one edge");
    assert_eq!(edge.source(), 0);
    assert_eq!(edge.target(), 1);
    assert_eq!(edge.sequence(), 10);
}

mod dedup;
mod error_selection;
mod forests;

mod kani_model_equivalence;
mod kani_model_equivalence_classes;
