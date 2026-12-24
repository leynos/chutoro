//! Independent checks of stability arithmetic and stable-cluster selection.
//!
//! The condensation stage in the sibling `condense` module accumulates each
//! cluster's stability, and `select_stable_clusters` then picks the clusters
//! whose combined stability is greatest. Both stages must agree on zero and
//! subnormal edge weights, whose reciprocals are infinite.
//!
//! Two kinds of check cover that boundary:
//!
//! - `stability_matches_lifetimes` states the expected score of the root and
//!   its children for finite, equal and infinite split levels.
//! - `four_node_forest` enumerates every covering antichain of a tiny forest
//!   and compares the best score, the partition and the labels with the
//!   production result. The enumeration never calls the production recurrence.
//!
//! The sibling `property` module generates larger exact ties. This module
//! trades size for an exhaustive oracle.

use super::{CondensedEvent, CondensedForest, extract_flat_labels, select_stable_clusters};
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};
use rstest::rstest;
use std::{collections::BTreeSet, num::NonZeroUsize};

/// Follow ancestors independently of the production labelling traversal.
fn selected_ancestors(
    forest: &CondensedForest,
    selected: &BTreeSet<usize>,
    start: usize,
) -> Vec<usize> {
    std::iter::successors(Some(start), |&id| forest.clusters.get(id)?.parent)
        .filter(|id| selected.contains(id))
        .collect()
}

/// Sum the independent contributions of one proposed selection.
fn selection_score(forest: &CondensedForest, selected: &BTreeSet<usize>) -> f32 {
    forest
        .clusters
        .iter()
        .enumerate()
        .filter(|(id, _)| selected.contains(id))
        .map(|(_, cluster)| cluster.stability)
        .sum()
}

/// Enumerate covering antichains instead of using the production recurrence.
fn optimal_score(forest: &CondensedForest) -> f32 {
    let count = forest.clusters.len();
    let mut best = 0.0_f32;
    for mask in 0..(1_usize << count) {
        let subset: BTreeSet<_> = (0..count).filter(|i| mask & (1 << i) != 0).collect();
        let covers = forest
            .clusters
            .iter()
            .enumerate()
            .filter(|(_, cluster)| cluster.children.is_empty())
            .all(|(id, _)| selected_ancestors(forest, &subset, id).len() == 1);
        if covers {
            best = best.max(selection_score(forest, &subset));
        }
    }
    best
}

/// Reconstruct membership from point exits and compare partitions without
/// depending on numeric label allocation.
fn check_partition(forest: &CondensedForest, minimum: usize) {
    let chosen: BTreeSet<_> = select_stable_clusters(forest)
        .expect("selection")
        .into_iter()
        .collect();
    let mut membership = std::collections::BTreeMap::new();
    let score = selection_score(forest, &chosen);
    for (id, cluster) in forest.clusters.iter().enumerate() {
        assert!(cluster.stability >= 0.0);
        let path = selected_ancestors(forest, &chosen, id);
        assert!(path.len() <= 1);
        let exits = cluster.events.iter().filter_map(|event| match event {
            CondensedEvent::Point { index, .. } => Some(*index),
            CondensedEvent::ChildCluster { .. } => None,
        });
        for index in exits {
            assert!(membership.insert(index, path.first().copied()).is_none());
        }
    }
    assert_eq!(score.abs().to_bits(), optimal_score(forest).abs().to_bits());
    for id in chosen {
        assert!(
            membership
                .values()
                .filter(|value| **value == Some(id))
                .count()
                >= minimum
        );
    }
    let labels = extract_flat_labels(4, forest).expect("labels");
    assert_eq!(labels.len(), 4);
    let assignment = |id| membership.get(&id).copied().flatten();
    for (i, left) in labels.iter().enumerate() {
        assert!(
            labels
                .iter()
                .enumerate()
                .all(|(j, right)| { (left == right) == (assignment(i) == assignment(j)) }),
            "partition mismatch at point {i}"
        );
    }
}

#[rstest]
#[case::zero(0.0)]
#[case::subnormal(f32::from_bits(1))]
#[case::repeated(1.0)]
fn four_node_forest(#[case] weight: f32) {
    for mask in 0..8_u8 {
        let edges = [(0, 3, 1_u8), (1, 2, 2), (2, 3, 4)]
            .into_iter()
            .filter(|(_, _, bit)| mask & bit != 0)
            .map(|(a, b, bit)| CandidateEdge::new(a, b, weight, u64::from(bit)))
            .collect();
        let tree = parallel_kruskal(4, &EdgeHarvest::from_unsorted(edges)).expect("valid forest");
        for minimum in [1, 2] {
            let forest = CondensedForest::from_mst(
                4,
                tree.edges(),
                NonZeroUsize::new(minimum).expect("positive"),
            )
            .expect("condensation");
            check_partition(&forest, minimum);
        }
    }
}

/// Two pairs joined by one bridge give a root with two leaf clusters, so each
/// score follows by hand from the reciprocal weights.
#[rstest]
#[case::finite_levels([1.0, 1.0, 2.0], 2.0, 1.0)]
#[case::equal_finite_levels([1.0; 3], 4.0, 0.0)]
#[case::finite_birth_infinite_exit([0.0, 0.0, 1.0], 4.0, f32::INFINITY)]
#[case::overflowing_reciprocal([f32::from_bits(1), f32::from_bits(1), 1.0], 4.0, f32::INFINITY)]
#[case::equal_infinite_levels([0.0; 3], f32::INFINITY, 0.0)]
fn stability_matches_lifetimes(#[case] weights: [f32; 3], #[case] root: f32, #[case] child: f32) {
    let edges = [(0, 3, 0), (1, 2, 1), (2, 3, 2)]
        .into_iter()
        .zip(weights)
        .map(|((a, b, sequence), weight)| CandidateEdge::new(a, b, weight, sequence))
        .collect();
    let tree = parallel_kruskal(4, &EdgeHarvest::from_unsorted(edges)).expect("valid forest");
    let minimum = NonZeroUsize::new(2).expect("positive");
    let forest = CondensedForest::from_mst(4, tree.edges(), minimum).expect("condensation");

    let (roots, children): (Vec<_>, Vec<_>) = forest
        .clusters
        .iter()
        .partition(|cluster| cluster.parent.is_none());
    let bits = |clusters: Vec<&super::CondensedCluster>| {
        clusters
            .into_iter()
            .map(|cluster| cluster.stability.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(roots), [root.to_bits()]);
    assert_eq!(bits(children), [child.to_bits(); 2]);
}
