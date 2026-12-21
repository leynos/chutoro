//! Exhaustive selection oracle for tiny condensed forests with repeated weights.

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
