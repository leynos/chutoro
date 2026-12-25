//! Whether a component root is selected, as distinct from its labels.
//!
//! Label zero describes both one cluster covering every point and a dataset
//! with no eligible cluster, so these tests inspect the selection as well as
//! the labels. The public results for the same words are pinned in
//! `tests/stability_ties.rs`.

use super::{CondensedForest, extract_flat_labels, select_stable_clusters};
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};
use rstest::rstest;
use std::num::NonZeroUsize;

/// Undirected weighted edges of one spanning forest.
type Tree = &'static [(usize, usize, f32)];

/// Mutual-reachability tree for two four-word families and `zebra`.
const WORD_TREE: Tree = &[
    (0, 1, 2.0),
    (0, 2, 2.0),
    (0, 3, 2.0),
    (4, 5, 2.0),
    (4, 6, 2.0),
    (4, 7, 2.0),
    (0, 7, 4.0),
    (0, 8, 5.0),
];

/// One group of three with a distant fourth point, and no split.
const ONE_GROUP: Tree = &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 8.0)];

/// `ONE_GROUP` beside an unconnected pair, so neither root covers the dataset.
const TWO_COMPONENTS: Tree = &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 8.0), (4, 5, 1.0)];

/// Selected clusters and flat labels for one tree at a minimum size of two.
fn select_and_label(
    node_count: usize,
    tree: Tree,
    allow_single_cluster: bool,
) -> (Vec<usize>, Vec<usize>) {
    let edges = tree
        .iter()
        .zip(0..)
        .map(|(&(left, right, weight), order)| CandidateEdge::new(left, right, weight, order))
        .collect();
    let spanning =
        parallel_kruskal(node_count, &EdgeHarvest::from_unsorted(edges)).expect("forest");
    let minimum = NonZeroUsize::new(2).expect("positive");
    let forest =
        CondensedForest::from_mst(node_count, spanning.edges(), minimum).expect("condensed");
    (
        select_stable_clusters(&forest, allow_single_cluster).expect("selection"),
        extract_flat_labels(node_count, &forest, allow_single_cluster).expect("labels"),
    )
}

/// `hdbscan` 0.8 and scikit-learn 1.10 give the default word labels too.
///
/// Separate components are numbered in the order that condensation visits them,
/// so the pair comes before the group of four.
///
/// The `small_component` cases leave point 4 unconnected. scikit-learn gives the
/// same labels when that point is merely remote, at any distance from 100 to 1e12,
/// so an outlier must not change the result by becoming unreachable.
#[rstest]
#[case::families_by_default(WORD_TREE, false, &[1, 2], &[0, 0, 0, 0, 1, 1, 1, 1, 2])]
#[case::root_on_request(WORD_TREE, true, &[0], &[0, 0, 0, 0, 0, 0, 0, 0, 1])]
#[case::one_group_is_noise_by_default(ONE_GROUP, false, &[], &[0, 0, 0, 0])]
#[case::one_group_on_request(ONE_GROUP, true, &[0], &[0, 0, 0, 1])]
#[case::components_by_default(TWO_COMPONENTS, false, &[0, 1], &[1, 1, 1, 1, 0, 0])]
#[case::components_on_request(TWO_COMPONENTS, true, &[0, 1], &[1, 1, 1, 1, 0, 0])]
#[case::small_component_is_no_rival(ONE_GROUP, false, &[], &[0, 0, 0, 0, 0])]
#[case::small_component_is_noise_on_request(ONE_GROUP, true, &[0], &[0, 0, 0, 1, 1])]
#[case::no_eligible_component(&[], true, &[], &[0, 0, 0])]
fn root_competes_only_when_allowed_or_partial(
    #[case] tree: Tree,
    #[case] allow_single_cluster: bool,
    #[case] selected: &[usize],
    #[case] labels: &[usize],
) {
    let actual = select_and_label(labels.len(), tree, allow_single_cluster);

    assert_eq!(actual, (selected.to_vec(), labels.to_vec()));
}
