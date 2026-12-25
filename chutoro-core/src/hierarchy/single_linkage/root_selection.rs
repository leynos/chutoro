//! Whether a component root is selected, as distinct from its labels.
//!
//! Label zero describes both one cluster covering every point and a dataset
//! with no eligible cluster. The public labels therefore cannot show which
//! outcome occurred, so these tests inspect the selection itself. The public
//! results for the same words are pinned in `tests/stability_ties.rs`.

use super::{CondensedForest, extract_flat_labels, select_stable_clusters};
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};
use rstest::rstest;
use std::num::NonZeroUsize;

const WORDS: usize = 9;

/// Mutual-reachability tree for two four-word families and `zebra`.
const WORD_TREE: &[(usize, usize, f32)] = &[
    (0, 1, 2.0),
    (0, 2, 2.0),
    (0, 3, 2.0),
    (4, 5, 2.0),
    (4, 6, 2.0),
    (4, 7, 2.0),
    (0, 7, 4.0),
    (0, 8, 5.0),
];

/// The families are the root's two children, so choosing the root is a win on
/// stability and not the only available outcome.
#[rstest]
#[case::root_beats_families(WORD_TREE, &[None, Some(0), Some(0)], &[0])]
#[case::no_eligible_component(&[], &[], &[])]
fn identical_labels_hide_different_selections(
    #[case] tree: &[(usize, usize, f32)],
    #[case] parents: &[Option<usize>],
    #[case] expected: &[usize],
) {
    let edges = tree
        .iter()
        .zip(0..)
        .map(|(&(left, right, weight), order)| CandidateEdge::new(left, right, weight, order))
        .collect();
    let spanning = parallel_kruskal(WORDS, &EdgeHarvest::from_unsorted(edges)).expect("forest");
    let minimum = NonZeroUsize::new(2).expect("positive");
    let forest = CondensedForest::from_mst(WORDS, spanning.edges(), minimum).expect("condensed");

    let actual_parents: Vec<_> = forest.clusters.iter().map(|c| c.parent).collect();
    assert_eq!(actual_parents, parents);
    assert_eq!(
        select_stable_clusters(&forest).expect("selection"),
        expected
    );
    assert_eq!(
        extract_flat_labels(WORDS, &forest).expect("labels"),
        [0; WORDS]
    );
}
