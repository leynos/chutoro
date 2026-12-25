//! Property coverage for the excess-of-mass cluster-selection rule.
//!
//! Integer-valued weights make an exact stability tie between a parent cluster
//! and the summed stability of its children routine. The design's
//! excess-of-mass rule selects the parent only when its stability strictly
//! exceeds that total, so a tie must keep the child clusters.
//!
//! The property restates the rule as a recurrence over the condensed forest and
//! compares the extractor's surviving selection set against it. That is the
//! only way to catch a tie resolved towards the parent for inputs no fixed
//! example covers: a tie selects the parent instead of the children, so the
//! two sets differ exactly when the comparison is not strict.
//!
//! A second property checks which points a selected whole-dataset root keeps.
//!
//! A third property draws weights from every valid `f32`, including both zeros
//! and subnormals whose reciprocals overflow. It checks the claim in the design's
//! selection proof: stabilities are never NaN or negative, and the selection
//! attains the greatest score of any eligible set of non-nested clusters.

use core::num::NonZeroUsize;
use std::collections::HashSet;

use proptest::prelude::*;

use crate::test_utils::suite_proptest_config;
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};

use super::{
    CondensedCluster, CondensedEvent, CondensedForest, extract_flat_labels, select_stable_clusters,
};

/// Number of generated graphs.
///
/// A narrow integer weight range repeats split lambdas often, which is what
/// makes exact ties reachable from randomly generated input.
const CASES: u32 = 256;

/// Smallest dataset that can split into two child clusters at `min = 2`.
const MIN_NODES: usize = 4;

/// Largest dataset kept small enough for a per-case forest walk.
const MAX_NODES: usize = 10;

/// Lowest generated edge weight.
const MIN_WEIGHT: u8 = 1;

/// Highest generated edge weight.
const MAX_WEIGHT: u8 = 3;

/// Smallest population condensation retains as a cluster.
const MIN_CLUSTER_SIZE: usize = 2;

/// A complete graph over `MIN_NODES..=MAX_NODES` points with integer weights.
///
/// A complete graph is always connected, so Kruskal always returns a spanning
/// tree and the condensed forest has exactly one hierarchy to inspect.
fn complete_graph_strategy() -> impl Strategy<Value = (usize, Vec<u8>)> {
    (MIN_NODES..=MAX_NODES).prop_flat_map(|node_count| {
        let pair_count = node_count
            .saturating_mul(node_count.saturating_sub(1))
            .checked_div(2)
            .unwrap_or_default();
        (
            Just(node_count),
            prop::collection::vec(MIN_WEIGHT..=MAX_WEIGHT, pair_count),
        )
    })
}

/// Pair every unordered point pair with one generated weight.
fn harvest_for(node_count: usize, weights: &[u8]) -> EdgeHarvest {
    let pairs =
        (0..node_count).flat_map(|left| ((left + 1)..node_count).map(move |right| (left, right)));
    let mut edges = Vec::new();
    let mut sequence = 0_u64;
    for ((left, right), weight) in pairs.zip(weights.iter().copied()) {
        edges.push(CandidateEdge::new(left, right, f32::from(weight), sequence));
        sequence = sequence.saturating_add(1);
    }
    EdgeHarvest::new(edges)
}

/// Look up a cluster the condensed forest must contain.
fn cluster_at(condensed: &CondensedForest, cluster_id: usize) -> &CondensedCluster {
    condensed
        .clusters
        .get(cluster_id)
        .expect("child identifiers are cluster indices")
}

/// Sum, in child order, of the scores each direct child returns upward.
///
/// The total reproduces the extractor's own `f32` accumulator, so an exact tie
/// compares bit-for-bit rather than within a tolerance.
#[expect(
    clippy::float_arithmetic,
    reason = "the total must mirror the extractor's f32 child accumulator"
)]
fn children_total(condensed: &CondensedForest, cluster_id: usize) -> f32 {
    cluster_at(condensed, cluster_id)
        .children
        .iter()
        .copied()
        .fold(0.0_f32, |total, child| {
            total + returned_score(condensed, child)
        })
}

/// Score the extractor returns for one subtree.
///
/// A selected cluster retains its own stability; an unselected one passes its
/// children's total upward, which is how the extractor propagates a score.
fn returned_score(condensed: &CondensedForest, cluster_id: usize) -> f32 {
    if selects_within_subtree(condensed, cluster_id) {
        cluster_at(condensed, cluster_id).stability
    } else {
        children_total(condensed, cluster_id)
    }
}

/// Whether the rule selects `cluster_id` when only its subtree is considered.
fn selects_within_subtree(condensed: &CondensedForest, cluster_id: usize) -> bool {
    let cluster = cluster_at(condensed, cluster_id);
    cluster.children.is_empty() || cluster.stability > children_total(condensed, cluster_id)
}

/// Whether any strict ancestor of `cluster_id` is itself selected.
///
/// A selected ancestor replaces the descendant selections, so descendants of a
/// selected cluster never survive in the final set.
fn has_selected_ancestor(
    condensed: &CondensedForest,
    cluster_id: usize,
    allow_single_cluster: bool,
) -> bool {
    let mut current = cluster_at(condensed, cluster_id).parent;
    while let Some(ancestor) = current {
        if is_selected(condensed, ancestor, allow_single_cluster) {
            return true;
        }
        current = cluster_at(condensed, ancestor).parent;
    }
    false
}

/// Whether the rule selects `cluster_id` when the root may or may not compete.
///
/// A generated graph is connected, so its one root covers the whole dataset
/// and is the only cluster without a parent.
fn is_selected(condensed: &CondensedForest, cluster_id: usize, allow_single_cluster: bool) -> bool {
    let is_root = cluster_at(condensed, cluster_id).parent.is_none();
    (allow_single_cluster || !is_root) && selects_within_subtree(condensed, cluster_id)
}

/// The selection set the rule implies for a whole condensed forest.
fn expected_selection(condensed: &CondensedForest, allow_single_cluster: bool) -> Vec<usize> {
    (0..condensed.clusters.len())
        .filter(|&cluster_id| {
            is_selected(condensed, cluster_id, allow_single_cluster)
                && !has_selected_ancestor(condensed, cluster_id, allow_single_cluster)
        })
        .collect()
}

/// Condense the spanning tree of one generated graph.
fn condense(node_count: usize, weights: &[u8]) -> CondensedForest {
    let forest = parallel_kruskal(node_count, &harvest_for(node_count, weights))
        .expect("a complete graph is connected and its weights are finite");
    assert!(
        forest.is_tree(),
        "a complete graph must yield one spanning tree"
    );
    let min_cluster_size = NonZeroUsize::new(MIN_CLUSTER_SIZE).expect("constant is non-zero");
    CondensedForest::from_mst(node_count, forest.edges(), min_cluster_size)
        .expect("a validated spanning tree must condense")
}

/// Points that leave the root before its last event.
fn early_leavers(condensed: &CondensedForest) -> HashSet<usize> {
    let events = &cluster_at(condensed, 0).events;
    let last = events
        .iter()
        .map(|event| match *event {
            CondensedEvent::Point { lambda, .. } | CondensedEvent::ChildCluster { lambda, .. } => {
                lambda
            }
        })
        .max_by(f32::total_cmp)
        .expect("a root has at least one event");
    events
        .iter()
        .filter_map(|event| match *event {
            CondensedEvent::Point { index, lambda } if lambda < last => Some(index),
            _ => None,
        })
        .collect()
}

/// Largest forest whose non-nested cluster sets are all enumerated.
const MAX_SPARSE_NODES: usize = 8;

/// Draw any finite, non-negative weight, favouring the numerical boundaries.
fn valid_weight() -> impl Strategy<Value = f32> {
    prop_oneof![
        1 => prop_oneof![Just(0.0_f32), Just(-0.0_f32)],
        2 => (1_u32..0x0080_0000).prop_map(f32::from_bits),
        2 => (MIN_WEIGHT..=MAX_WEIGHT).prop_map(f32::from),
        3 => (0_u32..0x7F80_0000).prop_map(f32::from_bits),
    ]
}

/// Draw a forest over a few points and a minimum cluster size it can meet.
///
/// Each point after the first may attach to any earlier one, so every tree
/// shape can occur; a point that does not attach starts a new component.
fn sparse_forest_strategy() -> impl Strategy<Value = (usize, Vec<CandidateEdge>, NonZeroUsize)> {
    let link_strategy = prop::collection::vec(
        (
            any::<prop::sample::Index>(),
            valid_weight(),
            prop::bool::weighted(0.85),
        ),
        0..MAX_SPARSE_NODES,
    );
    (link_strategy, 1_usize..=3).prop_map(|(links, minimum)| {
        let node_count = links.len().saturating_add(1);
        let edges = (1_usize..)
            .zip(0_u64..)
            .zip(links)
            .filter(|(_, (_, _, is_attached))| *is_attached)
            .map(|((point, sequence), (earlier, weight, _))| {
                CandidateEdge::new(earlier.index(point), point, weight, sequence)
            })
            .collect();
        let minimum_size = NonZeroUsize::new(minimum.min(node_count)).unwrap_or(NonZeroUsize::MIN);
        (node_count, edges, minimum_size)
    })
}

/// Score every set of non-nested clusters in one subtree, the empty set first.
///
/// Sums start at zero and follow child order, as the extractor's do.
#[expect(
    clippy::float_arithmetic,
    reason = "each score must mirror the extractor's f32 child accumulator"
)]
fn antichain_scores(condensed: &CondensedForest, cluster_id: usize) -> Vec<f32> {
    let cluster = cluster_at(condensed, cluster_id);
    let mut scores = cluster
        .children
        .iter()
        .fold(vec![0.0_f32], |totals, child| {
            let options = antichain_scores(condensed, *child);
            totals
                .iter()
                .flat_map(|total| options.iter().map(move |option| total + option))
                .collect()
        });
    scores.push(cluster.stability);
    scores
}

/// Score the clusters `selected` within one subtree.
#[expect(
    clippy::float_arithmetic,
    reason = "the score must mirror the extractor's f32 child accumulator"
)]
fn selected_score(condensed: &CondensedForest, cluster_id: usize, selected: &[usize]) -> f32 {
    let cluster = cluster_at(condensed, cluster_id);
    if selected.contains(&cluster_id) {
        return cluster.stability;
    }
    cluster.children.iter().fold(0.0_f32, |total, child| {
        total + selected_score(condensed, *child, selected)
    })
}

/// Count the selected clusters on the path from `cluster_id` to its root.
fn selected_on_path(condensed: &CondensedForest, cluster_id: usize, selected: &[usize]) -> usize {
    core::iter::successors(Some(cluster_id), |id| cluster_at(condensed, *id).parent)
        .filter(|id| selected.contains(id))
        .count()
}

proptest! {
    #![proptest_config(suite_proptest_config(CASES))]

    /// Every valid weight yields usable stabilities and a maximal selection.
    #[test]
    fn selection_is_maximal_for_any_valid_weight(
        (node_count, edges, minimum) in sparse_forest_strategy(),
        allow_single_cluster in any::<bool>(),
    ) {
        let forest = parallel_kruskal(node_count, &EdgeHarvest::new(edges))
            .expect("finite edges between distinct points form a forest");
        let condensed = CondensedForest::from_mst(node_count, forest.edges(), minimum)
            .expect("a validated forest must condense");
        let selected = select_stable_clusters(&condensed, allow_single_cluster)
            .expect("a condensed forest must select clusters");
        let excluded = match condensed.roots.as_slice() {
            [root] if !allow_single_cluster => Some(*root),
            _ => None,
        };

        for (id, cluster) in condensed.clusters.iter().enumerate() {
            prop_assert!(cluster.stability >= 0.0, "stability {}", cluster.stability);
            if cluster.children.is_empty() {
                // One selected cluster per path is both a cover and unnested.
                // An excluded root without children leaves only noise.
                let expected = usize::from(excluded != Some(id));
                prop_assert_eq!(selected_on_path(&condensed, id, &selected), expected);
            }
        }
        for root in condensed.roots.iter().copied() {
            let mut scores = antichain_scores(&condensed, root);
            if excluded == Some(root) {
                // The last score is the root on its own, which may not compete.
                scores.pop();
            }
            let best = scores.into_iter().fold(0.0, f32::max);
            let actual = selected_score(&condensed, root, &selected);
            prop_assert_eq!(actual.to_bits(), best.to_bits());
        }
    }

    /// An exact tie keeps the children, so the selection set always matches the
    /// strict excess-of-mass rule, whether or not the root may compete.
    #[test]
    fn eom_selection_keeps_exact_ties_as_children(
        (node_count, weights) in complete_graph_strategy(),
        allow_single_cluster in any::<bool>(),
    ) {
        let condensed = condense(node_count, &weights);
        let mut actual = select_stable_clusters(&condensed, allow_single_cluster)
            .expect("a condensed forest must be selectable");
        actual.sort_unstable();

        prop_assert_eq!(actual, expected_selection(&condensed, allow_single_cluster));
    }

    /// A selected root keeps exactly the points that stay until its last event.
    #[test]
    fn selected_root_leaves_early_points_as_noise((node_count, weights) in complete_graph_strategy()) {
        let condensed = condense(node_count, &weights);
        let selected = select_stable_clusters(&condensed, true).expect("selection");
        prop_assume!(selected == [0]);

        let labels = extract_flat_labels(node_count, &condensed, true).expect("labels");
        let noise = labels
            .iter()
            .enumerate()
            .filter_map(|(point, &label)| (label != 0).then_some(point))
            .collect::<HashSet<_>>();
        prop_assert_eq!(noise, early_leavers(&condensed));
    }
}
