//! Exhaustive subset, orientation, and permutation sweeps.
//!
//! Each test sweeps one dimension separately; the dimensions are deliberately
//! not multiplied into one Cartesian product.

use rstest::rstest;

use crate::EdgeHarvest;

use super::super::super::kani_model::kruskal_model;
use super::super::super::{parallel_kruskal, parallel_kruskal_from_edges};
use super::generators::{
    RankMapping, WeightClass, build_ranked_edges, complete_graph_pairs, oriented_edges,
    permutations, permute_edges, selected_pairs, sequence_permuted_edges, weak_orderings,
};
use super::{
    assert_model_matches_production, assert_oracle_agrees, model_forest_bits,
    production_forest_bits,
};

/// The ordered-Bell assignments of the four-node complete graph per mapping.
const FOUR_NODE_ASSIGNMENTS: usize = 9_366;

/// The number of permutations of six edges.
const SIX_EDGE_PERMUTATIONS: usize = 720;

/// Sweeps every subset and weak ordering under one rank mapping.
#[rstest]
#[case::integer_ranks(RankMapping::Integer)]
#[case::fractional_ranks(RankMapping::Fractional)]
fn model_matches_every_subset_and_weak_ordering(#[case] mapping: RankMapping) {
    let mut four_node_assignments = 0usize;

    for node_count in 1..=4 {
        let assignments = sweep_node_count(node_count, mapping);
        if node_count == 4 {
            four_node_assignments = assignments;
        }
    }

    assert_eq!(
        four_node_assignments, FOUR_NODE_ASSIGNMENTS,
        "the four-node sweep must enumerate every subset and weak ordering",
    );
}

/// Sweeps every subset of a node count's complete graph.
fn sweep_node_count(node_count: usize, mapping: RankMapping) -> usize {
    let pairs = complete_graph_pairs(node_count);
    (0..(1usize << pairs.len()))
        .map(|mask| sweep_mask(node_count, &pairs, mask, mapping))
        .sum()
}

/// Sweeps every weak ordering of one selected subset.
fn sweep_mask(
    node_count: usize,
    pairs: &[(usize, usize)],
    mask: usize,
    mapping: RankMapping,
) -> usize {
    let selected = selected_pairs(pairs, mask);
    let orderings = weak_orderings(selected.len());
    let mut assignments = 0usize;
    for ranks in orderings {
        let candidates = build_ranked_edges(&selected, &ranks, mapping);
        let production = assert_model_matches_production(node_count, &candidates);
        assert_oracle_agrees(node_count, &candidates, &production);
        assignments = assignments.saturating_add(1);
    }
    assignments
}

/// Sweeps all 64 endpoint-orientation masks for one weight class.
#[rstest]
#[case::all_equal(WeightClass::AllEqual)]
#[case::ascending(WeightClass::Ascending)]
#[case::paired_ties(WeightClass::PairedTies)]
fn model_matches_every_orientation_mask(#[case] class: WeightClass) {
    let pairs = complete_graph_pairs(4);
    assert_eq!(pairs.len(), 6, "four nodes have six canonical edges");
    let weights = class.weights(pairs.len());

    for mask in 0..64usize {
        let candidates = oriented_edges(&pairs, mask, &weights);
        let production = assert_model_matches_production(4, &candidates);
        assert_oracle_agrees(4, &candidates, &production);
    }
}

/// Sweeps all 720 sequence permutations for one weight class.
#[rstest]
#[case::all_equal(WeightClass::AllEqual)]
#[case::paired_ties(WeightClass::PairedTies)]
fn model_matches_every_sequence_permutation(#[case] class: WeightClass) {
    let pairs = complete_graph_pairs(4);
    let weights = class.weights(pairs.len());
    let permutation_list = permutations(6);
    assert_eq!(
        permutation_list.len(),
        SIX_EDGE_PERMUTATIONS,
        "six edges have 720 permutations",
    );

    for permutation in &permutation_list {
        let candidates = sequence_permuted_edges(&pairs, &weights, permutation);
        let production = assert_model_matches_production(4, &candidates);
        assert_oracle_agrees(4, &candidates, &production);
    }
}

/// Sweeps all 720 input permutations for one weight class.
///
/// The direct slice is compared with the model on the same order. The public
/// harvest path sorts by sequence first, so the model is run again on
/// `EdgeHarvest::as_slice()` and both public results must agree with the
/// direct slice.
#[rstest]
#[case::all_equal(WeightClass::AllEqual)]
#[case::paired_ties(WeightClass::PairedTies)]
fn model_matches_every_input_permutation(#[case] class: WeightClass) {
    let pairs = complete_graph_pairs(4);
    let weights = class.weights(pairs.len());
    let base = oriented_edges(&pairs, 0, &weights);
    let permutation_list = permutations(6);
    assert_eq!(
        permutation_list.len(),
        SIX_EDGE_PERMUTATIONS,
        "six edges have 720 input permutations",
    );

    for permutation in &permutation_list {
        let candidates = permute_edges(&base, permutation);
        let direct = assert_model_matches_production(4, &candidates);
        assert_oracle_agrees(4, &candidates, &direct);

        let harvest = EdgeHarvest::new(candidates);
        let public = parallel_kruskal(4, &harvest).expect("public Kruskal must accept valid edges");
        let public_bits = production_forest_bits(&public);
        let model_bits = kruskal_model(4, harvest.as_slice().iter())
            .map(|model| model_forest_bits(&model))
            .expect("the model must accept valid edges in harvest order");
        assert_eq!(
            public_bits, model_bits,
            "the public harvest path must agree with the model on its slice order",
        );
        assert_eq!(
            public_bits, direct,
            "the public harvest path must select the same forest as the direct slice",
        );
    }
}

/// Verifies that direct and public production entry points agree on a sample.
#[test]
fn public_and_direct_entry_points_agree_on_the_identical_order() {
    let pairs = complete_graph_pairs(4);
    let weights = WeightClass::PairedTies.weights(pairs.len());
    let candidates = oriented_edges(&pairs, 0, &weights);

    let direct = parallel_kruskal_from_edges(4, &candidates).expect("direct Kruskal must accept");
    let harvest = EdgeHarvest::new(candidates);
    let public = parallel_kruskal(4, &harvest).expect("public Kruskal must accept");

    assert_eq!(
        production_forest_bits(&direct),
        production_forest_bits(&public)
    );
}
