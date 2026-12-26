//! Hand-calculated cluster stability at each kind of lifetime boundary.
//!
//! The sibling `condense` module accumulates a cluster's stability from the
//! levels at which its points leave. Zero and subnormal edge weights have
//! infinite reciprocals, so these cases pin finite, equal and infinite levels.
//!
//! The sibling `oracle` module checks whole hierarchies, selections and labels
//! independently. The `property` module generates larger exact ties.

use super::CondensedForest;
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};
use rstest::rstest;
use std::num::NonZeroUsize;

/// Two pairs joined by one bridge give a root with two leaf clusters, so each
/// score follows by hand from the reciprocal weights.
#[rstest]
#[case::finite_levels([1.0, 1.0, 2.0], 2.0, 1.0)]
#[case::equal_finite_levels([1.0; 3], 4.0, 0.0)]
#[case::finite_birth_infinite_exit([0.0, 0.0, 1.0], 4.0, f32::INFINITY)]
#[case::negative_zero([-0.0, -0.0, 1.0], 4.0, f32::INFINITY)]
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
