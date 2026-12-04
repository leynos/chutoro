//! Duplicate-placement sweeps for the bounded MST model.
//!
//! A duplicate replaces an existing candidate, so the input stays at the
//! model's six-edge bound. The copied pair, replacement position, orientation,
//! weight relation, and sequence relation all vary. Two named signed-zero
//! fixtures then make the retained bits observable without touching
//! `PartialEq`.

use super::generators::{complete_graph_pairs, sequence_u64};
use super::{EdgeBits, assert_model_matches_production, assert_oracle_agrees};

use crate::CandidateEdge;

/// Weight relation of a duplicate to the edge it copies.
#[derive(Clone, Copy, Debug)]
enum WeightRelation {
    /// The duplicate weighs less than the copied edge.
    Lower,
    /// The duplicate copies the exact weight.
    Equal,
    /// The duplicate weighs more than the copied edge.
    Higher,
}

/// Sequence relation of a duplicate to the edge it copies.
#[derive(Clone, Copy, Debug)]
enum SequenceRelation {
    /// The duplicate carries a lower sequence.
    Lower,
    /// The duplicate copies the exact sequence.
    Equal,
    /// The duplicate carries a higher sequence.
    Higher,
}

/// Ascending base weights used by the duplicate sweep.
const BASE_WEIGHTS: [f32; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];

/// Weights one step below the ascending base weights.
const LOWER_WEIGHTS: [f32; 6] = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0];

/// Weights one step above the ascending base weights.
const HIGHER_WEIGHTS: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

/// Returns the six ascending complete-graph edges used as the base input.
fn base_edges() -> Vec<CandidateEdge> {
    let pairs = complete_graph_pairs(4);
    pairs
        .iter()
        .zip(BASE_WEIGHTS)
        .enumerate()
        .map(|(sequence, (&(source, target), weight))| {
            CandidateEdge::new(
                source,
                target,
                weight,
                sequence_u64(sequence).saturating_add(1),
            )
        })
        .collect()
}

/// Returns the copied edge's weight under `relation`.
fn duplicate_weight(copied: usize, relation: WeightRelation) -> f32 {
    let table = match relation {
        WeightRelation::Lower => &LOWER_WEIGHTS,
        WeightRelation::Equal => &BASE_WEIGHTS,
        WeightRelation::Higher => &HIGHER_WEIGHTS,
    };
    table.get(copied).copied().unwrap_or(f32::NAN)
}

/// Returns the copied edge's sequence under `relation`.
fn duplicate_sequence(copied: usize, relation: SequenceRelation) -> u64 {
    // Base sequences start at one so `Lower` is strictly below `Equal` even
    // when the copied edge is index zero.
    let base = sequence_u64(copied).saturating_add(1);
    match relation {
        SequenceRelation::Lower => base.saturating_sub(1),
        SequenceRelation::Equal => base,
        SequenceRelation::Higher => base.saturating_add(1),
    }
}

/// One duplicate placement in the sweep.
#[derive(Clone, Copy, Debug)]
struct DuplicatePlacement {
    /// Index of the edge being copied.
    copied: usize,
    /// Index of the candidate replaced by the duplicate.
    replaced: usize,
    /// Whether the duplicate reverses the copied endpoints.
    is_flipped: bool,
    /// Weight relation to the copied edge.
    weight_relation: WeightRelation,
    /// Sequence relation to the copied edge.
    sequence_relation: SequenceRelation,
}

/// Builds one input from a duplicate placement.
fn duplicate_edges(placement: DuplicatePlacement) -> Vec<CandidateEdge> {
    let DuplicatePlacement {
        copied,
        replaced,
        is_flipped,
        weight_relation,
        sequence_relation,
    } = placement;
    let mut edges = base_edges();
    let Some(original) = edges.get(copied).copied() else {
        panic!("the copied index must be in range");
    };
    let (duplicate_source, duplicate_target) = if is_flipped {
        (original.target(), original.source())
    } else {
        (original.source(), original.target())
    };
    let duplicate = CandidateEdge::new(
        duplicate_source,
        duplicate_target,
        duplicate_weight(copied, weight_relation),
        duplicate_sequence(copied, sequence_relation),
    );
    let Some(slot) = edges.get_mut(replaced) else {
        panic!("the replaced index must be in range");
    };
    *slot = duplicate;
    edges
}

/// Checks the nine relation pairs for one copied pair, position, and orientation.
fn check_relation_pairs(copied: usize, replaced: usize, is_flipped: bool) -> usize {
    let mut cases = 0usize;
    for weight_relation in [
        WeightRelation::Lower,
        WeightRelation::Equal,
        WeightRelation::Higher,
    ] {
        for sequence_relation in [
            SequenceRelation::Lower,
            SequenceRelation::Equal,
            SequenceRelation::Higher,
        ] {
            let candidates = duplicate_edges(DuplicatePlacement {
                copied,
                replaced,
                is_flipped,
                weight_relation,
                sequence_relation,
            });
            assert_eq!(
                candidates.len(),
                6,
                "a replacement must not grow the six-edge input",
            );
            let production = assert_model_matches_production(4, &candidates);
            assert_oracle_agrees(4, &candidates, &production);
            cases = cases.saturating_add(1);
        }
    }
    cases
}

/// Builds the bitwise expectation for one forest edge.
fn expected_edge(source: usize, target: usize, weight: f32, sequence: u64) -> EdgeBits {
    EdgeBits {
        source,
        target,
        weight_bits: weight.to_bits(),
        sequence,
    }
}

#[test]
fn model_matches_production_for_every_duplicate_replacement() {
    let mut cases = 0usize;
    for copied in 0..6 {
        for replaced in 0..6 {
            if copied == replaced {
                continue;
            }
            for is_flipped in [false, true] {
                cases = cases.saturating_add(check_relation_pairs(copied, replaced, is_flipped));
            }
        }
    }
    assert_eq!(
        cases, 540,
        "every copied pair, position, orientation, and relation must be swept",
    );
}

#[test]
fn signed_zero_duplicates_adjacent_after_sorting_are_deduplicated() {
    let candidates = vec![
        CandidateEdge::new(1, 2, -0.0, 0),
        CandidateEdge::new(1, 2, 0.0, 1),
        CandidateEdge::new(0, 1, 1.0, 2),
        CandidateEdge::new(0, 2, 2.0, 3),
        CandidateEdge::new(0, 3, 3.0, 4),
        CandidateEdge::new(1, 3, 4.0, 5),
    ];

    let (selected, component_count) = assert_model_matches_production(4, &candidates);

    assert_eq!(component_count, 1, "the fixture must span one component");
    assert_eq!(
        selected,
        vec![
            expected_edge(1, 2, -0.0, 0),
            expected_edge(0, 1, 1.0, 2),
            expected_edge(0, 3, 3.0, 4),
        ],
        "deduplication must keep the first sorted duplicate, whose bits are -0.0",
    );
    assert_eq!(
        selected.first().map(|edge| edge.weight_bits),
        Some((-0.0_f32).to_bits()),
        "the retained signed zero must be observable by bit pattern",
    );
}

#[test]
fn signed_zero_duplicates_separated_by_a_zero_weight_pair_agree_bitwise() {
    // The `(1, 2, +0.0, 2)` duplicate is rejected as a cycle after the
    // `(1, 2, -0.0, 0)` edge is accepted, so the forest cannot distinguish
    // adjacent-only from global deduplication. This fixture pins bitwise
    // model/production agreement and the retained signed-zero bits instead.
    let candidates = vec![
        CandidateEdge::new(1, 2, -0.0, 0),
        CandidateEdge::new(0, 3, 0.0, 1),
        CandidateEdge::new(1, 2, 0.0, 2),
        CandidateEdge::new(0, 1, 1.0, 3),
        CandidateEdge::new(0, 2, 2.0, 4),
        CandidateEdge::new(1, 3, 3.0, 5),
    ];

    let (selected, component_count) = assert_model_matches_production(4, &candidates);

    assert_eq!(component_count, 1, "the fixture must span one component");
    assert_eq!(
        selected,
        vec![
            expected_edge(1, 2, -0.0, 0),
            expected_edge(0, 3, 0.0, 1),
            expected_edge(0, 1, 1.0, 3),
        ],
        "the separated signed-zero fixture must agree bitwise with production",
    );
    assert!(
        selected
            .iter()
            .any(|edge| edge.weight_bits == (-0.0_f32).to_bits()),
        "the forest must retain the negative-zero edge",
    );
    assert!(
        selected
            .iter()
            .any(|edge| edge.weight_bits == 0.0_f32.to_bits()),
        "the forest must retain the intervening positive-zero edge",
    );
}
