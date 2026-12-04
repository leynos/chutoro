//! Invalid-edge position sweeps for the bounded MST model.
//!
//! Each fixture holds at most six valid non-loop edges and one invalid edge.
//! Both implementations must report the same first validation error as the
//! independent oracle for every insertion position.

use super::super::super::kani_model::kruskal_model;
use super::super::super::parallel_kruskal_from_edges;
use super::super::super::property::oracle::first_validation_error;
use super::generators::complete_graph_pairs;

use crate::CandidateEdge;

/// Which field of the inserted edge is invalid.
#[derive(Clone, Copy, Debug)]
enum InvalidKind {
    /// The source is outside the four-node graph.
    Source,
    /// The target is outside the four-node graph.
    Target,
    /// The weight is NaN.
    Nan,
}

/// Builds the invalid edge for `kind`.
fn invalid_edge(kind: InvalidKind) -> CandidateEdge {
    /// The first node id outside a four-node graph.
    const INVALID_NODE: usize = 4;
    match kind {
        InvalidKind::Source => CandidateEdge::new(INVALID_NODE, 0, 1.5, 99),
        InvalidKind::Target => CandidateEdge::new(0, INVALID_NODE, 1.5, 99),
        InvalidKind::Nan => CandidateEdge::new(0, 1, f32::NAN, 99),
    }
}

/// Builds the first `count` valid complete-graph edges.
fn valid_edges(count: usize) -> Vec<CandidateEdge> {
    /// Weights for the valid prefix edges.
    const WEIGHTS: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    assert!(count <= 6, "at most six valid non-loop edges are allowed");
    complete_graph_pairs(4)
        .into_iter()
        .take(count)
        .zip(WEIGHTS)
        .enumerate()
        .map(|(sequence, ((source, target), weight))| {
            CandidateEdge::new(source, target, weight, sequence_u64(sequence))
        })
        .collect()
}

/// Converts a small index into a sequence number without a panic path.
fn sequence_u64(index: usize) -> u64 {
    u64::try_from(index).unwrap_or(u64::MAX)
}

#[test]
fn model_and_production_match_the_oracle_for_every_invalid_edge_position() {
    let mut cases = 0usize;
    for valid_count in 0..=6 {
        let valid = valid_edges(valid_count);
        for position in 0..=valid_count {
            for kind in [InvalidKind::Source, InvalidKind::Target, InvalidKind::Nan] {
                let mut candidates = valid.clone();
                candidates.insert(position, invalid_edge(kind));

                let oracle = first_validation_error(4, &candidates)
                    .expect("an invalid edge must have an oracle error");
                let production = parallel_kruskal_from_edges(4, &candidates)
                    .expect_err("production must reject the invalid edge");
                let model = kruskal_model(4, candidates.iter())
                    .expect_err("the model must reject the invalid edge");

                assert_eq!(
                    production, oracle,
                    "production must report the oracle's first error at position {position}",
                );
                assert_eq!(
                    model, oracle,
                    "the model must report the oracle's first error at position {position}",
                );
                cases = cases.saturating_add(1);
            }
        }
    }
    assert_eq!(
        cases, 84,
        "every valid count, position, and invalid kind must be swept",
    );
}
