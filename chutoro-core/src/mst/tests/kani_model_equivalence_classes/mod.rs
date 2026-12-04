//! Exhaustive finite-class equivalence evidence for the sequential Kani model.
//!
//! The existing `kani_model_equivalence` module covers four assigned weight
//! schemes and two deselected-edge encodings, then adds selected duplicate and
//! error fixtures. Its domain statement therefore cannot claim every input the
//! model accepts. This module widens the *enumerated* domain:
//!
//! - every subset of the complete graph on one to four nodes, under every weak
//!   ordering of the selected edges and two rank mappings;
//! - every endpoint-orientation mask on the full four-node graph for three
//!   weight classes;
//! - every sequence permutation and every input permutation for two classes;
//! - duplicate replacement placements across orientation, weight, and sequence
//!   relations; and
//! - every position for an invalid source, target, or NaN edge.
//!
//! What this does not establish: the model still accepts at most four nodes
//! and six canonical edges, the sweeps are exhaustive over the enumerated
//! finite classes rather than a refinement theorem, and the sequential oracle
//! is not compared for signed-zero classes because its deduplication uses
//! `total_cmp` while production and the model use floating-point equality.

use super::super::kani_model::{ModelForest, kruskal_model};
use super::super::property::oracle::sequential_kruskal_edges;
use super::super::{MinimumSpanningForest, MstEdge, parallel_kruskal_from_edges};

use crate::CandidateEdge;

mod duplicates;
mod generators;
mod invalid_inputs;
mod sweeps;

/// Bitwise observation of one selected MST edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EdgeBits {
    /// Canonical smaller endpoint.
    source: usize,
    /// Canonical larger endpoint.
    target: usize,
    /// Exact weight bits, preserving signed zero and NaN payloads.
    weight_bits: u32,
    /// Deterministic insertion sequence.
    sequence: u64,
}

/// Captures one `MstEdge` without consulting its floating-point equality.
fn edge_bits(edge: &MstEdge) -> EdgeBits {
    EdgeBits {
        source: edge.source(),
        target: edge.target(),
        weight_bits: edge.weight().to_bits(),
        sequence: edge.sequence(),
    }
}

/// Captures a production forest as bitwise edges and a component count.
fn production_forest_bits(forest: &MinimumSpanningForest) -> (Vec<EdgeBits>, usize) {
    (
        forest.edges().iter().map(edge_bits).collect(),
        forest.component_count(),
    )
}

/// Captures the model forest in the same representation.
fn model_forest_bits(forest: &ModelForest) -> (Vec<EdgeBits>, usize) {
    (
        forest.edges().iter().map(edge_bits).collect(),
        forest.component_count(),
    )
}

/// Compares model and production for one fixture, returning production bits.
///
/// Both implementations must accept the fixture and select exactly the same
/// edges, in the same order, with the same exact weight bits and component
/// count.
fn check_model_matches_production(
    node_count: usize,
    candidates: &[CandidateEdge],
) -> Result<(Vec<EdgeBits>, usize), String> {
    let production = parallel_kruskal_from_edges(node_count, candidates)
        .map_err(|error| format!("production Kruskal failed for {candidates:?}: {error}"))?;
    let model = kruskal_model(node_count, candidates.iter())
        .map_err(|error| format!("Kani model failed for {candidates:?}: {error}"))?;

    let production_bits = production_forest_bits(&production);
    let model_bits = model_forest_bits(&model);
    if model_bits != production_bits {
        return Err(format!(
            "model/production mismatch for nodes={node_count}, input={candidates:?}: \
             model={model_bits:?}, production={production_bits:?}",
        ));
    }
    Ok(production_bits)
}

/// Asserts model and production agree bitwise, returning production bits.
fn assert_model_matches_production(
    node_count: usize,
    candidates: &[CandidateEdge],
) -> (Vec<EdgeBits>, usize) {
    match check_model_matches_production(node_count, candidates) {
        Ok(bits) => bits,
        Err(divergence) => panic!("{divergence}"),
    }
}

/// Asserts the independent sequential oracle selects the same edges.
///
/// Only call this for fixtures without signed zero: the oracle deduplicates by
/// `total_cmp`, while production and the model deduplicate by floating-point
/// equality, so a `-0.0`/`+0.0` pair is intentionally out of the oracle's
/// domain.
fn assert_oracle_agrees(
    node_count: usize,
    candidates: &[CandidateEdge],
    production_bits: &(Vec<EdgeBits>, usize),
) {
    let oracle: Vec<EdgeBits> = sequential_kruskal_edges(node_count, candidates)
        .into_iter()
        .map(|(source, target, weight, sequence)| EdgeBits {
            source,
            target,
            weight_bits: weight.to_bits(),
            sequence,
        })
        .collect();
    assert_eq!(
        production_bits.0, oracle,
        "the sequential oracle selected different edges for nodes={node_count}, \
         input={candidates:?}",
    );
}
