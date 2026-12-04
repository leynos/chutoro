//! Bounded Kani checks for the production edge-harvest ordering helpers.
//!
//! The Verus proofs in `verus/edge_harvest_proofs.rs` reason about
//! `CandidateEdgeSpec` with an integer distance. They are legitimate abstract
//! models, but nothing in that file observes the Rust comparator. These
//! harnesses therefore exercise the shipped `CandidateEdge::cmp`,
//! `CandidateEdge::canonicalize`, and `CandidateEdge::harvest_order` directly,
//! comparing distances by bit pattern so signed zero and NaN payloads stay
//! visible. They do not sort vectors under Kani and do not claim refinement
//! between the Verus types and the Rust types.

use std::cmp::Ordering;

use crate::hnsw::types::CandidateEdge;

/// Draws one candidate edge with symbolic endpoints, distance, and sequence.
fn any_candidate_edge() -> CandidateEdge {
    CandidateEdge::new(kani::any(), kani::any(), kani::any(), kani::any())
}

/// Verifies that `CandidateEdge::cmp` follows the documented field priority.
///
/// A differing distance decides first through `f32::total_cmp`. Equal
/// distances fall through to source, then target, then sequence. The harness
/// also asserts antisymmetry and that comparison equality is exactly bitwise
/// equality of all four fields, which is the property the Verus
/// antisymmetry lemma cannot transfer to the Rust type while the signed-zero
/// and NaN `PartialEq` mismatch remains (FV01).
///
/// # Verification Bounds
///
/// - **Edges**: 2, every field symbolic
/// - **Distances**: Arbitrary `f32` bit patterns
/// - **Unwind**: 2
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(2)]
fn verify_candidate_edge_order_matches_fields() {
    let first = any_candidate_edge();
    let second = any_candidate_edge();
    let observed = first.cmp(&second);
    let distance_order = first.distance().total_cmp(&second.distance());

    if distance_order.is_ne() {
        kani::assert(
            observed == distance_order,
            "a differing distance must decide the edge order",
        );
        kani::cover!(true, "distance-priority branch is reachable");
    } else if first.source() != second.source() {
        kani::assert(
            observed == first.source().cmp(&second.source()),
            "source must break an equal-distance tie",
        );
        kani::cover!(true, "source tie-break branch is reachable");
    } else if first.target() != second.target() {
        kani::assert(
            observed == first.target().cmp(&second.target()),
            "target must break an equal-distance, equal-source tie",
        );
        kani::cover!(true, "target tie-break branch is reachable");
    } else {
        kani::assert(
            observed == first.sequence().cmp(&second.sequence()),
            "sequence must break the remaining tie",
        );
        kani::cover!(true, "sequence tie-break branch is reachable");
    }

    kani::assert(
        first.cmp(&second) == second.cmp(&first).reverse(),
        "edge comparison must be antisymmetric",
    );

    let fields_match_bitwise = first.distance().to_bits() == second.distance().to_bits()
        && first.source() == second.source()
        && first.target() == second.target()
        && first.sequence() == second.sequence();
    kani::assert(
        (first.cmp(&second) == Ordering::Equal) == fields_match_bitwise,
        "comparison equality must be exact bitwise field equality",
    );
}

/// Verifies that canonicalization orders endpoints and preserves the payload.
///
/// The canonical form has `source <= target`; the distance bits and the
/// sequence are copied unchanged in either orientation.
///
/// # Verification Bounds
///
/// - **Edges**: 1, every field symbolic
/// - **Orientations**: Both `source <= target` and `source > target`
/// - **Unwind**: 2
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(2)]
fn verify_candidate_edge_canonicalize_preserves_fields() {
    let source: usize = kani::any();
    let target: usize = kani::any();
    let distance: f32 = kani::any();
    let sequence: u64 = kani::any();
    let canonical = CandidateEdge::new(source, target, distance, sequence).canonicalize();

    kani::assert(
        canonical.source() == source.min(target),
        "canonical source must be the smaller endpoint",
    );
    kani::assert(
        canonical.target() == source.max(target),
        "canonical target must be the larger endpoint",
    );
    kani::assert(
        canonical.source() <= canonical.target(),
        "canonical endpoints must be ordered",
    );
    kani::assert(
        canonical.distance().to_bits() == distance.to_bits(),
        "canonicalization must preserve the exact distance bits",
    );
    kani::assert(
        canonical.sequence() == sequence,
        "canonicalization must preserve the sequence",
    );

    kani::cover!(source > target, "reversed orientation is reachable");
    kani::cover!(
        source <= target,
        "already-canonical orientation is reachable"
    );
}

/// Verifies that the shared harvest order is sequence-first and total.
///
/// Sequence decides whenever the two edges come from different insertions;
/// equal sequences fall back to `CandidateEdge::cmp`. Antisymmetry is checked
/// for the composed relation.
///
/// # Verification Bounds
///
/// - **Edges**: 2, every field symbolic
/// - **Sequences**: Arbitrary `u64`, including equality
/// - **Unwind**: 2
#[kani::proof]
#[kani::solver(kissat)]
#[kani::unwind(2)]
fn verify_harvest_order_is_sequence_first() {
    let first = any_candidate_edge();
    let second = any_candidate_edge();
    let observed = first.harvest_order(&second);

    if first.sequence() != second.sequence() {
        kani::assert(
            observed == first.sequence().cmp(&second.sequence()),
            "sequence must decide edges from different insertions",
        );
        kani::cover!(true, "sequence-priority branch is reachable");
    } else {
        kani::assert(
            observed == first.cmp(&second),
            "the natural edge order must break a sequence tie",
        );
        kani::cover!(true, "natural-order tie branch is reachable");
    }

    kani::assert(
        first.harvest_order(&second) == second.harvest_order(&first).reverse(),
        "harvest order must be antisymmetric",
    );
}
