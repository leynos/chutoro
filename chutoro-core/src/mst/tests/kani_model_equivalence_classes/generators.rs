//! Finite-class generators for the model-equivalence sweeps.
//!
//! Every generator asserts the model's bounds: at most four nodes, six
//! canonical edges, six weak-ordering elements, and six permutation elements.

use crate::CandidateEdge;

/// Rank-to-weight mapping applied to one weak ordering.
#[derive(Clone, Copy, Debug)]
pub(super) enum RankMapping {
    /// Ranks `0..=5` become the non-negative integers `0.0..=5.0`.
    Integer,
    /// Ranks `0..=5` become the negative fractions `-0.5..=-5.5`.
    Fractional,
}

impl RankMapping {
    /// Returns the weight assigned to `rank`.
    pub(super) fn weight(self, rank: usize) -> f32 {
        /// Non-negative integer weights indexed by rank.
        const INTEGER: [f32; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        /// Negative fractional weights indexed by rank.
        const FRACTIONAL: [f32; 6] = [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5];

        let table = match self {
            Self::Integer => &INTEGER,
            Self::Fractional => &FRACTIONAL,
        };
        table.get(rank).copied().unwrap_or(f32::NAN)
    }
}

/// Fixed weight classes used by the orientation and permutation sweeps.
#[derive(Clone, Copy, Debug)]
pub(super) enum WeightClass {
    /// Every edge carries the same weight.
    AllEqual,
    /// Edge `i` carries weight `i`.
    Ascending,
    /// Edges are tied in pairs: `0, 0, 1, 1, 2, 2`.
    PairedTies,
}

/// Strictly ascending weights.
const ASCENDING_WEIGHTS: [f32; 6] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];

/// Adjacent pairs of equal weights.
const PAIRED_WEIGHTS: [f32; 6] = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0];

impl WeightClass {
    /// Returns one weight per edge for the first `count` complete-graph edges.
    pub(super) fn weights(self, count: usize) -> Vec<f32> {
        assert!(count <= 6, "the Kani MST model supports at most six edges");
        let table = match self {
            Self::AllEqual => return vec![1.0; count],
            Self::Ascending => &ASCENDING_WEIGHTS,
            Self::PairedTies => &PAIRED_WEIGHTS,
        };
        table.get(..count).map_or_else(Vec::new, <[f32]>::to_vec)
    }
}

/// Returns the canonical edges of the complete graph on `node_count` nodes.
pub(super) fn complete_graph_pairs(node_count: usize) -> Vec<(usize, usize)> {
    assert!(
        node_count <= 4,
        "the Kani MST model supports at most four nodes",
    );
    let mut pairs = Vec::new();
    for source in 0..node_count {
        for target in (source + 1)..node_count {
            pairs.push((source, target));
        }
    }
    assert!(
        pairs.len() <= 6,
        "four nodes have at most six canonical edges",
    );
    pairs
}

/// Selects the pairs named by the low bits of `mask`, in canonical order.
pub(super) fn selected_pairs(pairs: &[(usize, usize)], mask: usize) -> Vec<(usize, usize)> {
    assert!(pairs.len() <= 6, "the model supports six edges");
    pairs
        .iter()
        .enumerate()
        .filter_map(|(index, &pair)| (mask & (1usize << index) != 0).then_some(pair))
        .collect()
}

/// Returns every weak ordering of `count` elements as contiguous ranks.
///
/// The result count is the ordered-Bell number: 1, 1, 3, 13, 75, 541, 4683
/// for `count` 0 through 6.
pub(super) fn weak_orderings(count: usize) -> Vec<Vec<usize>> {
    assert!(count <= 6, "the Kani MST model supports at most six edges");
    let mut orderings = Vec::new();
    let mut ranks = vec![0usize; count];
    collect_ranks(count, 0, &mut ranks, &mut orderings);
    orderings
}

/// Recursively fills `ranks` and keeps the contiguous surjective prefixes.
fn collect_ranks(count: usize, index: usize, ranks: &mut [usize], orderings: &mut Vec<Vec<usize>>) {
    if index == count {
        record_ordering(ranks, orderings);
        return;
    }
    for rank in 0..count {
        set_rank(ranks, index, rank);
        collect_ranks(count, index + 1, ranks, orderings);
    }
}

/// Records `ranks` when it is a contiguous weak ordering.
fn record_ordering(ranks: &[usize], orderings: &mut Vec<Vec<usize>>) {
    if ranks_are_contiguous(ranks) {
        orderings.push(ranks.to_vec());
    }
}

/// Writes one rank into its slot.
fn set_rank(ranks: &mut [usize], index: usize, rank: usize) {
    if let Some(slot) = ranks.get_mut(index) {
        *slot = rank;
    }
}

/// Reports whether every rank from zero through the maximum is present.
fn ranks_are_contiguous(ranks: &[usize]) -> bool {
    let Some(maximum) = ranks.iter().copied().max() else {
        return true;
    };
    (0..=maximum).all(|rank| ranks.contains(&rank))
}

/// Returns every permutation of `0..count`.
///
/// The result has `count!` entries, which is 720 at the six-edge bound.
pub(super) fn permutations(count: usize) -> Vec<Vec<usize>> {
    assert!(count <= 6, "the Kani MST model supports at most six edges");
    let mut items: Vec<usize> = (0..count).collect();
    let mut result = Vec::new();
    permute(&mut items, 0, &mut result);
    assert_eq!(
        result.len(),
        factorial(count),
        "permutation generation must be exhaustive",
    );
    result
}

/// Recursively swaps `items` into every order from `start` onwards.
fn permute(items: &mut [usize], start: usize, result: &mut Vec<Vec<usize>>) {
    if start == items.len() {
        result.push(items.to_vec());
        return;
    }
    for index in start..items.len() {
        items.swap(start, index);
        permute(items, start + 1, result);
        items.swap(start, index);
    }
}

/// Returns `count!` for the bounded permutation domain.
fn factorial(count: usize) -> usize {
    (1..=count).product()
}

/// Builds one candidate per selected pair, using `ranks` as weights.
pub(super) fn build_ranked_edges(
    selected: &[(usize, usize)],
    ranks: &[usize],
    mapping: RankMapping,
) -> Vec<CandidateEdge> {
    assert_eq!(
        selected.len(),
        ranks.len(),
        "every selected edge needs a rank",
    );
    assert!(
        selected.len() <= 6,
        "the Kani MST model supports at most six edges",
    );
    selected
        .iter()
        .zip(ranks)
        .enumerate()
        .map(|(sequence, (&(source, target), &rank))| {
            CandidateEdge::new(source, target, mapping.weight(rank), sequence_u64(sequence))
        })
        .collect()
}

/// Applies a six-bit orientation mask to the complete-graph pairs.
pub(super) fn oriented_edges(
    pairs: &[(usize, usize)],
    mask: usize,
    weights: &[f32],
) -> Vec<CandidateEdge> {
    assert!(pairs.len() <= 6, "the model supports six edges");
    assert_eq!(pairs.len(), weights.len(), "every pair needs a weight");
    pairs
        .iter()
        .zip(weights)
        .enumerate()
        .map(|(index, (&(source, target), &weight))| {
            let is_flipped = mask & (1usize << index) != 0;
            let (canonical_source, canonical_target) = if is_flipped {
                (target, source)
            } else {
                (source, target)
            };
            CandidateEdge::new(
                canonical_source,
                canonical_target,
                weight,
                sequence_u64(index),
            )
        })
        .collect()
}

/// Assigns the permuted sequence values to the complete-graph pairs.
pub(super) fn sequence_permuted_edges(
    pairs: &[(usize, usize)],
    weights: &[f32],
    permutation: &[usize],
) -> Vec<CandidateEdge> {
    assert_eq!(pairs.len(), weights.len(), "every pair needs a weight");
    assert_eq!(
        pairs.len(),
        permutation.len(),
        "every pair needs a permuted sequence",
    );
    pairs
        .iter()
        .zip(weights)
        .zip(permutation)
        .map(|((&(source, target), &weight), &sequence)| {
            CandidateEdge::new(source, target, weight, sequence_u64(sequence))
        })
        .collect()
}

/// Reorders `edges` by the indices in `permutation`.
pub(super) fn permute_edges(edges: &[CandidateEdge], permutation: &[usize]) -> Vec<CandidateEdge> {
    assert_eq!(
        edges.len(),
        permutation.len(),
        "a permutation must name every edge once",
    );
    let permuted: Vec<CandidateEdge> = permutation
        .iter()
        .filter_map(|&index| edges.get(index).copied())
        .collect();
    assert_eq!(
        permuted.len(),
        edges.len(),
        "every permutation index must be in range",
    );
    permuted
}

/// Converts a small index into a sequence number without a panic path.
pub(super) fn sequence_u64(index: usize) -> u64 {
    u64::try_from(index).unwrap_or(u64::MAX)
}
