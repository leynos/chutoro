//! Independent connectivity and provenance oracle for the bounded MST proofs.
//!
//! Acyclicity and total weight alone accept a forest that omits a zero-weight
//! bridge. This oracle closes that gap for inputs of one to four nodes. It
//! compares the connectivity of the input and the forest by transitive closure
//! over bit rows, checks the reported component count, and matches each forest
//! edge to an input edge by endpoints, exact weight bits and sequence.
//!
//! The three-node and four-node harnesses in `kani_harness.rs` both assert it.
//! It shares no code with the union-find that Kruskal's algorithm uses, so a
//! defect there cannot hide itself. The module is compiled only for Kani and
//! for the unit tests below, which show that each check rejects a bad forest.

use super::{CandidateEdge, MstEdge};

/// Each bit row initially includes the vertex itself. Warshall closure uses
/// no parent links or decisions from the Kruskal implementation.
fn adjacency(edges: impl Iterator<Item = (usize, usize)>) -> Option<[u8; 4]> {
    let mut rows = [1, 2, 4, 8];
    for (a, b) in edges {
        if a >= 4 || b >= 4 {
            return None;
        }
        *rows.get_mut(a)? |= 1 << b;
        *rows.get_mut(b)? |= 1 << a;
    }
    Some(rows)
}

/// Expand the independent adjacency rows through every possible pivot.
fn closure(edges: impl Iterator<Item = (usize, usize)>) -> Option<[u8; 4]> {
    let mut rows = adjacency(edges)?;
    for pivot in 0..4 {
        let via = *rows.get(pivot)?;
        for row in &mut rows {
            if *row & (1 << pivot) != 0 {
                *row |= via;
            }
        }
    }
    Some(rows)
}

/// Compare all fields so equal-weight substitutions cannot pass as input edges.
fn belongs_to_input(edge: &MstEdge, input: &[CandidateEdge]) -> bool {
    input.iter().any(|candidate| {
        candidate.source() == edge.source()
            && candidate.target() == edge.target()
            && candidate.distance().to_bits() == edge.weight().to_bits()
            && candidate.sequence() == edge.sequence()
    })
}

/// Compare every vertex pair and count each component at its lowest vertex.
/// Both harnesses generate canonical in-range candidates or skipped loops.
pub(super) fn preserves_components(
    nodes: usize,
    input: &[CandidateEdge],
    output: &[MstEdge],
    reported: usize,
) -> bool {
    if !(1..=4).contains(&nodes) || !(1..=nodes).contains(&reported) {
        return false;
    }
    if !output.iter().all(|edge| belongs_to_input(edge, input)) {
        return false;
    }
    let Some(expected) = closure(input.iter().map(|e| (e.source(), e.target()))) else {
        return false;
    };
    let actual = closure(output.iter().map(|e| (e.source(), e.target())));
    let components = expected
        .iter()
        .take(nodes)
        .enumerate()
        .filter(|(i, row)| **row & ((1 << i) - 1) == 0)
        .count();
    actual == Some(expected) && reported == components
}

#[cfg(test)]
mod tests {
    //! Counterexamples that acyclicity and total weight alone cannot exclude.
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::valid(1, 2, 0.0, true)]
    #[case::lost_zero_bridge(0, 3, 0.0, false)]
    #[case::false_count(1, 1, 0.0, false)]
    #[case::changed_weight(1, 2, 1.0, false)]
    fn check_bridge(
        #[case] kept: usize,
        #[case] count: usize,
        #[case] weight: f32,
        #[case] valid: bool,
    ) {
        let input = [CandidateEdge::new(0, 1, 0.0, 0)];
        let output = [MstEdge {
            source: 0,
            target: 1,
            weight,
            sequence: 0,
        }];
        assert_eq!(
            preserves_components(
                3,
                &input,
                output.get(..kept).expect("bounded fixture"),
                count
            ),
            valid
        );
    }

    /// Build input edges of weight zero, numbered in order.
    fn input(ends: &[(usize, usize)]) -> Vec<CandidateEdge> {
        ends.iter()
            .zip(0..)
            .map(|(&(source, target), sequence)| CandidateEdge::new(source, target, 0.0, sequence))
            .collect()
    }

    /// Build a forest edge of weight zero.
    const fn kept(source: usize, target: usize, sequence: u64) -> MstEdge {
        MstEdge {
            source,
            target,
            weight: 0.0,
            sequence,
        }
    }

    /// The count is right for the input, so only connectivity can reject it.
    #[test]
    fn lost_edge_with_a_plausible_count_is_rejected() {
        assert!(!preserves_components(3, &input(&[(0, 1)]), &[], 2));
    }

    /// Each path joins its ends only through a pivot, so both need closure.
    #[rstest]
    #[case::triangle_reaches_its_third_edge(&[kept(0, 1, 0), kept(1, 2, 1)], true)]
    #[case::other_path_through_the_triangle(&[kept(0, 1, 0), kept(0, 2, 2)], true)]
    #[case::missing_link(&[kept(0, 1, 0)], false)]
    fn paths_match_the_connectivity_of_a_triangle(#[case] output: &[MstEdge], #[case] valid: bool) {
        let triangle = input(&[(0, 1), (1, 2), (0, 2)]);
        assert_eq!(preserves_components(3, &triangle, output, 1), valid);
    }

    /// Connectivity and count stay right, so only provenance can reject these.
    #[rstest]
    #[case::changed_sequence(kept(0, 1, 1))]
    #[case::absent_from_input(kept(0, 2, 0))]
    fn foreign_edges_are_rejected(#[case] replacement: MstEdge) {
        let path = input(&[(0, 1), (1, 2)]);
        let output = [replacement, kept(1, 2, 1)];
        assert!(!preserves_components(3, &path, &output, 1));
    }

    #[rstest]
    #[case::smallest(1, 1, true)]
    #[case::largest(4, 4, true)]
    #[case::no_nodes(0, 0, false)]
    #[case::too_many_nodes(5, 4, false)]
    #[case::no_components(3, 0, false)]
    #[case::more_components_than_nodes(3, 4, false)]
    fn edgeless_inputs_respect_the_bounds(
        #[case] nodes: usize,
        #[case] reported: usize,
        #[case] valid: bool,
    ) {
        assert_eq!(preserves_components(nodes, &[], &[], reported), valid);
    }
}
