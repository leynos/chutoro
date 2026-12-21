//! Independent connectivity oracle for the canonical, four-node Kani inputs.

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
}
