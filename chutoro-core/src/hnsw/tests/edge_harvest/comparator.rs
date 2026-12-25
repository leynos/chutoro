//! Comparator and extraction fixtures for the edge-harvest ordering contract.
//!
//! These cases complement the Kani checks with named bit-pattern regressions.

use super::*;

#[test]
fn harvest_orders_by_sequence_before_distance() {
    let earlier_farther = CandidateEdge::new(0, 1, 9.0, 1);
    let later_nearer = CandidateEdge::new(0, 1, 1.0, 2);

    let harvest = EdgeHarvest::from_unsorted(vec![later_nearer, earlier_farther]);

    assert_eq!(
        harvest.as_slice(),
        &[earlier_farther, later_nearer],
        "sequence must take priority over the distance order",
    );
    assert!(
        earlier_farther.harvest_order(&later_nearer).is_lt(),
        "the shared harvest comparator must agree with the sort",
    );
}

#[test]
fn extract_candidate_edges_copies_every_distance_in_plan_order() {
    let plan = build_insertion_plan(vec![vec![(3, 0.5), (1, 0.25)], vec![(3, 0.75), (2, 0.125)]]);

    let edges = extract_candidate_edges(7, 42, &plan);

    let expected = [
        CandidateEdge::new(7, 3, 0.5, 42),
        CandidateEdge::new(7, 1, 0.25, 42),
        CandidateEdge::new(7, 3, 0.75, 42),
        CandidateEdge::new(7, 2, 0.125, 42),
    ];
    assert_eq!(
        edges.as_slice(),
        &expected,
        "extraction must preserve layer order, targets, and every distance",
    );
    assert_eq!(
        edges
            .iter()
            .map(|edge| edge.distance().to_bits())
            .collect::<Vec<_>>(),
        vec![
            0.5_f32.to_bits(),
            0.25_f32.to_bits(),
            0.75_f32.to_bits(),
            0.125_f32.to_bits(),
        ],
        "every copied distance must match the planned bit pattern",
    );
}

#[test]
fn candidate_edge_equality_matches_total_order() {
    let negative_zero = CandidateEdge::new(0, 1, -0.0, 0);
    let positive_zero = CandidateEdge::new(0, 1, 0.0, 0);

    assert_eq!(
        negative_zero.distance().to_bits(),
        (-0.0_f32).to_bits(),
        "the fixture must retain the negative-zero bit pattern",
    );
    assert_eq!(
        positive_zero.distance().to_bits(),
        0.0_f32.to_bits(),
        "the fixture must retain the positive-zero bit pattern",
    );
    assert!(
        negative_zero < positive_zero,
        "Ord must order -0.0 before +0.0 through total_cmp",
    );
    assert_ne!(
        negative_zero, positive_zero,
        "equality must distinguish signed zeros",
    );

    let low_nan = CandidateEdge::new(0, 1, f32::from_bits(0x7fc0_0001), 0);
    let high_nan = CandidateEdge::new(0, 1, f32::from_bits(0x7fc0_0002), 0);

    assert_eq!(low_nan.distance().to_bits(), 0x7fc0_0001);
    assert_eq!(high_nan.distance().to_bits(), 0x7fc0_0002);
    assert!(
        low_nan < high_nan,
        "total_cmp must distinguish NaN payloads by bit pattern",
    );
    assert_ne!(low_nan, high_nan, "equality must distinguish NaN payloads");
}

#[test]
fn extraction_preserves_each_non_self_occurrence_by_bits() {
    let nan = f32::from_bits(0x7fc0_0023);
    let input = vec![
        vec![(7, 3.0), (1, -0.0), (1, nan)],
        vec![],
        vec![(1, nan), (7, 0.0), (2, 4.5)],
    ];
    let expected = input
        .iter()
        .flatten()
        .filter(|(id, _)| *id != 7)
        .map(|(id, d)| (7, *id, d.to_bits(), 42))
        .collect::<Vec<_>>();
    let edges = extract_candidate_edges(7, 42, &build_insertion_plan(input));
    let actual = edges
        .iter()
        .map(|edge| {
            (
                edge.source(),
                edge.target(),
                edge.distance().to_bits(),
                edge.sequence(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    let [first, second, third, last] = actual.as_slice() else {
        panic!("expected four non-self occurrences");
    };
    assert_ne!([*first, *second, *last].as_slice(), expected);
    assert_ne!([*first, *second, *last, *last].as_slice(), expected);
    assert_ne!(
        [(7, 2, first.2, 42), *second, *third, *last].as_slice(),
        expected
    );
    assert_ne!([(7, 1, 0, 42), *second, *third, *last].as_slice(), expected);
}
