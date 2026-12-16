//! Edge-case tests for the base-layer cut check and connectivity repair.
//!
//! These tests exercise the conservative cut-check budget, the Tarjan bridge
//! walk when the first candidate edge is a bridge, the defensive invariant
//! errors, and the non-convergence bound. They complement the outcome tests in
//! [`super::tests`].

use super::{
    BaseConnectivityRepair, BaseLayerRemovals, bridges, cut_check,
    link::{RepairConnection, RepairEndpoint, connect},
    tests::{
        BASE_LIMIT, MAX_CONNECTIONS, add_edge, add_raw_neighbour, assert_repaired, fixture,
        fixture_with, fixture_without_entry, level_zero, reachable_from, remove_edge,
    },
};
use crate::hnsw::error::HnswError;

/// Asserts that an error is the expected graph-invariant violation.
fn assert_invariant_contains(err: HnswError, needle: &str) {
    match err {
        HnswError::GraphInvariantViolation { message } => assert!(
            message.contains(needle),
            "message {message:?} should contain {needle:?}",
        ),
        other => panic!("expected GraphInvariantViolation, got {other:?}"),
    }
}

#[test]
fn bridge_search_skips_a_bridge_at_the_front_of_an_all_full_component() {
    // A lollipop: the tail 0-1-2 is connected to the triangle 2-3-4-2. The
    // first candidate edges are bridges, so the eviction must come from the
    // cycle.
    let mut graph = fixture_with(5, 1).expect("the fixture graph must build");
    for (left, right) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 2)] {
        add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
    }

    let endpoint = {
        let repair = BaseConnectivityRepair::new(&mut graph);
        repair
            .choose_endpoint(&[0, 1, 2, 3, 4], 1)
            .expect("the lollipop must have a non-bridge edge")
    };

    assert_eq!(endpoint.node, 2);
    assert_eq!(endpoint.evicted, Some(3));

    // Removing the chosen edge must leave the component connected.
    remove_edge(&mut graph, 2, 3, 0).expect("the fixture edge must update");
    assert_eq!(
        reachable_from(&graph, 0),
        vec![0, 1, 2, 3, 4],
        "evicting the chosen non-bridge edge must not split the component",
    );
}

#[test]
fn cut_check_treats_budget_exhaustion_as_suspicious() {
    // A 300-node chain whose last edge is removed leaves a 299-node reachable
    // side. The bounded search exhausts at 256 nodes before reaching the goal,
    // so it must defer to the full repair instead of reporting a non-cut.
    let mut graph = fixture_with(300, 2).expect("the fixture graph must build");
    for node in 0..299 {
        add_edge(&mut graph, node, node + 1, 0).expect("the fixture edge must update");
    }
    remove_edge(&mut graph, 298, 299, 0).expect("the fixture edge must update");
    let mut removals = BaseLayerRemovals::new();
    removals.record(298, 299);

    assert!(
        cut_check::removals_are_suspicious(&graph, &removals)
            .expect("the bounded cut check must inspect valid edges"),
        "a cut beyond the node budget must be treated as suspicious",
    );

    let changed = BaseConnectivityRepair::new(&mut graph)
        .restore(&removals, MAX_CONNECTIONS, false)
        .expect("the full repair must reconnect the split");
    assert!(!changed.is_empty(), "the repair must add a level-0 edge");
    assert_repaired(&graph, BASE_LIMIT);
    assert!(level_zero(&graph, 0).contains(&299));
}

#[test]
fn bridge_search_reports_an_unpopulated_edge_target() {
    let mut graph = fixture_with(3, 1).expect("the fixture graph must build");
    for (left, right) in [(0, 1), (1, 2), (2, 0)] {
        add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
    }
    add_raw_neighbour(&mut graph, 0, 9, 0).expect("the raw edge must attach");

    let err = bridges::first_non_bridge_edge(&graph, &[0, 1, 2])
        .expect_err("an edge outside the graph must fail bridge classification");

    assert_invariant_contains(err, "0->9");
}

#[test]
fn cut_check_reports_an_unpopulated_edge_target() {
    let mut graph = fixture_with(3, 1).expect("the fixture graph must build");
    for (left, right) in [(0, 1), (1, 2), (2, 0)] {
        add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
    }
    remove_edge(&mut graph, 0, 1, 0).expect("the fixture edge must update");
    add_raw_neighbour(&mut graph, 0, 9, 0).expect("the raw edge must attach");
    let mut removals = BaseLayerRemovals::new();
    removals.record(0, 1);

    let err = cut_check::removals_are_suspicious(&graph, &removals)
        .expect_err("the cut search must reject an edge outside the graph");

    assert_invariant_contains(err, "0->9");
}

#[test]
fn repair_reports_an_unpopulated_edge_during_component_scan() {
    let mut graph = fixture(6).expect("the fixture graph must build");
    for (left, right) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
    }
    add_raw_neighbour(&mut graph, 3, 9, 0).expect("the raw edge must attach");

    let err = BaseConnectivityRepair::new(&mut graph)
        .restore(&BaseLayerRemovals::new(), MAX_CONNECTIONS, true)
        .expect_err("an unreachable component with an invalid edge must fail repair");

    assert_invariant_contains(err, "3->9");
}

#[test]
fn repair_reports_non_convergence_at_the_node_bound() {
    let mut graph = fixture(6).expect("the fixture graph must build");
    for (left, right) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
    }

    let err = {
        let mut repair = BaseConnectivityRepair::new(&mut graph);
        repair
            .repair_components(0, BASE_LIMIT, 0)
            .expect_err("one pass cannot finish within a zero node bound")
    };

    assert_invariant_contains(err, "did not converge");
}

#[test]
fn repair_reports_a_missing_entry_point() {
    // Two attached nodes without `insert_first` leave the graph populated but
    // without an entry, exercising the defensive branch before the cut check.
    let mut graph = fixture_without_entry(2).expect("the fixture graph must build");

    let err = BaseConnectivityRepair::new(&mut graph)
        .restore(&BaseLayerRemovals::new(), MAX_CONNECTIONS, true)
        .expect_err("a populated graph without an entry must fail repair");

    assert_invariant_contains(err, "populated graph has no entry point");
}

#[test]
fn require_helpers_report_unpopulated_slots() {
    let mut graph = fixture(2).expect("the fixture graph must build");

    let node_err = {
        let repair = BaseConnectivityRepair::new(&mut graph);
        repair.require_node(9).expect_err("node 9 is not populated")
    };
    assert_invariant_contains(
        node_err,
        "node 9 is not populated during connectivity repair",
    );

    let edge_err = {
        let repair = BaseConnectivityRepair::new(&mut graph);
        repair
            .require_edge_target(0, 9)
            .expect_err("node 9 is not populated")
    };
    assert_invariant_contains(edge_err, "level-0 edge 0->9 names an unpopulated slot");
}

#[test]
fn connect_rejects_identical_endpoints() {
    let mut graph = fixture(3).expect("the fixture graph must build");
    let endpoint = RepairEndpoint {
        node: 1,
        evicted: None,
    };

    let err = connect(
        &mut graph,
        RepairConnection {
            endpoint,
            target: endpoint,
            limit: BASE_LIMIT,
        },
        &mut Vec::new(),
    )
    .expect_err("a repair edge must join two different components");

    assert_invariant_contains(err, "repair endpoints must belong to different components");
}

#[test]
fn connect_reports_when_neither_endpoint_can_make_room() {
    // Both lists are at the limit, and no eviction was selected, so the repair
    // edge cannot be stored without exceeding the degree bound.
    let mut graph = fixture_with(2, 1).expect("the fixture graph must build");
    add_edge(&mut graph, 0, 1, 0).expect("the fixture edge must update");

    let err = connect(
        &mut graph,
        RepairConnection {
            endpoint: RepairEndpoint {
                node: 0,
                evicted: None,
            },
            target: RepairEndpoint {
                node: 1,
                evicted: None,
            },
            limit: 1,
        },
        &mut Vec::new(),
    )
    .expect_err("a saturated pair cannot accept the repair edge");

    assert_invariant_contains(err, "could not make room for the repair edge");
}
