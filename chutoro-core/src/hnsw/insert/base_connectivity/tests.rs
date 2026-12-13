//! Unit tests for level-0 cut detection and bounded repair.

use std::collections::VecDeque;

use super::{BaseConnectivityRepair, BaseLayerRemovals, cut_check};
use crate::hnsw::{
    graph::{Graph, NodeContext},
    params::HnswParams,
};

pub(super) const MAX_CONNECTIONS: usize = 2;
pub(super) const BASE_LIMIT: usize = 2 * MAX_CONNECTIONS;

pub(super) fn fixture(node_count: usize) -> Graph {
    fixture_with(node_count, MAX_CONNECTIONS)
}

/// Builds a populated graph whose entry point was never set.
///
/// Nodes are attached directly, bypassing `insert_first`, so the graph
/// exercises the defensive missing-entry branch of the repair.
pub(super) fn fixture_without_entry(node_count: usize) -> Graph {
    let params =
        HnswParams::new(MAX_CONNECTIONS, MAX_CONNECTIONS * 2).expect("parameters must be valid");
    let mut graph = Graph::with_capacity(params, node_count);
    for node in 0..node_count {
        graph
            .attach_node(NodeContext {
                node,
                level: 0,
                sequence: node as u64,
            })
            .expect("nodes must attach without an entry");
    }
    graph
}

pub(super) fn fixture_with(node_count: usize, max_connections: usize) -> Graph {
    let params =
        HnswParams::new(max_connections, max_connections * 2).expect("parameters must be valid");
    let mut graph = Graph::with_capacity(params, node_count);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 1,
            sequence: 0,
        })
        .expect("first node must insert");
    for node in 1..node_count {
        graph
            .attach_node(NodeContext {
                node,
                level: 1,
                sequence: node as u64,
            })
            .expect("remaining nodes must attach");
    }
    graph
}

/// One reciprocal edge change used by the repair fixtures.
struct EdgeUpdate {
    /// First endpoint.
    left: usize,
    /// Second endpoint.
    right: usize,
    /// Layer to update.
    level: usize,
    /// Whether to add (`true`) or remove (`false`) the edge.
    should_add: bool,
}

pub(super) fn add_edge(graph: &mut Graph, left: usize, right: usize, level: usize) {
    update_edge(
        graph,
        &EdgeUpdate {
            left,
            right,
            level,
            should_add: true,
        },
    );
}

pub(super) fn remove_edge(graph: &mut Graph, left: usize, right: usize, level: usize) {
    update_edge(
        graph,
        &EdgeUpdate {
            left,
            right,
            level,
            should_add: false,
        },
    );
}

fn update_edge(graph: &mut Graph, update: &EdgeUpdate) {
    for (origin, target) in [(update.left, update.right), (update.right, update.left)] {
        let neighbours = graph
            .node_mut(origin)
            .and_then(|node| node.neighbours_mut(update.level))
            .expect("node and level must exist");
        if update.should_add {
            if !neighbours.contains(&target) {
                neighbours.push(target);
            }
        } else {
            neighbours.retain(|candidate| *candidate != target);
        }
    }
}

/// Runs the forced full repair and returns the changed node identifiers.
pub(super) fn run_repair(graph: &mut Graph, max_connections: usize) -> Vec<usize> {
    BaseConnectivityRepair::new(graph)
        .restore(&BaseLayerRemovals::new(), max_connections, true)
        .expect("repair must succeed")
}

/// Asserts the shared post-repair topology invariants.
pub(super) fn assert_repaired(graph: &Graph, limit: usize) {
    assert_populated_are_reachable(graph, 0);
    assert_reciprocal(graph, 0);
    assert_within_base_limit(graph, limit);
}

pub(super) fn level_zero(graph: &Graph, node: usize) -> Vec<usize> {
    graph
        .node(node)
        .expect("node must exist")
        .neighbours(0)
        .to_vec()
}

pub(super) fn reachable_from(graph: &Graph, entry: usize) -> Vec<usize> {
    let mut seen = vec![false; graph.capacity()];
    let mut queue = VecDeque::from([entry]);
    mark_visited(&mut seen, entry);
    let mut reached = Vec::new();
    while let Some(current) = queue.pop_front() {
        reached.push(current);
        for &target in graph.node(current).expect("node must exist").neighbours(0) {
            if mark_visited(&mut seen, target) {
                queue.push_back(target);
            }
        }
    }
    reached.sort_unstable();
    reached
}

fn mark_visited(visited: &mut [bool], node: usize) -> bool {
    let Some(slot) = visited.get_mut(node) else {
        return false;
    };
    if *slot {
        return false;
    }
    *slot = true;
    true
}

pub(super) fn assert_populated_are_reachable(graph: &Graph, entry: usize) {
    let reached = reachable_from(graph, entry);
    let populated: Vec<usize> = graph.nodes_iter().map(|(node, _)| node).collect();
    assert_eq!(reached, populated, "every populated node must be reachable");
}

fn assert_reciprocal(graph: &Graph, level: usize) {
    for (origin, node) in graph.nodes_iter() {
        for &target in node.neighbours(level) {
            let target_node = graph.node(target).expect("edge target must exist");
            assert!(
                target_node.neighbours(level).contains(&origin),
                "edge {origin}->{target} at level {level} must be reciprocal",
            );
        }
    }
}

fn assert_within_base_limit(graph: &Graph, limit: usize) {
    for (node, data) in graph.nodes_iter() {
        assert!(
            data.neighbours(0).len() <= limit,
            "node {node} must respect the level-0 degree bound",
        );
    }
}

#[test]
fn removals_record_canonical_pairs_once() {
    let mut removals = BaseLayerRemovals::new();
    removals.record(2, 1);
    removals.record(1, 2);
    removals.record(3, 3);

    assert_eq!(removals.iter().collect::<Vec<_>>(), vec![(1, 2)]);
}

#[test]
fn repair_links_an_unreachable_path_without_eviction() {
    let mut graph = fixture(5);
    add_edge(&mut graph, 0, 1, 0);
    add_edge(&mut graph, 2, 3, 0);
    add_edge(&mut graph, 3, 4, 0);
    add_edge(&mut graph, 0, 1, 1);
    let upper_before = graph.node(0).expect("node 0").neighbours(1).to_vec();

    let changed = run_repair(&mut graph, MAX_CONNECTIONS);

    assert_ne!(
        changed,
        Vec::<usize>::new(),
        "repair must change a level-0 list"
    );
    assert_repaired(&graph, BASE_LIMIT);
    assert!(level_zero(&graph, 0).contains(&2));
    assert!(level_zero(&graph, 2).contains(&0));
    assert!(level_zero(&graph, 2).contains(&3));
    assert_eq!(
        graph.node(0).expect("node 0").neighbours(1),
        upper_before,
        "repair must not touch upper layers",
    );
}

#[test]
fn repair_evicts_a_non_bridge_edge_from_a_full_component() {
    let mut graph = fixture(7);
    add_edge(&mut graph, 0, 1, 0);
    for left in 2..7 {
        for right in (left + 1)..7 {
            add_edge(&mut graph, left, right, 0);
        }
    }

    let changed = run_repair(&mut graph, MAX_CONNECTIONS);

    assert_ne!(
        changed,
        Vec::<usize>::new(),
        "repair must change a level-0 list"
    );
    assert_repaired(&graph, BASE_LIMIT);
    // The five-node component was complete before repair. One non-bridge edge
    // is evicted to make room, leaving nine reciprocal internal edges. Counting
    // only `target > node` visits each undirected edge once.
    let mut internal = 0;
    for node in 2..7 {
        internal += level_zero(&graph, node)
            .into_iter()
            .filter(|target| (2..7).contains(target) && *target > node)
            .count();
    }
    assert_eq!(internal, 9);
    assert!(level_zero(&graph, 0).contains(&2));
    assert!(!level_zero(&graph, 2).contains(&3));
    assert!(!level_zero(&graph, 3).contains(&2));
}

#[test]
fn repair_joins_two_saturated_base_cycles() {
    let mut graph = fixture_with(6, 1);
    for (left, right) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        add_edge(&mut graph, left, right, 0);
    }

    run_repair(&mut graph, 1);

    assert_repaired(&graph, 2);
    assert_eq!(level_zero(&graph, 0).len(), 2);
    assert!(level_zero(&graph, 0).contains(&3));
    assert!(level_zero(&graph, 3).contains(&0));
}

#[test]
fn a_removed_bridge_triggers_repair() {
    let mut graph = fixture(6);
    for (left, right) in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)] {
        add_edge(&mut graph, left, right, 0);
    }
    remove_edge(&mut graph, 2, 3, 0);
    let mut removals = BaseLayerRemovals::new();
    removals.record(2, 3);

    {
        let mut repair = BaseConnectivityRepair::new(&mut graph);
        repair
            .restore(&removals, MAX_CONNECTIONS, false)
            .expect("repair must succeed")
    };

    assert_repaired(&graph, BASE_LIMIT);
    assert!(
        level_zero(&graph, 0).contains(&3),
        "the split component should be linked to the entry",
    );
    assert!(level_zero(&graph, 3).contains(&0));
}

#[test]
fn a_removed_non_bridge_edge_does_not_trigger_repair() {
    let mut graph = fixture(3);
    add_edge(&mut graph, 0, 1, 0);
    add_edge(&mut graph, 1, 2, 0);
    add_edge(&mut graph, 2, 0, 0);
    remove_edge(&mut graph, 0, 1, 0);
    let mut removals = BaseLayerRemovals::new();
    removals.record(0, 1);
    assert!(
        !cut_check::removals_are_suspicious(&graph, &removals)
            .expect("the cut check must inspect valid edges"),
        "a removed non-bridge edge must clear the bounded cut check",
    );
    let before: Vec<Vec<usize>> = (0..3).map(|node| level_zero(&graph, node)).collect();

    let changed = {
        let mut repair = BaseConnectivityRepair::new(&mut graph);
        repair
            .restore(&removals, MAX_CONNECTIONS, false)
            .expect("cut check must succeed")
    };

    assert!(changed.is_empty(), "no repairable cut was found");
    let after: Vec<Vec<usize>> = (0..3).map(|node| level_zero(&graph, node)).collect();
    assert_eq!(before, after, "a non-cut removal must not change the graph");
    assert!(!level_zero(&graph, 0).contains(&1));
    assert_populated_are_reachable(&graph, 0);
}

#[test]
fn repair_uses_a_spare_reachable_node_when_the_entry_is_full() {
    let mut graph = fixture(7);
    for target in 1..=4 {
        add_edge(&mut graph, 0, target, 0);
    }
    add_edge(&mut graph, 5, 6, 0);

    run_repair(&mut graph, MAX_CONNECTIONS);

    assert_repaired(&graph, BASE_LIMIT);
    assert_eq!(level_zero(&graph, 0).len(), BASE_LIMIT);
    assert!(level_zero(&graph, 1).contains(&5));
    assert!(level_zero(&graph, 5).contains(&1));
}

/// Appends a level-0 neighbour without creating or validating its target.
pub(super) fn add_raw_neighbour(graph: &mut Graph, origin: usize, target: usize, level: usize) {
    graph
        .node_mut(origin)
        .and_then(|node| node.neighbours_mut(level))
        .expect("origin and level must exist")
        .push(target);
}
