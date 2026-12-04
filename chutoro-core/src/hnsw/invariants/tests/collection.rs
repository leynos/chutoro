//! Invariant tests for violation collection and logging.

use super::*;

pub(super) fn assert_collects_unreachable_nodes<F>(index: &CpuHnsw, collect: F, description: &str)
where
    F: FnOnce(&CpuHnsw) -> Vec<HnswInvariantViolation>,
{
    {
        let mut graph = index
            .graph
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = graph.entry() {
            clear_node(&mut graph, entry.node);
        }
    }
    let violations = collect(index);
    assert!(
        violations
            .iter()
            .any(|violation| matches!(violation, HnswInvariantViolation::UnreachableNode { .. })),
        "{description} should capture unreachable nodes"
    );
}

#[rstest]
fn collect_all_with_logging_captures_unreachable_nodes(
    #[from(valid_index)] index_res: Result<IndexAndSource, HnswError>,
) {
    let (index, _data) = index_res.expect("index should build");
    assert_collects_unreachable_nodes(
        &index,
        |hnsw| hnsw.invariants().collect_all_with_logging(),
        "collect_all_with_logging",
    );
}

#[rstest]
fn collect_many_with_logging_reports_degree_violation(
    #[from(valid_index)] index_res: Result<IndexAndSource, HnswError>,
) {
    let (index, _data) = index_res.expect("index should build");
    {
        let mut graph = index
            .graph
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(node) = graph.node_mut(0) {
            let neighbours = node.neighbours_mut(0).expect("node 0 must expose level 0");
            neighbours.clear();
            neighbours.extend(std::iter::repeat_n(1, 10));
        }
    }
    let violations = index
        .invariants()
        .collect_many_with_logging([HnswInvariant::DegreeBounds]);
    assert!(
        violations.iter().any(|violation| matches!(
            violation,
            HnswInvariantViolation::DegreeBounds { degree, .. } if *degree >= 9
        )),
        "degree bounds violation should be reported"
    );
}

fn clear_node(graph: &mut Graph, node_id: usize) {
    if let Some(node) = graph.node_mut(node_id) {
        let levels = node.level_count();
        for level in 0..levels {
            if let Some(neighbours) = node.neighbours_mut(level) {
                neighbours.clear();
            }
        }
    }
}

// ============================================================================
// No Self-Loops Invariant Tests
// ============================================================================

#[rstest]
#[case::single_node(1)]
#[case::two_nodes(2)]
#[case::four_nodes(4)]
fn no_self_loops_after_construction(#[case] node_count: usize) {
    let params = HnswParams::new(4, 8).expect("params");
    let mut graph = Graph::with_capacity(params, node_count);

    // Insert nodes
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert first");
    for id in 1..node_count {
        graph
            .attach_node(NodeContext {
                node: id,
                level: 0,
                sequence: id as u64,
            })
            .expect("attach node");
    }

    // Add edges between distinct nodes
    for origin in 0..node_count {
        for target in 0..node_count {
            if origin != target && target < node_count {
                graph
                    .node_mut(origin)
                    .expect("node")
                    .neighbours_mut(0)
                    .expect("node must expose level 0")
                    .push(target);
            }
        }
    }

    // Verify no self-loops exist
    for (node_id, node) in graph.nodes_iter() {
        for (_level, neighbour) in node.iter_neighbours() {
            assert_ne!(
                node_id, neighbour,
                "node {node_id} should not have itself as neighbour"
            );
        }
    }
}

#[test]
fn self_loop_is_detectable() {
    let params = HnswParams::new(4, 8).expect("params");
    let mut graph = Graph::with_capacity(params, 2);

    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert first");
    graph
        .attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })
        .expect("attach node");

    // Manually inject a self-loop (this is invalid)
    graph
        .node_mut(0)
        .expect("node")
        .neighbours_mut(0)
        .expect("node must expose level 0")
        .push(0);

    // Verify the self-loop exists
    let has_self_loop = graph
        .node(0)
        .is_some_and(|node| node.neighbours(0).contains(&0));
    assert!(has_self_loop, "self-loop should be present for detection");
}

// ============================================================================
// Neighbour List Uniqueness Tests
// ============================================================================

#[rstest]
#[case::empty_neighbours(vec![])]
#[case::single_neighbour(vec![1])]
#[case::multiple_unique_neighbours(vec![1, 2, 3])]
fn neighbour_list_is_unique(#[case] neighbours: Vec<usize>) {
    let params = HnswParams::new(4, 8).expect("params");
    let mut graph = Graph::with_capacity(params, 5);

    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert first");
    for id in 1..5usize {
        graph
            .attach_node(NodeContext {
                node: id,
                level: 0,
                sequence: id as u64,
            })
            .expect("attach node");
    }

    // Add unique neighbours
    for &neighbour in &neighbours {
        graph
            .node_mut(0)
            .expect("node")
            .neighbours_mut(0)
            .expect("node must expose level 0")
            .push(neighbour);
    }

    // Verify uniqueness
    let actual_neighbours = graph.node(0).expect("node").neighbours(0);
    let unique_count = {
        let mut sorted = actual_neighbours.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        sorted.len()
    };
    assert_eq!(
        unique_count,
        actual_neighbours.len(),
        "neighbour list should have no duplicates"
    );
}

#[test]
fn duplicate_neighbour_is_detectable() {
    let params = HnswParams::new(4, 8).expect("params");
    let mut graph = Graph::with_capacity(params, 3);

    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert first");
    graph
        .attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })
        .expect("attach node");
    graph
        .attach_node(NodeContext {
            node: 2,
            level: 0,
            sequence: 2,
        })
        .expect("attach node");

    // Manually inject a duplicate (this is invalid)
    let neighbours = graph
        .node_mut(0)
        .expect("node")
        .neighbours_mut(0)
        .expect("node must expose level 0");
    neighbours.push(1);
    neighbours.push(1); // Duplicate

    // Verify the duplicate exists
    let neighbour_list = graph.node(0).expect("node").neighbours(0);
    let count_of_1 = neighbour_list.iter().filter(|&&n| n == 1).count();
    assert_eq!(count_of_1, 2, "duplicate should be present for detection");
}

// ============================================================================
// Entry-Point Validity Tests
// ============================================================================

#[rstest]
#[case::single_node_level_0(vec![0], 0, 0)]
#[case::single_node_level_1(vec![1], 1, 0)]
#[case::two_nodes_same_level(vec![0, 0], 0, 0)]
#[case::two_nodes_same_level_one(vec![1, 1], 1, 0)]
#[case::two_nodes_different_levels(vec![0, 2], 2, 1)]
#[case::three_nodes_varying_levels(vec![1, 0, 2], 2, 2)]
#[case::three_nodes_tied_max_level(vec![2, 1, 2], 2, 0)]
fn entry_point_has_max_level(
    #[case] levels: Vec<usize>,
    #[case] expected_entry_level: usize,
    #[case] expected_entry_node: usize,
) {
    let max_level = *levels.iter().max().unwrap_or(&0);
    let first_level = levels
        .first()
        .copied()
        .expect("test cases require an initial level");
    let params = HnswParams::new(4, 8)
        .expect("params")
        .with_max_level(max_level.saturating_add(1));
    let mut graph = Graph::with_capacity(params, levels.len());

    // Insert first node
    graph
        .insert_first(NodeContext {
            node: 0,
            level: first_level,
            sequence: 0,
        })
        .expect("insert first");

    // Insert remaining nodes and promote entry if higher level
    for (id, &level) in levels.iter().enumerate().skip(1) {
        graph
            .attach_node(NodeContext {
                node: id,
                level,
                sequence: id as u64,
            })
            .expect("attach node");
        graph.promote_entry(id, level);
    }

    // Verify the whole entry: a same-level insertion must not displace the
    // incumbent, and a higher level must promote the node that owns it.
    let entry = graph.entry().expect("entry should exist");
    assert_eq!(
        entry.node, expected_entry_node,
        "entry point should name the first node at the maximum level",
    );
    assert_eq!(
        entry.level, expected_entry_level,
        "entry point should have the maximum level",
    );

    // Verify the entry node's level count exactly, so a wrong level write is
    // not hidden by a permissive lower bound.
    let entry_node = graph.node(entry.node).expect("entry node should exist");
    assert_eq!(
        entry_node.level_count(),
        entry.level + 1,
        "entry node should expose exactly entry.level + 1 levels",
    );
}

#[test]
fn empty_graph_has_no_entry_point() {
    let params = HnswParams::new(4, 8).expect("params");
    let graph = Graph::with_capacity(params, 4);
    assert!(
        graph.entry().is_none(),
        "empty graph should have no entry point"
    );
}
