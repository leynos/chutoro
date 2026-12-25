//! Executor regression for fallback retention during reciprocal reconciliation.

use super::*;

/// Builds the symmetric five-node cycle with a vacant insertion slot.
///
/// Clearing fixture touches isolates the queue assertions to the actual commit.
fn fallback_cycle() -> Result<Graph, HnswError> {
    let mut graph = setup_basic_graph(1, 4, 6)?;
    insert_entry_node(&mut graph, 0)?;
    for node in 1..5 {
        attach_test_node(&mut graph, node, 0, node as u64)?;
    }
    for (origin, targets) in [
        (0, [1, 4]),
        (1, [0, 2]),
        (2, [1, 3]),
        (3, [2, 4]),
        (4, [3, 0]),
    ] {
        for target in targets {
            add_edge_if_missing(&mut graph, origin, target, 0);
        }
    }
    let _ = graph.take_touched_nodes();
    Ok(graph)
}

/// Builds the insertion plan that fills both base-layer fallback owners.
fn two_owner_plan() -> InsertionPlan {
    InsertionPlan {
        layers: vec![LayerPlan {
            level: 0,
            neighbours: vec![
                Neighbour {
                    id: 2,
                    distance: 0.0,
                },
                Neighbour {
                    id: 3,
                    distance: 1.0,
                },
            ],
        }],
    }
}

/// States the adjacency each trim job must retain after reconciliation.
///
/// Returns an error rather than panicking when the executor trims an owner this
/// test did not plan for, so the test body owns the verdict.
fn trim_results(trim_jobs: Vec<TrimJob>) -> Result<Vec<TrimResult>, String> {
    trim_jobs
        .into_iter()
        .map(|job| {
            let neighbours = match job.node {
                2 => vec![1, 3],
                3 => vec![2, 4],
                other => return Err(format!("unexpected trim owner {other}")),
            };
            Ok(TrimResult {
                node: job.node,
                ctx: job.ctx,
                neighbours,
            })
        })
        .collect()
}

/// Stages the two-owner insertion against the fallback cycle.
fn prepare_two_owner_insertion(
    graph: &mut Graph,
    params: &HnswParams,
) -> Result<(PreparedInsertion, Vec<TrimJob>), HnswError> {
    let mut executor = InsertionExecutor::new(graph);
    executor.apply(
        NodeContext {
            node: 5,
            level: 0,
            sequence: 5,
        },
        ApplyContext {
            params,
            plan: two_owner_plan(),
        },
    )
}

/// Reports the first owner whose base-layer adjacency is not the expected one.
fn owner_adjacency_error(graph: &Graph) -> Result<(), String> {
    for (node, expected) in [
        (2, vec![5, 3]),
        (5, vec![2]),
        (0, vec![1, 4]),
        (4, vec![3, 0]),
    ] {
        let neighbours = graph
            .node(node)
            .ok_or_else(|| format!("cycle owner {node} must exist"))?
            .neighbours(0);
        if neighbours != expected {
            return Err(format!(
                "owner {node} must preserve fallback or unrelated adjacency, found \
                 {neighbours:?}"
            ));
        }
    }
    Ok(())
}

/// Reports the first mutated owner the commit failed to record as touched.
fn touched_owner_error(graph: &mut Graph) -> Result<(), String> {
    let touched = graph.take_touched_nodes();
    for pair in [(2, 0), (3, 0), (5, 0)] {
        if !touched.contains(&pair) {
            return Err(format!("commit must track mutated owner {pair:?}"));
        }
    }
    Ok(())
}

/// Preserves the workspace fallback's tail edge through another owner's update.
///
/// At base-layer capacity two, only one other planned owner can insert a reverse
/// edge into the selected fallback owner, so its newly appended edge survives.
#[test]
fn commit_retains_workspace_fallback_after_second_owner_reconciliation() {
    let params = HnswParams::new(1, 4).expect("params must be valid");
    let mut graph = fallback_cycle().expect("cycle graph must build");

    let (mut prepared, trim_jobs) =
        prepare_two_owner_insertion(&mut graph, &params).expect("apply the bounded two-owner plan");
    // Staging drains a HashMap; choose the valid order that writes the fallback
    // before the second owner exercises front eviction on that fallback list.
    prepared.updates.sort_by_key(|update| update.node);
    assert_eq!(trim_jobs.len(), 2, "both full owners must require trimming");

    let trims = trim_results(trim_jobs).expect("trim owners must be the planned pair");
    let mut executor = InsertionExecutor::new(&mut graph);
    executor
        .commit(prepared, trims)
        .expect("commit workspace fallback");

    assert_bidirectional_edge!(&graph, 2, 5, 0);
    owner_adjacency_error(&graph).expect("fallback retention");
    touched_owner_error(&mut graph).expect("mutation tracking");
}

/// Exercise both possible staging orders.
///
/// `commit` writes adjacency in `prepared.updates` order, so reversing the
/// sorted pair writes the fallback owner (node 2) last.
#[rstest]
#[case(false)]
#[case(true)]
fn valid_staging_preserves_owner_slots(#[case] reverse: bool) {
    let params = HnswParams::new(1, 4).expect("valid fan-out");
    let mut graph = fallback_cycle().expect("cycle");
    let (mut prepared, jobs) = prepare_two_owner_insertion(&mut graph, &params).expect("stage");
    prepared.updates.sort_by_key(|update| update.node);
    let owners = prepared
        .updates
        .iter()
        .map(|update| (update.node, update.ctx.level))
        .collect::<Vec<_>>();
    assert_eq!(owners, [(2, 0), (3, 0)]);
    if reverse {
        prepared.updates.reverse();
    }
    let trims = trim_results(jobs).expect("trim jobs");
    let before = graph.nodes_iter().count();
    InsertionExecutor::new(&mut graph)
        .commit(prepared, trims)
        .expect("valid commit");
    assert_eq!(graph.nodes_iter().count(), before + 1);
    assert_bidirectional_edge!(&graph, 2, 5, 0);
    for (id, level) in owners {
        assert!(
            graph
                .node(id)
                .is_some_and(|node| node.level_count() > level)
        );
    }
}

/// Builds a full entry owner whose neighbour 2, and owner 3's neighbour 4,
/// have no other base-layer link.
fn healer_graph() -> Result<Graph, HnswError> {
    let mut graph = setup_basic_graph(1, 4, 7)?;
    insert_entry_node(&mut graph, 0)?;
    for node in 1..6 {
        attach_test_node(&mut graph, node, 0, node as u64)?;
    }
    for (left, right) in [(0, 1), (0, 2), (1, 5), (5, 3), (3, 4)] {
        add_edge_if_missing(&mut graph, left, right, 0);
        add_edge_if_missing(&mut graph, right, left, 0);
    }
    Ok(graph)
}

/// Healing an isolated node evicts the tail of the entry's full list, which is
/// where the fallback sits. That strands the new node, so the healer relinks it.
/// Node 2 loses its only link, to the entry, so it can only end linked if commit
/// healed or repaired it.
#[rstest]
#[case(false)]
#[case(true)]
fn healing_the_fallback_owner_retains_the_new_node(#[case] reverse: bool) {
    let params = HnswParams::new(1, 4).expect("valid fan-out");
    let mut graph = healer_graph().expect("healer graph");
    let node = NodeContext {
        node: 6,
        level: 0,
        sequence: 6,
    };
    let neighbours = [0, 3].map(|id| Neighbour { id, distance: 0.0 }).to_vec();
    let plan = InsertionPlan {
        layers: vec![LayerPlan {
            level: 0,
            neighbours,
        }],
    };
    let (mut prepared, jobs) = InsertionExecutor::new(&mut graph)
        .apply(
            node,
            ApplyContext {
                params: &params,
                plan,
            },
        )
        .expect("stage");
    prepared.updates.sort_by_key(|update| update.node);
    if reverse {
        prepared.updates.reverse();
    }
    // Neither trimmed list keeps the new node, so the entry takes the fallback.
    let trims = jobs
        .iter()
        .map(|job| TrimResult {
            node: job.node,
            ctx: job.ctx,
            neighbours: if job.node == 0 { vec![1, 2] } else { vec![5] },
        })
        .collect();
    let before = graph.nodes_iter().count();

    InsertionExecutor::new(&mut graph)
        .commit(prepared, trims)
        .expect("valid commit");

    assert_eq!(graph.nodes_iter().count(), before + 1);
    let links = |id| graph.node(id).expect("a populated node").neighbours(0);
    assert_eq!(links(0), [1, 6], "the entry keeps the relinked new node");
    assert_eq!(links(6), [0]);
    assert!(!links(2).is_empty(), "node 2 must not stay isolated");
}

/// Builds a level-1 path 1-0-2-3, where nodes 0 and 2 are full at capacity two.
fn upper_layer_graph() -> Result<Graph, HnswError> {
    let mut graph = setup_basic_graph(2, 4, 5)?;
    graph.insert_first(NodeContext {
        node: 0,
        level: 1,
        sequence: 0,
    })?;
    for node in 1..4 {
        attach_test_node(&mut graph, node, 1, node as u64)?;
    }
    for (left, right) in [(1, 0), (0, 2), (2, 3)] {
        for level in 0..=1 {
            add_edge_if_missing(&mut graph, left, right, level);
            add_edge_if_missing(&mut graph, right, left, level);
        }
    }
    Ok(graph)
}

/// Trimming leaves the new node only at the front of owner 0's list, so no
/// fallback is selected. Owner 2 keeps its link to 0, which 0 dropped. When
/// owner 2 commits last, its reverse link evicts the new node from 0, and
/// filling the gap must link it again, at the tail.
#[rstest]
#[case::kept(false, [4, 1])]
#[case::evicted_then_filled(true, [1, 4])]
fn a_level_whose_only_link_is_evicted_is_filled(
    #[case] is_evicting_owner_last: bool,
    #[case] expected: [usize; 2],
) {
    let params = HnswParams::new(2, 4).expect("valid fan-out");
    let mut graph = upper_layer_graph().expect("upper-layer graph");
    let node = NodeContext {
        node: 4,
        level: 1,
        sequence: 4,
    };
    let layer = |level, ids: &[usize]| LayerPlan {
        level,
        neighbours: ids
            .iter()
            .map(|&id| Neighbour { id, distance: 0.0 })
            .collect(),
    };
    let plan = InsertionPlan {
        layers: vec![layer(0, &[0]), layer(1, &[0, 2])],
    };
    let (mut prepared, jobs) = InsertionExecutor::new(&mut graph)
        .apply(
            node,
            ApplyContext {
                params: &params,
                plan,
            },
        )
        .expect("stage");
    prepared.updates.sort_by_key(|update| update.node);
    if !is_evicting_owner_last {
        prepared.updates.reverse();
    }
    assert_eq!(jobs.len(), 2, "both upper-layer owners must need trimming");
    let trims = jobs
        .iter()
        .map(|job| TrimResult {
            node: job.node,
            ctx: job.ctx,
            neighbours: if job.node == 0 {
                vec![4, 1]
            } else {
                vec![0, 3]
            },
        })
        .collect();

    InsertionExecutor::new(&mut graph)
        .commit(prepared, trims)
        .expect("valid commit");

    let links = |id| graph.node(id).expect("a populated node").neighbours(1);
    assert_eq!(links(0), expected);
    assert_eq!(links(4), [0], "the new node keeps one mutual link");
}
