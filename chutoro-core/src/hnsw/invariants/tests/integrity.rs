//! Single-defect and accepted fixtures over a reciprocal base edge.
//!
//! Each rejected graph has exactly one defect, which the sibling `integrity`
//! checks must diagnose. The fixtures write the defect and the expected
//! violation by hand, and require both `check_all` and `collect_all` to report
//! that violation alone. The accepted graph pins the tie rule: any node at the
//! highest level may be the entry point.

use super::*;
use crate::hnsw::invariants::LayerConsistencyDetail;
use HnswInvariantViolation as Violation;

#[rstest]
#[case::loop_edge(Some(0), 0, Violation::SelfLoop { node: 0, layer: 0 })]
#[case::duplicate(Some(1), 0, Violation::DuplicateNeighbour { node: 0, target: 1, layer: 0 })]
#[case::lower_entry(None, 1, Violation::NonMaximalEntry { level: 0, maximum: 1 })]
fn diagnoses_corrupt_graph(
    #[case] extra: Option<usize>,
    #[case] level: usize,
    #[case] expected: Violation,
) {
    let params = HnswParams::new(2, 4).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 2).expect("capacity");
    index
        .write_graph(|graph| {
            graph.insert_first(NodeContext {
                node: 0,
                level: 0,
                sequence: 0,
            })?;
            graph.attach_node(NodeContext {
                node: 1,
                level,
                sequence: 1,
            })?;
            add_edge_if_missing(graph, 0, 1, 0);
            add_edge_if_missing(graph, 1, 0, 0);
            if let Some(list) = graph.node_mut(0).and_then(|n| n.neighbours_mut(0)) {
                list.extend(extra);
            }
            Ok(())
        })
        .expect("fixture");
    assert_eq!(index.invariants().check_all(), Err(expected.clone()));
    assert_eq!(index.invariants().collect_all(), [expected]);
}

/// The checks cover every node, every layer and every earlier list entry.
///
/// Three nodes are fully linked on two layers. The extra entry follows two valid
/// neighbours, so a repeat need not be adjacent to the entry that it repeats.
#[rstest]
#[case::separated_repeat(0, 0, 1, Violation::DuplicateNeighbour { node: 0, target: 1, layer: 0 })]
#[case::upper_layer_repeat(1, 1, 0, Violation::DuplicateNeighbour { node: 1, target: 0, layer: 1 })]
#[case::upper_layer_loop(0, 1, 0, Violation::SelfLoop { node: 0, layer: 1 })]
#[case::last_node_loop(2, 0, 2, Violation::SelfLoop { node: 2, layer: 0 })]
fn diagnoses_a_defect_in_any_list(
    #[case] node: usize,
    #[case] layer: usize,
    #[case] extra: usize,
    #[case] expected: Violation,
) {
    let params = HnswParams::new(4, 8).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 3).expect("capacity");
    index
        .write_graph(|graph| {
            let context = |id| NodeContext {
                node: id,
                level: 1,
                sequence: id as u64,
            };
            graph.insert_first(context(0))?;
            graph.attach_node(context(1))?;
            graph.attach_node(context(2))?;
            for level in 0..=1 {
                for (origin, target) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)] {
                    add_edge_if_missing(graph, origin, target, level);
                }
            }
            if let Some(list) = graph.node_mut(node).and_then(|n| n.neighbours_mut(layer)) {
                list.push(extra);
            }
            Ok(())
        })
        .expect("fixture");
    assert_eq!(index.invariants().check_all(), Err(expected.clone()));
    assert_eq!(index.invariants().collect_all(), [expected]);
}

/// Either node of a tie at the highest level is a valid entry.
#[test]
fn accepts_an_entry_tied_at_the_maximum_level() {
    let params = HnswParams::new(2, 4).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 2).expect("capacity");
    index
        .write_graph(|graph| {
            graph.insert_first(NodeContext {
                node: 0,
                level: 1,
                sequence: 0,
            })?;
            graph.attach_node(NodeContext {
                node: 1,
                level: 1,
                sequence: 1,
            })?;
            for level in 0..=1 {
                add_edge_if_missing(graph, 0, 1, level);
                add_edge_if_missing(graph, 1, 0, level);
            }
            Ok(())
        })
        .expect("fixture");
    assert_eq!(index.invariants().check_all(), Ok(()));
}

/// An entry naming an absent node is stale even when the graph is empty.
#[test]
fn rejects_a_stale_entry_in_an_empty_graph() {
    let params = HnswParams::new(2, 4).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 2).expect("capacity");
    index
        .write_graph(|graph| {
            graph.promote_entry(0, 1);
            Ok(())
        })
        .expect("fixture");
    assert_eq!(
        index.invariants().check(HnswInvariant::MaximalEntry),
        Err(Violation::LayerConsistency {
            origin: 0,
            target: 0,
            layer: 1,
            detail: LayerConsistencyDetail::MissingNode,
        })
    );
}

/// The entry check itself reports a populated graph that records no entry.
///
/// The reachability checks report this too, so `check_all` alone would hide the
/// loss of this branch.
#[test]
fn rejects_a_populated_graph_without_an_entry() {
    let params = HnswParams::new(2, 4).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 1).expect("capacity");
    index
        .write_graph(|graph| {
            graph.attach_node(NodeContext {
                node: 0,
                level: 0,
                sequence: 0,
            })
        })
        .expect("fixture");
    assert_eq!(
        index.invariants().check(HnswInvariant::MaximalEntry),
        Err(Violation::MissingEntryPoint)
    );
}

/// An empty graph that records no entry has nothing to validate.
#[test]
fn accepts_an_empty_graph_without_an_entry() {
    let params = HnswParams::new(2, 4).expect("valid bounds");
    let index = CpuHnsw::with_capacity(params, 2).expect("capacity");
    assert_eq!(
        index.invariants().check(HnswInvariant::MaximalEntry),
        Ok(())
    );
}
