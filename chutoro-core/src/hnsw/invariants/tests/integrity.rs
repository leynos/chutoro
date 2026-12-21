//! Single-defect fixtures with an otherwise valid reciprocal base edge.

use super::*;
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
