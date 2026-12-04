//! Ordinary twins for the production entry-point transition.
//!
//! These cases mirror the bounded Kani harnesses in
//! `hnsw::kani_proofs::entry_transition`: each builds the same two-node graph,
//! drives the real `insert_first`, `apply`, and `commit` path, and asserts the
//! prepared flag, the whole entry point, and both node level counts. Kani
//! explores the production writes exhaustively for the concrete fixture; these
//! cases keep the same expectations in the fast test suite.

use rstest::rstest;

use crate::hnsw::types::EntryPoint;

use super::*;

/// Bounded neighbour fan-out used by every transition fixture.
const TRANSITION_MAX_CONNECTIONS: usize = 2;

/// Expected outcome of one entry-transition case.
#[derive(Clone, Copy, Debug)]
struct TransitionCase {
    /// Level assigned to the first node.
    entry_level: usize,
    /// Level assigned to the inserted node.
    new_level: usize,
    /// Whether `apply` should prepare a promotion.
    expected_flag: bool,
    /// Whole entry point expected after `commit`.
    expected_entry: EntryPoint,
    /// Exact level count expected for node 1.
    expected_new_node_levels: usize,
    /// Exact level count expected for node 0.
    expected_entry_node_levels: usize,
}

/// Returns the bounded transition parameters.
fn transition_params() -> HnswParams {
    HnswParams::new(TRANSITION_MAX_CONNECTIONS, 4)
        .expect("transition parameters must be valid")
        .with_max_level(1)
}

/// Runs one real insertion transition and returns its prepared flag and graph.
fn run_transition(entry_level: usize, new_level: usize) -> (bool, Graph) {
    let params = transition_params();
    let mut graph = Graph::with_capacity(params.clone(), 2);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: entry_level,
            sequence: 0,
        })
        .expect("insert first node must succeed");
    assert_eq!(
        graph.entry(),
        Some(EntryPoint {
            node: 0,
            level: entry_level,
        }),
        "insert_first must write the whole entry point",
    );

    let plan = InsertionPlan {
        layers: vec![LayerPlan {
            level: 0,
            neighbours: vec![Neighbour {
                id: 0,
                distance: 0.0,
            }],
        }],
    };
    let (prepared, trim_jobs) = {
        let mut executor = InsertionExecutor::new(&mut graph);
        executor
            .apply(
                NodeContext {
                    node: 1,
                    level: new_level,
                    sequence: 1,
                },
                ApplyContext {
                    params: &params,
                    plan,
                },
            )
            .expect("apply must succeed")
    };
    assert!(
        trim_jobs.is_empty(),
        "the bounded transition must not produce trim jobs",
    );
    let prepared_flag = prepared.promote_entry;

    let mut executor = InsertionExecutor::new(&mut graph);
    executor
        .commit(prepared, Vec::new())
        .expect("commit must succeed");
    (prepared_flag, graph)
}

/// Asserts the base-layer reciprocal link retained by every transition case.
fn assert_base_link(graph: &Graph) {
    assert!(
        graph
            .node(0)
            .expect("node 0 must exist")
            .neighbours(0)
            .contains(&1),
        "node 0 must remain attached to node 1",
    );
    assert!(
        graph
            .node(1)
            .expect("node 1 must exist")
            .neighbours(0)
            .contains(&0),
        "node 1 must link back to node 0",
    );
}

#[rstest]
#[case::promotion(TransitionCase {
    entry_level: 0,
    new_level: 1,
    expected_flag: true,
    expected_entry: EntryPoint { node: 1, level: 1 },
    expected_new_node_levels: 2,
    expected_entry_node_levels: 1,
})]
#[case::level_one_tie(TransitionCase {
    entry_level: 1,
    new_level: 1,
    expected_flag: false,
    expected_entry: EntryPoint { node: 0, level: 1 },
    expected_new_node_levels: 2,
    expected_entry_node_levels: 2,
})]
#[case::level_zero_tie(TransitionCase {
    entry_level: 0,
    new_level: 0,
    expected_flag: false,
    expected_entry: EntryPoint { node: 0, level: 0 },
    expected_new_node_levels: 1,
    expected_entry_node_levels: 1,
})]
#[case::lower_level(TransitionCase {
    entry_level: 1,
    new_level: 0,
    expected_flag: false,
    expected_entry: EntryPoint { node: 0, level: 1 },
    expected_new_node_levels: 1,
    expected_entry_node_levels: 2,
})]
fn executor_entry_transition_matches_the_shared_rule(#[case] case: TransitionCase) {
    let (prepared_flag, graph) = run_transition(case.entry_level, case.new_level);

    assert_eq!(
        prepared_flag, case.expected_flag,
        "apply's prepared flag must follow the strict promotion rule",
    );
    assert_eq!(
        graph.entry(),
        Some(case.expected_entry),
        "commit must write or retain the whole entry point",
    );
    assert_eq!(
        graph.node(1).expect("node 1 must exist").level_count(),
        case.expected_new_node_levels,
        "the inserted node must expose exactly its assigned levels",
    );
    assert_eq!(
        graph.node(0).expect("node 0 must exist").level_count(),
        case.expected_entry_node_levels,
        "the first node must keep exactly its assigned levels",
    );
    assert_base_link(&graph);
}

#[test]
fn graph_promote_entry_tie_retains_the_whole_entry() {
    let params = transition_params();
    let mut graph = Graph::with_capacity(params, 2);
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("insert first node must succeed");
    graph
        .attach_node(NodeContext {
            node: 1,
            level: 0,
            sequence: 1,
        })
        .expect("attach node 1");

    assert!(
        !Graph::should_promote_entry(graph.entry(), 0),
        "the shared predicate must reject an equal level",
    );
    graph.promote_entry(1, 0);

    assert_eq!(
        graph.entry(),
        Some(EntryPoint { node: 0, level: 0 }),
        "a same-level promotion call must retain the whole entry point",
    );
}

#[rstest]
#[case::missing_entry_rejects_zero(None, 0, false)]
#[case::missing_entry_accepts_one(None, 1, true)]
#[case::tie_is_rejected(Some(EntryPoint { node: 0, level: 2 }), 2, false)]
#[case::higher_level_is_accepted(Some(EntryPoint { node: 0, level: 2 }), 3, true)]
fn shared_promotion_predicate_is_strict(
    #[case] current: Option<EntryPoint>,
    #[case] level: usize,
    #[case] expected: bool,
) {
    assert_eq!(Graph::should_promote_entry(current, level), expected);
}
