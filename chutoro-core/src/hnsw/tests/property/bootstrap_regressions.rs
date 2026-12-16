//! Deterministic regressions for bootstrap and minimum-width insertion.

use std::collections::BTreeSet;

use super::{
    fixtures::load_issue_269_fixture, mutation_property::derive_initial_population,
    support::DenseVectorSource, tests::assert_base_layer_reachability,
};
use crate::CpuHnsw;
use crate::DataSource;
use crate::hnsw::HnswParams;

/// Replays the exact issue #269 counterexample without any random draws.
///
/// The shrunk input uses a one-dimensional manifold in fifteen dimensions and a
/// neighbour budget of three. Those parameters made the bootstrap strand node 1
/// from the entry point after 19,000 random cases in the weekly lane. The test
/// inserts the recorded bootstrap population one node at a time and checks the
/// normative base-layer reachability after every step, so a regression names
/// the insertion that broke connectivity rather than only the final graph.
#[test]
fn bootstrap_manifold_fixture_remains_reachable() {
    let fixture = load_issue_269_fixture().expect("issue #269 fixture should parse");
    let params = fixture
        .params
        .to_seed()
        .build()
        .expect("issue #269 parameters should be valid");
    let source = DenseVectorSource::new("issue-269-manifold", fixture.vectors)
        .expect("issue #269 vectors should be consistent");
    let len = source.len();
    let initial_population = derive_initial_population(fixture.plan.initial_population_hint, len);
    assert_eq!(
        initial_population, 20,
        "the recorded fixture should bootstrap twenty of its forty nodes",
    );
    let index = CpuHnsw::with_capacity(params, len).expect("capacity must be valid");

    for node in 0..initial_population {
        index
            .insert(node, &source)
            .expect("bootstrap insertion must succeed");
        assert_base_layer_reachability(&index, node);
    }

    index
        .invariants()
        .check_all()
        .expect("bootstrap should satisfy every public invariant");
}

/// Exercises indexed-point discoverability independently of topology checks.
///
/// Query zero with an `ef` equal to the indexed count: the result must be the
/// exact set of indexed identifiers, including the node the old bootstrap
/// stranded. `CpuHnsw::search` can append the query itself, so this uses a
/// distinct query and a full search width rather than relying on the query
/// being added to its own result.
#[test]
fn bootstrap_manifold_fixture_is_discoverable() {
    let fixture = load_issue_269_fixture().expect("issue #269 fixture should parse");
    let params = fixture
        .params
        .to_seed()
        .build()
        .expect("issue #269 parameters should be valid");
    let source = DenseVectorSource::new("issue-269-manifold", fixture.vectors)
        .expect("issue #269 vectors should be consistent");
    let len = source.len();
    let initial_population = derive_initial_population(fixture.plan.initial_population_hint, len);
    let index = CpuHnsw::with_capacity(params, len).expect("capacity must be valid");
    for node in 0..initial_population {
        index
            .insert(node, &source)
            .expect("bootstrap insertion must succeed");
    }

    let ef = std::num::NonZeroUsize::new(initial_population).expect("ef must be non-zero");
    let neighbours = index
        .search(&source, 0, ef)
        .expect("search must succeed after bootstrap");
    let discovered: BTreeSet<usize> = neighbours.iter().map(|neighbour| neighbour.id).collect();
    let expected: BTreeSet<usize> = (0..initial_population).collect();
    assert_eq!(
        discovered, expected,
        "query 0 must discover exactly the indexed bootstrap nodes",
    );
    assert!(
        discovered.contains(&1),
        "the formerly stranded node must be discoverable",
    );
}

/// Covers the smallest supported construction width and level cap.
///
/// A singleton graph has no edge to make, so the second public insertion is the
/// first point at which the base-layer contract applies. With `M = 1`,
/// `ef_construction = 1` and `max_level = 0`, both nodes must still end up
/// reciprocally linked at level zero.
#[test]
fn singleton_then_insert_with_minimum_parameters_connects_base_layer() {
    let params = HnswParams::new(1, 1)
        .expect("minimum parameters must be valid")
        .with_max_level(0);
    let source = DenseVectorSource::new(
        "minimum-bootstrap",
        vec![vec![0.0_f32, 0.0], vec![1.0, 0.0]],
    )
    .expect("vectors must be consistent");
    let index = CpuHnsw::with_capacity(params, 2).expect("capacity must be valid");

    index
        .insert(0, &source)
        .expect("singleton insertion must succeed");
    index
        .insert(1, &source)
        .expect("second insertion must succeed");

    assert_base_layer_reachability(&index, 1);
    index
        .invariants()
        .check_all()
        .expect("minimum-width bootstrap should satisfy every public invariant");
}
