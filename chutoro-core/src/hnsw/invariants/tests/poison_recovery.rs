//! Regression coverage for poison recovery in diagnostic invariant reads.
//!
//! Normal graph access reports [`HnswError::LockPoisoned`]. The invariant
//! checker is different: it only reads the graph, so a poisoned writer cannot
//! corrupt the pass and the check recovers, emitting an observable warning for
//! each recovered acquisition.

use std::panic::{AssertUnwindSafe, catch_unwind};

use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
use tracing::Level;
use tracing_subscriber::layer::SubscriberExt;

use super::valid_index;
use crate::hnsw::{CpuHnsw, error::HnswError};

/// The resource field shared by invariant poison-recovery warnings.
const RESOURCE: &str = "hnsw.invariants.graph";

/// The target every poison-recovery warning is emitted on.
const TARGET: &str = "chutoro::poison_recovery";

/// Poisons the index's graph write lock by panicking while it is held.
fn poison_graph(index: &CpuHnsw) {
    let poisoned = catch_unwind(AssertUnwindSafe(|| {
        let _guard = index
            .graph
            .write()
            .expect("fresh graph lock must be available");
        panic!("poison the graph lock for this test");
    }));
    assert!(poisoned.is_err(), "the poisoning panic must unwind");
    assert!(
        index.graph.is_poisoned(),
        "the fixture must actually poison the graph"
    );
}

/// Returns the number of invariant recovery warnings in `layer`.
fn recovery_warnings(layer: &RecordingLayer) -> usize {
    layer
        .events()
        .iter()
        .filter(|event| {
            event.level == Level::WARN
                && event.target == TARGET
                && event
                    .fields
                    .get("resource")
                    .is_some_and(|value| value == RESOURCE)
        })
        .count()
}

#[test]
fn invariants_poison_recovery_reads_a_poisoned_graph() {
    let (index, _data) = valid_index().expect("the fixture must build a valid index");
    poison_graph(&index);

    // The contrast the developer guide documents: ordinary graph access still
    // reports the poison rather than silently reading through it.
    assert!(
        matches!(
            index.inspect_graph(|_| ()),
            Err(HnswError::LockPoisoned { resource: "graph" })
        ),
        "ordinary graph access must report the poisoned lock"
    );

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    tracing::subscriber::with_default(subscriber, || {
        index
            .invariants()
            .check_all()
            .expect("diagnostic invariant reads must recover from the poison");
        index
            .invariants()
            .check_all()
            .expect("a second diagnostic pass must recover too");
    });

    assert_eq!(
        recovery_warnings(&layer),
        2,
        "each recovered diagnostic pass must emit its own warning; events: {:?}",
        layer.events()
    );
}

#[test]
fn invariants_poison_recovery_preserves_violation_results() {
    let (index, _data) = valid_index().expect("the fixture must build a valid index");
    index
        .write_graph(|graph| {
            graph
                .node_mut(0)
                .expect("the entry node must exist")
                .neighbours_mut(0)
                .expect("the entry must expose level 0")
                .push(99);
            Ok(())
        })
        .expect("the graph must accept the invalid reference before poisoning");

    let check_before = index.invariants().check_all();
    let collected_before = index.invariants().collect_all();
    assert!(
        check_before.is_err(),
        "the missing-node reference must violate an invariant"
    );
    assert!(
        !collected_before.is_empty(),
        "the checker must collect the violation"
    );

    poison_graph(&index);

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let (check_after, collected_after) = tracing::subscriber::with_default(subscriber, || {
        (
            index.invariants().check_all(),
            index.invariants().collect_all(),
        )
    });

    assert_eq!(
        check_after, check_before,
        "recovery must preserve the first violation"
    );
    assert_eq!(
        collected_after, collected_before,
        "recovery must preserve every collected violation"
    );
    assert_eq!(
        recovery_warnings(&layer),
        2,
        "both recovered passes must emit a warning; events: {:?}",
        layer.events()
    );
}
