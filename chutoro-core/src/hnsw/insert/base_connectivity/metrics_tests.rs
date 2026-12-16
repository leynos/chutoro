//! Metrics tests for the commit-level base-layer connectivity repair.

use std::collections::BTreeMap;

use super::{
    BaseConnectivityRepair, BaseLayerRemovals,
    tests::{
        MAX_CONNECTIONS, add_edge, add_raw_neighbour, fixture, fixture_without_entry, remove_edge,
    },
};
use metrics_util::debugging::{DebugValue, DebuggingRecorder, Snapshotter};

const REPAIRS_TOTAL: &str = "chutoro.hnsw.base_connectivity.repairs_total";
const LINKS_TOTAL: &str = "chutoro.hnsw.base_connectivity.links_total";
const EVICTIONS_TOTAL: &str = "chutoro.hnsw.base_connectivity.evictions_total";

/// One counter reading keyed by metric name and optional `outcome` label.
type CounterReadings = BTreeMap<(String, Option<String>), u64>;

/// Reads every counter once.
///
/// `DebuggingRecorder`'s snapshot resets each counter to zero, so a test must
/// collect all the values it needs from one snapshot rather than querying the
/// same recorder again.
fn read_counters(snapshotter: &Snapshotter) -> CounterReadings {
    snapshotter
        .snapshot()
        .into_hashmap()
        .into_iter()
        .filter_map(|(key, (_, _, value))| {
            let DebugValue::Counter(count) = value else {
                return None;
            };
            let outcome = key
                .key()
                .labels()
                .find(|label| label.key() == "outcome")
                .map(|label| label.value().to_owned());
            Some(((key.key().name().to_owned(), outcome), count))
        })
        .collect()
}

/// Looks up a counter with no `outcome` label.
fn plain(readings: &CounterReadings, name: &str) -> Option<u64> {
    readings.get(&(name.to_owned(), None)).copied()
}

/// Looks up a counter carrying an `outcome` label.
fn by_outcome(readings: &CounterReadings, name: &str, outcome: &str) -> Option<u64> {
    readings
        .get(&(name.to_owned(), Some(outcome.to_owned())))
        .copied()
}

#[test]
fn cut_check_clear_records_its_outcome() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();

    ::metrics::with_local_recorder(&recorder, || {
        let mut graph = fixture(3).expect("the fixture graph must build");
        for (left, right) in [(0, 1), (1, 2), (2, 0)] {
            add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
        }
        remove_edge(&mut graph, 0, 1, 0).expect("the fixture edge must update");
        let mut removals = BaseLayerRemovals::new();
        removals.record(0, 1);

        let changed = BaseConnectivityRepair::new(&mut graph)
            .restore(&removals, MAX_CONNECTIONS, false)
            .expect("a non-cut removal must pass the bounded check");
        assert_eq!(changed, Vec::<usize>::new());
    });

    let readings = read_counters(&snapshotter);

    assert_eq!(
        by_outcome(&readings, REPAIRS_TOTAL, "cut_check_clear"),
        Some(1),
        "the bounded cut check must record that it cleared the removal",
    );
    assert_eq!(plain(&readings, LINKS_TOTAL), None);
    assert_eq!(plain(&readings, EVICTIONS_TOTAL), None);
}

#[test]
fn full_scan_records_links_and_evictions() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();

    ::metrics::with_local_recorder(&recorder, || {
        let mut graph = fixture(7).expect("the fixture graph must build");
        add_edge(&mut graph, 0, 1, 0).expect("the fixture edge must update");
        for left in 2..7 {
            for right in (left + 1)..7 {
                add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
            }
        }

        let changed = BaseConnectivityRepair::new(&mut graph)
            .restore(&BaseLayerRemovals::new(), MAX_CONNECTIONS, true)
            .expect("the forced repair must connect the full component");
        assert_ne!(changed, Vec::<usize>::new());
    });

    let readings = read_counters(&snapshotter);

    assert_eq!(by_outcome(&readings, REPAIRS_TOTAL, "full_scan"), Some(1));
    assert_eq!(plain(&readings, LINKS_TOTAL), Some(1));
    assert_eq!(plain(&readings, EVICTIONS_TOTAL), Some(1));
}

#[test]
fn failed_repair_records_failed_outcome() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();

    ::metrics::with_local_recorder(&recorder, || {
        let mut graph = fixture(6).expect("the fixture graph must build");
        for (left, right) in [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            add_edge(&mut graph, left, right, 0).expect("the fixture edge must update");
        }
        add_raw_neighbour(&mut graph, 3, 9, 0).expect("the raw edge must attach");

        BaseConnectivityRepair::new(&mut graph)
            .restore(&BaseLayerRemovals::new(), MAX_CONNECTIONS, true)
            .expect_err("an invalid edge in the unreachable component must fail repair");
    });

    let readings = read_counters(&snapshotter);

    assert_eq!(
        by_outcome(&readings, REPAIRS_TOTAL, "failed"),
        Some(1),
        "a failed repair must be counted with its outcome",
    );
}

#[test]
fn missing_entry_records_failed_outcome() {
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();

    ::metrics::with_local_recorder(&recorder, || {
        // Attached nodes without `insert_first` leave the graph without an
        // entry, so the repair fails before its cut check runs.
        let mut graph = fixture_without_entry(2).expect("the fixture graph must build");

        BaseConnectivityRepair::new(&mut graph)
            .restore(&BaseLayerRemovals::new(), MAX_CONNECTIONS, true)
            .expect_err("a populated graph without an entry must fail repair");
    });

    let readings = read_counters(&snapshotter);

    assert_eq!(
        by_outcome(&readings, REPAIRS_TOTAL, "failed"),
        Some(1),
        "the missing-entry failure must be counted with its outcome",
    );
}
