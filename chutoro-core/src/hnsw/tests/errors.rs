//! Error handling tests covering invalid parameters and data source failures.

use std::sync::Arc;

use rstest::{fixture, rstest};

use crate::{
    ChutoroError, ChutoroErrorCode, DataSource, DataSourceError, DataSourceErrorCode,
    hnsw::{
        CpuHnsw, HnswError, HnswParams,
        distance_cache::{DistanceCache, DistanceCacheConfig},
        graph::{Graph, NodeContext, SearchContext},
        validate::validate_batch_distances,
    },
};

use crate::test_utils::NumericTestSource;

#[fixture]
fn default_cache() -> DistanceCache {
    DistanceCache::new(DistanceCacheConfig::default())
}

#[rstest]
fn non_finite_distance_is_reported() {
    #[derive(Clone)]
    struct NanSource;

    impl DataSource for NanSource {
        fn len(&self) -> usize {
            2
        }

        fn name(&self) -> &'static str {
            "nan"
        }

        fn distance(&self, _: usize, _: usize) -> Result<f32, DataSourceError> {
            Ok(f32::NAN)
        }
    }

    let params = HnswParams::new(1, 2).expect("params must be valid");
    let err = CpuHnsw::build(&NanSource, params).expect_err("build must fail on NaN");
    match err {
        HnswError::NonFiniteDistance { .. } => {}
        other => panic!("expected non-finite distance, got {other:?}"),
    }
}

/// Search paths that look up a node's insertion sequence.
#[derive(Clone, Copy, Debug)]
enum SequenceLookupPath {
    /// Greedy descent comparing the neighbours of the current node.
    GreedySearch,
    /// Best-first search seeding its queue from the entry node.
    LayerSearchEntry,
    /// Best-first search expanding a newly discovered neighbour.
    LayerExpansion,
}

/// Runs one search path over the graph, returning only its error outcome.
///
/// Both search entry points are exercised so each lookup site is pinned to
/// the diagnostic it emits.
fn run_sequence_lookup_path(
    path: SequenceLookupPath,
    graph: &Graph,
    source: &NumericTestSource,
    ctx: SearchContext,
) -> Result<(), HnswError> {
    let searcher = graph.searcher();
    match path {
        SequenceLookupPath::GreedySearch => {
            searcher.greedy_search_layer(None, source, ctx).map(|_| ())
        }
        SequenceLookupPath::LayerSearchEntry | SequenceLookupPath::LayerExpansion => searcher
            .search_layer(None, source, ctx.with_ef(3))
            .map(|_| ()),
    }
}

/// Reports an invariant error naming the node and caller when a search path
/// finds no insertion sequence for a node it needs.
///
/// Node 0 links to the missing node 1. The query and entry are chosen so that
/// each path reaches its lookup: greedy search only looks up a sequence for a
/// neighbour that is strictly closer than the entry, and the layer-search entry
/// lookup happens before any graph node is consulted.
#[rstest]
#[case::greedy_search(
    SequenceLookupPath::GreedySearch,
    2,
    0,
    "sequence missing for node 1 during greedy search"
)]
#[case::layer_search_entry(
    SequenceLookupPath::LayerSearchEntry,
    0,
    1,
    "sequence missing for node 1 during layer search"
)]
#[case::layer_expansion(
    SequenceLookupPath::LayerExpansion,
    0,
    0,
    "sequence missing for node 1 during layer expansion"
)]
fn reports_invariant_violation_when_search_node_missing(
    #[case] path: SequenceLookupPath,
    #[case] query: usize,
    #[case] entry: usize,
    #[case] expected_message: &str,
) {
    let source = NumericTestSource::new("dummy", vec![0.0, 1.0, 2.0]);
    let params = HnswParams::new(2, 4).expect("params must be valid");
    let mut graph = Graph::with_capacity(params, source.len());
    graph
        .insert_first(NodeContext {
            node: 0,
            level: 0,
            sequence: 0,
        })
        .expect("initial node must insert successfully");
    graph
        .node_mut(0)
        .expect("entry exists")
        .neighbours_mut(0)
        .expect("entry must expose level 0")
        .push(1);

    let ctx = SearchContext {
        query,
        entry,
        level: 0,
    };
    let err = run_sequence_lookup_path(path, &graph, &source, ctx)
        .expect_err("missing sequence must surface an invariant violation");

    match err {
        HnswError::GraphInvariantViolation { message } => {
            assert_eq!(message, expected_message);
        }
        other => panic!("expected invariant violation, got {other:?}"),
    }
}

#[rstest]
fn attach_node_rejects_excessive_levels() {
    let params = HnswParams::new(1, 4).expect("params must be valid");
    let mut graph = Graph::with_capacity(params.clone(), 2);
    let err = graph
        .attach_node(NodeContext {
            node: 0,
            level: params.max_level() + 1,
            sequence: 0,
        })
        .expect_err("excessive level must be rejected");
    assert!(matches!(err, HnswError::InvalidParameters { .. }));
}

#[rstest]
fn non_finite_batch_distance_is_reported(default_cache: DistanceCache) {
    #[derive(Clone, Copy)]
    struct BatchNan;

    impl DataSource for BatchNan {
        fn len(&self) -> usize {
            3
        }

        fn name(&self) -> &'static str {
            "batch-nan"
        }

        fn distance(&self, _: usize, _: usize) -> Result<f32, DataSourceError> {
            Ok(0.0)
        }

        fn batch_distances(
            &self,
            _: usize,
            candidates: &[usize],
        ) -> Result<Vec<f32>, DataSourceError> {
            Ok(vec![f32::NAN; candidates.len()])
        }
    }

    let err = validate_batch_distances(Some(&default_cache), &BatchNan, 0, &[1, 2])
        .expect_err("batch distance validation must reject NaNs");

    if let HnswError::NonFiniteDistance { left, right } = err {
        assert!(
            [0, 1, 2].contains(&left) && [0, 1, 2].contains(&right),
            "unexpected participants for non-finite edge: ({left}, {right})"
        );
    } else {
        panic!("expected non-finite distance, got {err:?}");
    }
}

#[rstest]
fn reports_partial_batch_results_from_source(default_cache: DistanceCache) {
    #[derive(Clone, Copy)]
    struct PartialBatch;

    impl DataSource for PartialBatch {
        fn len(&self) -> usize {
            4
        }

        fn name(&self) -> &'static str {
            "partial-batch"
        }

        fn distance(&self, _: usize, _: usize) -> Result<f32, DataSourceError> {
            Ok(0.0)
        }

        fn batch_distances(
            &self,
            _: usize,
            _candidates: &[usize],
        ) -> Result<Vec<f32>, DataSourceError> {
            Ok(vec![0.0])
        }
    }

    let err = validate_batch_distances(Some(&default_cache), &PartialBatch, 0, &[1, 2])
        .expect_err("partial batch results must be rejected");

    match err {
        HnswError::InvalidParameters { reason } => {
            assert!(
                reason.contains("pending candidates"),
                "reason should describe the mismatch: {reason}"
            );
        }
        other => panic!("expected invalid parameters error, got {other:?}"),
    }
}

#[rstest]
fn rejects_invalid_parameters(#[values(0, 3)] max_connections: usize) {
    if max_connections == 0 {
        let err = HnswParams::new(0, 4).expect_err("zero connections invalid");
        assert!(matches!(err, HnswError::InvalidParameters { .. }));
    } else {
        let err = HnswParams::new(max_connections, max_connections - 1)
            .expect_err("ef must exceed connections");
        assert!(matches!(err, HnswError::InvalidParameters { .. }));
    }
}

#[test]
fn with_capacity_rejects_zero_capacity() {
    let params = HnswParams::new(2, 4).expect("params must be valid");
    let err = CpuHnsw::with_capacity(params, 0).expect_err("capacity must be positive");
    assert!(matches!(err, HnswError::InvalidParameters { .. }));
}

/// Verifies a data-source failure keeps the outer variant and inner code.
#[test]
fn into_chutoro_error_preserves_data_source_failures() {
    let error = HnswError::DataSource(DataSourceError::EmptyData);
    let mapped = error.clone().into_chutoro_error(Arc::from("fixture"));

    assert_eq!(mapped.code(), ChutoroErrorCode::DataSourceFailure);
    assert_eq!(
        mapped.data_source_code(),
        Some(DataSourceErrorCode::EmptyData)
    );
    match &mapped {
        ChutoroError::DataSource {
            data_source,
            error: inner,
        } => {
            assert_eq!(&**data_source, "fixture");
            assert_eq!(inner, &DataSourceError::EmptyData);
        }
        other => panic!("expected DataSource, got {other:?}"),
    }
}

/// Verifies every non-data-source failure becomes a CPU HNSW failure with its
/// code and message forwarded.
#[rstest]
#[case(HnswError::EmptyBuild, "EMPTY_BUILD")]
#[case(
    HnswError::InvalidParameters {
        reason: String::from("ef must exceed max connections")
    },
    "INVALID_PARAMETERS"
)]
#[case(HnswError::DuplicateNode { node: 3 }, "DUPLICATE_NODE")]
#[case(HnswError::GraphEmpty, "GRAPH_EMPTY")]
#[case(
    HnswError::GraphInvariantViolation {
        message: String::from("missing sequence")
    },
    "GRAPH_INVARIANT_VIOLATION"
)]
#[case(
    HnswError::NonFiniteDistance { left: 0, right: 1 },
    "NON_FINITE_DISTANCE"
)]
#[case(
    HnswError::LockPoisoned {
        resource: "graph"
    },
    "LOCK_POISONED"
)]
fn into_chutoro_error_forwards_non_data_source_variants(
    #[case] error: HnswError,
    #[case] expected_code: &str,
) {
    let expected_message = error.to_string();
    let inner_code = error.code().as_str();
    let mapped = error.into_chutoro_error(Arc::from("fixture"));

    assert_eq!(mapped.code(), ChutoroErrorCode::CpuHnswFailure);
    match &mapped {
        ChutoroError::CpuHnswFailure { code, message } => {
            assert_eq!(&**code, expected_code);
            assert_eq!(&**code, inner_code);
            assert_eq!(&**message, expected_message.as_str());
        }
        other => panic!("expected CpuHnswFailure, got {other:?}"),
    }
}
