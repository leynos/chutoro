//! Regression coverage for bulk HNSW constructor telemetry.
//!
//! Every public constructor records an INFO span and completion event, plus a
//! latency histogram when the `metrics` feature is compiled. `build` and
//! `build_with_edges` nest a `with_capacity` span because their shared initial
//! setup allocates the index through that constructor.

use std::collections::HashMap;

#[cfg(feature = "metrics")]
use std::collections::HashSet;

use chutoro_test_support::tracing::{
    EventRecord, RecordingLayer, SpanRecord, pin_callsite_interest,
};
use tracing::Level;
use tracing_subscriber::layer::SubscriberExt;

use super::CpuHnsw;
use crate::{DataSource, DataSourceError, HnswError, HnswParams, MetricDescriptor};

/// Span name shared by every constructor operation.
const SPAN_NAME: &str = "hnsw.constructor";

/// Event message shared by every constructor operation.
const COMPLETION_MESSAGE: &str = "HNSW constructor completed";

/// Minimal in-memory source over evenly spaced scalars.
#[derive(Clone)]
struct Dummy(Vec<f32>);

/// Source that fails for every distinct pair after the self-distance check.
#[derive(Clone, Copy)]
struct FailingSource;

impl DataSource for Dummy {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn name(&self) -> &'static str {
        "constructor-telemetry"
    }

    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let left = self
            .0
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let right = self
            .0
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok(left.mul_add(1.0, std::ops::Neg::neg(*right)).abs())
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        MetricDescriptor::new("constructor-telemetry")
    }
}

impl DataSource for FailingSource {
    fn len(&self) -> usize {
        3
    }

    fn name(&self) -> &'static str {
        "constructor-failure"
    }

    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        if i == j {
            Ok(0.0)
        } else {
            Err(DataSourceError::OutOfBounds { index: i.max(j) })
        }
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        MetricDescriptor::new("constructor-failure")
    }
}

/// Returns a structured field as text.
fn field<'a>(fields: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    fields.get(name).map(String::as_str)
}

/// Returns the constructor span recorded for `operation`, if any.
fn constructor_span<'a>(spans: &'a [SpanRecord], operation: &str) -> Option<&'a SpanRecord> {
    spans
        .iter()
        .find(|span| span.name == SPAN_NAME && field(&span.fields, "operation") == Some(operation))
}

/// Returns the position of a constructor span in completion order.
fn span_position(spans: &[SpanRecord], operation: &str) -> Option<usize> {
    spans.iter().position(|span| {
        span.name == SPAN_NAME && field(&span.fields, "operation") == Some(operation)
    })
}

/// Returns the recorded duration of a constructor span, in seconds.
fn duration_seconds(span: &SpanRecord) -> Option<f64> {
    field(&span.fields, "duration_seconds").and_then(|value| value.parse().ok())
}

/// Returns whether an event is the completion event for `operation`.
fn is_completion_event(event: &EventRecord, operation: &str) -> bool {
    event.level == Level::INFO
        && field(&event.fields, "message") == Some(COMPLETION_MESSAGE)
        && field(&event.fields, "operation") == Some(operation)
}

/// Builds a small source and a parameter set for constructor tests.
fn source_and_params() -> (Dummy, HnswParams) {
    (
        Dummy(vec![0.0, 1.0, 2.0, 3.0]),
        HnswParams::new(2, 4).expect("parameters must be valid"),
    )
}

#[test]
fn constructor_telemetry_records_build_span_and_nested_capacity_span() {
    let (source, params) = source_and_params();
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let index = tracing::subscriber::with_default(subscriber, || CpuHnsw::build(&source, params))
        .expect("build must succeed");
    assert_eq!(index.len(), source.len());

    let spans = layer.spans();
    let build = constructor_span(&spans, "build").expect("the build span must be recorded");
    assert_eq!(field(&build.fields, "outcome"), Some("ok"));
    let duration = duration_seconds(build).expect("the build span must record seconds");
    assert!(
        duration.is_finite() && duration >= 0.0,
        "the build duration must be a finite, non-negative number of seconds"
    );

    let capacity = constructor_span(&spans, "with_capacity")
        .expect("the nested with_capacity span must be recorded");
    assert_eq!(field(&capacity.fields, "outcome"), Some("ok"));
    let capacity_position =
        span_position(&spans, "with_capacity").expect("the capacity span must have a position");
    let build_position =
        span_position(&spans, "build").expect("the build span must have a position");
    assert!(
        capacity_position < build_position,
        "the nested capacity span must close before the build span"
    );

    let events = layer.events();
    let completion = events
        .iter()
        .find(|event| is_completion_event(event, "build"))
        .expect("the build completion event must be recorded");
    assert_eq!(field(&completion.fields, "outcome"), Some("ok"));
    assert!(
        field(&completion.fields, "duration_seconds").is_some_and(|value| value
            .parse::<f64>()
            .is_ok_and(|seconds| { seconds.is_finite() && seconds >= 0.0 })),
        "the completion event must carry a finite, non-negative duration in seconds"
    );
}

#[test]
fn constructor_telemetry_records_early_error_outcome() {
    let empty = Dummy(Vec::new());
    let params = HnswParams::new(2, 4).expect("parameters must be valid");
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let result =
        tracing::subscriber::with_default(subscriber, || CpuHnsw::build(&empty, params.clone()));
    assert!(
        matches!(result, Err(HnswError::EmptyBuild)),
        "an empty source must be rejected before any graph work"
    );

    let spans = layer.spans();
    let build = constructor_span(&spans, "build").expect("the failed build span must be recorded");
    assert_eq!(field(&build.fields, "outcome"), Some("error"));
    assert!(
        duration_seconds(build).is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0),
        "an early error must still record a finite, non-negative duration"
    );
    assert!(
        constructor_span(&spans, "with_capacity").is_none(),
        "an empty build must fail before the nested capacity constructor runs"
    );

    let zero = tracing::subscriber::with_default(
        tracing_subscriber::registry().with(layer.clone()),
        || CpuHnsw::with_capacity(params, 0),
    );
    assert!(
        matches!(zero, Err(HnswError::InvalidParameters { .. })),
        "zero capacity must be rejected"
    );
    let capacity_spans = layer.spans();
    let capacity = constructor_span(&capacity_spans, "with_capacity")
        .expect("the rejected capacity call must record a span");
    assert_eq!(field(&capacity.fields, "outcome"), Some("error"));
}

#[test]
fn constructor_telemetry_records_empty_edge_build_error() {
    let empty = Dummy(Vec::new());
    let params = HnswParams::new(2, 4).expect("parameters must be valid");
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let result =
        tracing::subscriber::with_default(subscriber, || CpuHnsw::build_with_edges(&empty, params));
    assert!(
        matches!(result, Err(HnswError::EmptyBuild)),
        "an empty edge-harvesting build must be rejected"
    );

    let spans = layer.spans();
    let build = constructor_span(&spans, "build_with_edges")
        .expect("the failed edge-harvesting span must be recorded");
    assert_eq!(field(&build.fields, "outcome"), Some("error"));
    assert!(
        duration_seconds(build).is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0),
        "an empty edge-harvesting build must record a valid duration"
    );
    assert!(
        constructor_span(&spans, "with_capacity").is_none(),
        "an empty source must fail before capacity allocation"
    );
}

#[test]
fn constructor_telemetry_records_post_setup_source_error() {
    let params = HnswParams::new(2, 4).expect("parameters must be valid");
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let result =
        tracing::subscriber::with_default(subscriber, || CpuHnsw::build(&FailingSource, params));
    assert!(
        result.is_err(),
        "a source error during bulk insertion must fail the build"
    );

    let spans = layer.spans();
    let build = constructor_span(&spans, "build").expect("the failed build span must be recorded");
    assert_eq!(field(&build.fields, "outcome"), Some("error"));
    assert!(
        duration_seconds(build).is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0),
        "a post-setup error must still record a valid duration"
    );
    assert!(
        constructor_span(&spans, "with_capacity").is_some(),
        "the failure happens after the nested capacity constructor ran"
    );
}

#[test]
fn constructor_telemetry_records_direct_capacity_span() {
    let params = HnswParams::new(2, 4).expect("parameters must be valid");
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let index = tracing::subscriber::with_default(subscriber, || CpuHnsw::with_capacity(params, 4))
        .expect("capacity must be non-zero");
    assert!(index.is_empty());

    let spans = layer.spans();
    assert_eq!(spans.len(), 1, "a direct capacity call records one span");
    let capacity = constructor_span(&spans, "with_capacity")
        .expect("the direct capacity span must be recorded");
    assert_eq!(field(&capacity.fields, "outcome"), Some("ok"));
    assert!(
        duration_seconds(capacity).is_some_and(|seconds| seconds.is_finite() && seconds >= 0.0),
        "the direct capacity span must record a valid duration"
    );
}

#[test]
fn constructor_telemetry_records_build_with_edges() {
    let (source, params) = source_and_params();
    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let (index, edges) = tracing::subscriber::with_default(subscriber, || {
        CpuHnsw::build_with_edges(&source, params)
    })
    .expect("the edge-harvesting build must succeed");

    assert_eq!(index.len(), source.len());
    assert!(
        !edges.is_empty(),
        "the fixture must harvest candidate edges"
    );

    let spans = layer.spans();
    let build = constructor_span(&spans, "build_with_edges")
        .expect("the build_with_edges span must be recorded");
    assert_eq!(field(&build.fields, "outcome"), Some("ok"));
    assert!(
        constructor_span(&spans, "with_capacity").is_some(),
        "the edge-harvesting build must record its nested capacity span"
    );
    assert!(
        layer
            .events()
            .iter()
            .any(|event| is_completion_event(event, "build_with_edges")),
        "the edge-harvesting build must record its completion event"
    );
}

/// Returns a label value from a metrics key.
#[cfg(feature = "metrics")]
fn label<'a>(key: &'a metrics_util::CompositeKey, name: &str) -> Option<&'a str> {
    key.key()
        .labels()
        .find(|label| label.key() == name)
        .map(metrics::Label::value)
}

#[cfg(feature = "metrics")]
#[test]
fn constructor_telemetry_records_latency_histogram() {
    use metrics_util::debugging::{DebugValue, DebuggingRecorder};

    let (source, params) = source_and_params();
    let build_params = HnswParams::new(2, 4).expect("parameters must be valid");
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();

    metrics::with_local_recorder(&recorder, || {
        CpuHnsw::with_capacity(params, 4).expect("capacity must be non-zero");
        CpuHnsw::build(&source, build_params).expect("build must succeed");
    });

    let histogram_keys: Vec<_> = snapshotter
        .snapshot()
        .into_hashmap()
        .into_iter()
        .filter(|(key, _)| key.key().name() == "chutoro.hnsw.constructor.duration_seconds")
        .collect();

    let operations: HashSet<&str> = histogram_keys
        .iter()
        .filter_map(|(key, _)| label(key, "operation"))
        .collect();
    assert_eq!(
        operations,
        HashSet::from(["build", "with_capacity"]),
        "the histogram must be labelled by constructor operation"
    );

    for (key, (_, _, value)) in &histogram_keys {
        assert_eq!(
            label(key, "outcome"),
            Some("ok"),
            "a successful constructor must record outcome=ok"
        );
        let DebugValue::Histogram(samples) = value else {
            panic!("the constructor duration must be recorded as a histogram");
        };
        assert!(
            !samples.is_empty(),
            "each labelled histogram must contain a sample"
        );
        assert!(
            samples.iter().all(|sample| sample.is_finite()),
            "every recorded duration must be finite"
        );
    }

    let sample_count = |operation: &str| -> usize {
        histogram_keys
            .iter()
            .filter(|(key, _)| label(key, "operation") == Some(operation))
            .map(|(_, (_, _, value))| match value {
                DebugValue::Histogram(samples) => samples.len(),
                _ => 0,
            })
            .sum()
    };
    assert_eq!(
        sample_count("build"),
        1,
        "one build must record one top-level sample"
    );
    assert_eq!(
        sample_count("with_capacity"),
        2,
        "one standalone capacity call and one nested call must each record a sample"
    );
}
