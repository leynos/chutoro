//! Failure-path coverage for bulk HNSW constructor telemetry.
//!
//! These cases fail before or during graph work. The span and completion event
//! must still carry the error outcome and a valid duration.

use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
use tracing_subscriber::layer::SubscriberExt;

use super::{Dummy, constructor_span, duration_seconds, field};
use crate::{DataSource, DataSourceError, HnswError, HnswParams, MetricDescriptor, hnsw::CpuHnsw};

/// Source that fails for every distinct pair after the self-distance check.
#[derive(Clone, Copy)]
struct FailingSource;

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
        matches!(
            &result,
            Err(HnswError::DataSource(DataSourceError::OutOfBounds { .. }))
        ),
        "the build must retain the original source error; got {result:?}"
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
