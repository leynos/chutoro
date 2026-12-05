//! Tests for measurement-file validation during discovery.

use std::fs;

use tempfile::TempDir;

use super::{discover_error, single_case};
use crate::ci::benchmark_baseline::BaselineError;

#[test]
fn malformed_estimates_are_rejected() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::write(baseline_directory.join("estimates.json"), "{not json")
        .expect("malformed estimates.json must be written");

    let error = discover_error(directory.path(), None, "malformed estimates must fail");

    assert!(matches!(error, BaselineError::MalformedMeasurement { .. }));
    let message = error.to_string();
    assert!(message.contains("estimates.json"), "{message}");
    assert!(message.contains("fixture/alpha/plain"), "{message}");
}

#[test]
fn mismatched_sample_arrays_are_rejected() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::write(
        baseline_directory.join("sample.json"),
        "{\"sampling_mode\":\"Linear\",\"iters\":[1,2],\"times\":[1.0]}",
    )
    .expect("mismatched sample.json must be written");

    let error = discover_error(directory.path(), None, "mismatched samples must fail");

    assert!(matches!(error, BaselineError::MalformedMeasurement { .. }));
    let message = error.to_string();
    assert!(message.contains("sample.json"), "{message}");
    assert!(message.contains("fixture/alpha/plain"), "{message}");
}

#[test]
fn a_sample_without_sampling_mode_is_rejected() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::write(
        baseline_directory.join("sample.json"),
        "{\"iters\":[1],\"times\":[1.0]}",
    )
    .expect("sample.json without sampling_mode must be written");

    let error = discover_error(
        directory.path(),
        None,
        "a sample without its mode must fail",
    );

    assert!(matches!(error, BaselineError::MalformedMeasurement { .. }));
    let message = error.to_string();
    assert!(message.contains("sample.json"), "{message}");
    assert!(message.contains("fixture/alpha/plain"), "{message}");
}
