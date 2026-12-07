//! Tests for measurement-file validation during discovery.

use std::fs;

use rstest::rstest;
use tempfile::TempDir;

use super::{discover_error, single_case};
use crate::ci::benchmark_baseline::BaselineError;

#[rstest]
#[case::malformed_estimates("estimates.json", "{not json", "estimates.json")]
#[case::mismatched_arrays(
    "sample.json",
    "{\"sampling_mode\":\"Linear\",\"iters\":[1,2],\"times\":[1.0]}",
    "at least two"
)]
#[case::missing_mode("sample.json", "{\"iters\":[1],\"times\":[1.0]}", "sample.json")]
#[case::single_sample(
    "sample.json",
    "{\"sampling_mode\":\"Linear\",\"iters\":[1],\"times\":[1.0]}",
    "at least two"
)]
#[case::zero_iterations(
    "sample.json",
    "{\"sampling_mode\":\"Flat\",\"iters\":[0,1],\"times\":[1.0,2.0]}",
    "positive finite"
)]
fn malformed_measurements_are_rejected(
    #[case] file: &str,
    #[case] contents: &str,
    #[case] fragment: &str,
) {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::write(baseline_directory.join(file), contents)
        .expect("the malformed measurement must be written");

    let error = discover_error(directory.path(), None, "malformed measurements must fail");

    assert!(matches!(error, BaselineError::MalformedMeasurement { .. }));
    let message = error.to_string();
    assert!(message.contains(fragment), "{message}");
    assert!(message.contains("fixture/alpha/plain"), "{message}");
}

#[test]
fn a_measurement_entry_that_is_a_directory_is_incomplete() {
    let directory = TempDir::new().expect("temporary directory");
    let baseline_directory = single_case(directory.path());
    fs::remove_file(baseline_directory.join("sample.json"))
        .expect("the regular sample must be removed");
    fs::create_dir(baseline_directory.join("sample.json"))
        .expect("a directory must stand in for the sample");

    let error = discover_error(
        directory.path(),
        None,
        "a directory standing in for a measurement must fail",
    );

    assert!(matches!(
        error,
        BaselineError::MissingRequiredFile { .. } | BaselineError::Read { .. }
    ));
    assert!(error.to_string().contains("sample.json"), "{error}");
}
