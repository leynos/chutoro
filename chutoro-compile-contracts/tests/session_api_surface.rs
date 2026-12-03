//! Compile-time checks for the CPU-gated session API surface.

use std::{path::Path, process::Command, str};

/// Verifies CPU-enabled builds expose only the intended session API contracts.
#[test]
#[cfg(feature = "cpu")]
fn session_api_compiles_when_cpu_feature_is_enabled() {
    let cases = trybuild::TestCases::new();
    cases.pass("tests/trybuild/public_const_apis.rs");
    cases.pass("tests/trybuild/point_pair_api.rs");
    cases.pass("tests/trybuild/session_api_cpu_enabled.rs");
    cases.pass("tests/trybuild/session_snapshot_reader.rs");
    cases.compile_fail("tests/trybuild/session_api_non_send_sync_source.rs");
    cases.compile_fail("tests/trybuild/run_cpu_pipeline_is_private.rs");
    cases.compile_fail("tests/trybuild/snapshot_publisher_is_private.rs");
    cases.compile_fail("tests/trybuild/clustering_snapshot_fields_are_private.rs");
}

/// Verifies CPU-disabled builds reject every CPU-gated session type and method.
#[test]
fn session_api_is_unavailable_without_cpu_feature() {
    let fixture_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("session_api_without_cpu");
    // Built in place from the manifest directory, as the sibling contract tests
    // do, so the estate's nested-cargo rule can see the directory is private.
    let target_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate manifest directory must be inside the workspace")
        .join("target")
        .join("session-api-surface");

    let output = Command::new(env!("CARGO"))
        .arg("check")
        .arg("--manifest-path")
        .arg(fixture_dir.join("Cargo.toml"))
        .arg("--no-default-features")
        .arg("--offline")
        .arg("--locked")
        .arg("--quiet")
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_NET_OFFLINE", "true")
        .output()
        .expect("cargo check should run");

    assert!(
        !output.status.success(),
        "cpu-disabled fixture unexpectedly compiled"
    );

    let stderr = str::from_utf8(&output.stderr).expect("cargo stderr must be utf-8");
    assert!(stderr.contains("cannot find type `SessionConfig` in crate `chutoro_core`"));
    assert!(stderr.contains("could not find `SessionRefreshPolicy` in `chutoro_core`"));
    assert!(stderr.contains("cannot find type `ClusteringSession` in crate `chutoro_core`"));
    assert!(stderr.contains("cannot find type `ClusteringSnapshot` in crate `chutoro_core`"));
    assert!(stderr.contains("cannot find type `SnapshotReader` in crate `chutoro_core`"));
    assert!(stderr.contains("no method named `build_session`"));
}
