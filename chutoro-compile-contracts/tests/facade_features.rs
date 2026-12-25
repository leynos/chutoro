//! Compile-time checks for the `chutoro` facade's feature forwarding.
//!
//! The facade only re-exports, so its contract is which paths resolve under
//! which features and which core features it forwards. One downstream fixture
//! depends on `chutoro` with `default-features = false` and turns features on
//! per case.

use camino::Utf8Path;
use std::collections::BTreeSet;
use std::process::{Command, Output};

/// Every supported combination, with the imports it must satisfy.
const RESOLVES: &[&str] = &[
    "",
    "facade-defaults,import-cpu",
    "facade-defaults,facade-dense,import-cpu,import-dense",
    "facade-defaults,facade-text,import-cpu,import-text",
    "facade-dense,import-dense",
    "facade-text,import-text",
    "facade-dense,facade-text,import-dense,import-text",
    "facade-defaults,facade-dense,facade-text,import-cpu,import-dense,import-text",
    "facade-metrics",
    "facade-gpu",
];

/// Features paired with an import they must not provide, and the name the
/// compiler must report as unresolved.
const REJECTS: &[(&str, &str)] = &[
    ("import-dense", "chutoro::dense"),
    ("import-text", "chutoro::text"),
    ("import-cpu", "chutoro::CpuHnsw"),
    ("facade-text,import-dense", "chutoro::dense"),
    ("facade-dense,import-text", "chutoro::text"),
    // Neither provider may re-enable the core's default `cpu` feature.
    ("facade-dense,facade-text,import-cpu", "chutoro::CpuHnsw"),
];

/// Facade features that gate no public item, each with the exact feature set
/// it must enable on `chutoro-core`.
const FORWARDS: &[(&str, &[&str])] = &[
    ("", &[]),
    ("facade-metrics", &["metrics"]),
    ("facade-gpu", &["gpu"]),
];

/// Confirms the facade builds under each feature combination.
#[test]
fn facade_builds_with_each_feature_combination() {
    for features in RESOLVES {
        let output = check_fixture(features).expect("facade fixture check must start");
        assert!(
            output.status.success(),
            "facade fixture must compile with `{features}`: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Confirms gated items stay unreachable without the feature providing them.
#[test]
fn facade_hides_items_without_their_feature() {
    for (features, missing) in REJECTS {
        let output = check_fixture(features).expect("facade fixture check must start");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success()
                && stderr.contains("unresolved import")
                && stderr.contains(&format!("`{missing}`")),
            "`{features}` must fail to import `{missing}`: {stderr}"
        );
    }
}

/// Confirms `metrics` and `gpu` reach the core. Neither adds a public item, so
/// an import cannot show it; Cargo's resolved feature set can.
#[test]
fn facade_forwards_features_to_the_core() {
    for (features, expected) in FORWARDS {
        let output = run_on_fixture(
            &["tree", "--prefix", "none", "--format", "{p}|{f}"],
            features,
        )
        .expect("facade fixture tree must start");
        assert!(
            output.status.success(),
            "cargo tree must succeed with `{features}`: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let enabled: BTreeSet<&str> = stdout
            .lines()
            .find(|line| line.starts_with("chutoro-core "))
            .and_then(|line| line.split('|').nth(1))
            .expect("the tree must list chutoro-core")
            .trim_end_matches(" (*)")
            .split(',')
            .filter(|feature| !feature.is_empty())
            .collect();
        assert_eq!(
            enabled,
            expected.iter().copied().collect(),
            "`{features}` must enable exactly these core features"
        );
    }
}

/// Checks the downstream fixture with an isolated Cargo target directory.
fn check_fixture(features: &str) -> std::io::Result<Output> {
    run_on_fixture(&["check"], features)
}

/// Runs a Cargo subcommand on the downstream fixture, offline and locked.
fn run_on_fixture(subcommand: &[&str], features: &str) -> std::io::Result<Output> {
    let package_dir = Utf8Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = package_dir.join("tests/fixtures/facade_features/Cargo.toml");
    let target_dir = package_dir.join("../target/facade-feature-contracts");

    Command::new(env!("CARGO"))
        .args(subcommand)
        .args(["--offline", "--locked", "--manifest-path"])
        .arg(manifest.as_str())
        .args(["--features", features])
        .env("CARGO_TARGET_DIR", target_dir.as_str())
        .output()
}
