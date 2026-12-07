//! Inventory tests for the environment seam.

use std::collections::HashMap;

use mockable::MockEnv;
use tempfile::TempDir;

use super::write_baseline;
use crate::ci::benchmark_baseline::args::InventoryArgs;
use crate::ci::benchmark_baseline::runner::run_inventory_with_env;

#[test]
fn inventory_uses_the_injected_output_root() {
    let workspace = TempDir::new().expect("workspace directory");
    write_baseline(workspace.path(), "fixture/alpha", "ci-reference");
    std::fs::write(
        workspace.path().join("Cargo.lock"),
        "[[package]]\nname = \"criterion\"\nversion = \"0.5.1\"\n",
    )
    .expect("the workspace lockfile must be written");
    let output = workspace.path().join("manifest.json");
    let mut env = MockEnv::new();
    let home = workspace.path().to_path_buf();
    env.expect_raw().returning(move |key| {
        if key == "CRITERION_HOME" {
            Ok(home.display().to_string())
        } else {
            Err(std::env::VarError::NotPresent)
        }
    });
    env.expect_all().returning(HashMap::new);
    env.expect_path_buf().returning(|_| None);
    env.expect_string()
        .returning(|key| (key == "HOME").then(|| "/nonexistent-cargo-home".to_owned()));

    let manifest = run_inventory_with_env(
        &InventoryArgs {
            workspace: workspace.path().to_path_buf(),
            bench: "baseline".to_owned(),
            baseline: "ci-reference".to_owned(),
            revision: "abc".to_owned(),
            output: output.clone(),
            fresh_since: None,
            bench_arguments: vec!["--noplot".to_owned()],
        },
        &env,
    )
    .expect("inventory must use the injected output root");

    assert_eq!(manifest.output_root, workspace.path().to_path_buf());
    assert_eq!(manifest.cases.len(), 1);
    assert!(output.is_file(), "the manifest must be written");
}
