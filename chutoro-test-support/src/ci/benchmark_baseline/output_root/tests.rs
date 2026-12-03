//! Unit tests for output-root precedence and metadata parsing.

use std::path::{Path, PathBuf};

use mockable::MockEnv;

use super::{
    OutputRootInputs, benchmark_package_from_metadata, parse_metadata, resolve_output_root,
    resolve_workspace_output_root,
};

fn resolve(
    criterion_home: Option<&Path>,
    cargo_target_dir: Option<&Path>,
    metadata_target_dir: Option<&Path>,
) -> PathBuf {
    resolve_output_root(&OutputRootInputs {
        criterion_home,
        cargo_target_dir,
        metadata_target_dir,
        working_directory: Path::new("/work"),
    })
}

#[test]
fn criterion_home_wins_over_every_other_source() {
    let root = resolve(
        Some(Path::new("/explicit")),
        Some(Path::new("/target")),
        Some(Path::new("/metadata")),
    );

    assert_eq!(root, Path::new("/explicit"));
}

#[test]
fn relative_criterion_home_is_resolved_against_the_working_directory() {
    let root = resolve(Some(Path::new("custom/criterion")), None, None);

    assert_eq!(root, Path::new("/work/custom/criterion"));
}

#[test]
fn cargo_target_directory_wins_over_metadata() {
    let root = resolve(
        None,
        Some(Path::new("/cargo-target")),
        Some(Path::new("/metadata")),
    );

    assert_eq!(root, Path::new("/cargo-target/criterion"));
}

#[test]
fn relative_cargo_target_directory_is_resolved_against_the_working_directory() {
    let root = resolve(None, Some(Path::new("build")), None);

    assert_eq!(root, Path::new("/work/build/criterion"));
}

#[test]
fn metadata_target_directory_is_used_when_no_override_exists() {
    let root = resolve(None, None, Some(Path::new("/metadata")));

    assert_eq!(root, Path::new("/metadata/criterion"));
}

#[test]
fn default_root_matches_criterion_last_resort() {
    let root = resolve(None, None, None);

    assert_eq!(root, Path::new("/work/target/criterion"));
}

#[test]
fn malformed_metadata_names_the_workspace() {
    let error = parse_metadata(b"{not json", Path::new("/reference"))
        .expect_err("malformed metadata must fail");

    let message = error.to_string();
    assert!(message.contains("/reference"), "{message}");
    assert!(message.contains("cargo metadata"), "{message}");
}

#[test]
fn package_lookup_requires_a_bench_target_with_the_requested_name() {
    let metadata = parse_metadata(
        br#"{
            "target_directory": "/work/target",
            "packages": [
                {
                    "manifest_path": "/work/unit-tests/Cargo.toml",
                    "targets": [{"name": "load", "kind": ["test"]}]
                },
                {
                    "manifest_path": "/work/benches/Cargo.toml",
                    "targets": [
                        {"name": "load", "kind": ["bench"]},
                        {"name": "other", "kind": ["bench"]}
                    ]
                }
            ]
        }"#,
        Path::new("/work"),
    )
    .expect("valid metadata");

    assert_eq!(
        benchmark_package_from_metadata(&metadata, "load"),
        Some(PathBuf::from("/work/benches"))
    );
    assert_eq!(benchmark_package_from_metadata(&metadata, "missing"), None);
}

#[test]
fn a_relative_override_resolves_against_the_benchmark_package() {
    let crate_directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace = crate_directory.parent().expect("crate is in the workspace");
    let mut env = MockEnv::new();
    env.expect_raw().returning(|key| {
        if key == "CRITERION_HOME" {
            Ok("custom/criterion".to_owned())
        } else {
            Err(std::env::VarError::NotPresent)
        }
    });
    env.expect_string().returning(|_| None);

    let root = resolve_workspace_output_root(workspace, "hnsw", &env)
        .expect("root must resolve against the real workspace");

    assert_eq!(
        root,
        workspace.join("chutoro-benches").join("custom/criterion")
    );
}

#[test]
fn metadata_without_a_target_directory_is_rejected() {
    let error = parse_metadata(br#"{"packages":[]}"#, Path::new("/reference"))
        .expect_err("missing target directory must fail");

    assert!(error.to_string().contains("target_directory"), "{error}");
}
