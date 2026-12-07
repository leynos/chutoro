//! Unit tests for output-root precedence and metadata parsing.

use std::path::{Path, PathBuf};

use mockable::MockEnv;

use super::{
    OutputRootInputs, benchmark_package_from_metadata, parse_metadata, resolve_output_root,
    resolve_workspace_output_root, resolve_workspace_output_root_with,
};
use crate::ci::benchmark_baseline::test_support::{FakeRunner, snapshot_tree};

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
    env.expect_path_buf().returning(|_| None);

    let root = resolve_workspace_output_root(workspace, "hnsw", &env)
        .expect("root must resolve against the real workspace");

    assert_eq!(
        root,
        workspace.join("chutoro-benches").join("custom/criterion")
    );
}

#[test]
fn lockfile_comes_from_the_workspace_root_not_a_member() {
    use std::fs;

    let root = tempfile::TempDir::new().expect("temporary workspace");
    fs::write(
        root.path().join("Cargo.toml"),
        "[workspace] # shared settings\nmembers = [\"member\"]\n",
    )
    .expect("workspace manifest must be written");
    fs::write(root.path().join("Cargo.lock"), "workspace lock")
        .expect("workspace lockfile must be written");
    let member = root.path().join("member");
    fs::create_dir_all(&member).expect("member directory must be created");
    fs::write(member.join("Cargo.toml"), "[package]\nname = \"member\"\n")
        .expect("member manifest must be written");
    fs::write(member.join("Cargo.lock"), "obsolete member lock")
        .expect("member lockfile must be written");

    let found =
        super::lockfile::lockfile_path(&member).expect("the workspace lockfile must be located");

    assert_eq!(found, root.path().join("Cargo.lock"));
}

#[test]
fn an_unparseable_workspace_manifest_is_reported() {
    use std::fs;

    let root = tempfile::TempDir::new().expect("temporary workspace");
    fs::write(root.path().join("Cargo.toml"), "[workspace")
        .expect("malformed manifest must be written");

    let error = super::lockfile::lockfile_path(root.path())
        .expect_err("a malformed manifest must fail the lockfile search");

    assert!(matches!(
        error,
        super::super::BaselineError::WorkspaceManifest { .. }
    ));
    assert!(error.to_string().contains("Cargo.toml"), "{error}");
}

#[cfg(unix)]
#[test]
fn target_directory_metadata_runs_from_the_benchmark_package() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::TempDir::new().expect("temporary workspace");
    let member = root.path().join("member");
    fs::create_dir_all(&member).expect("member directory must be created");
    let cargo = root.path().join("cargo");
    // The stub reports a target directory relative to its own working
    // directory, so a query made from the workspace root would resolve to
    // `<root>/target` instead of `<member>/target`.
    fs::write(
        &cargo,
        "#!/bin/sh\n\
         dir=$(pwd)\n\
         printf '{\"target_directory\":\"%s/target\",\"packages\":\
         [{\"manifest_path\":\"%s/member/Cargo.toml\",\
         \"targets\":[{\"name\":\"load\",\"kind\":[\"bench\"]}]}]}\\n' \"$dir\" \"$dir\"\n",
    )
    .expect("stub cargo must be written");
    fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755))
        .expect("stub cargo must be executable");

    let mut env = MockEnv::new();
    env.expect_raw()
        .returning(|_| Err(std::env::VarError::NotPresent));
    let cargo_path = cargo.clone();
    env.expect_path_buf()
        .returning(move |key| (key == "CARGO").then(|| cargo_path.clone()));

    let resolved = resolve_workspace_output_root(root.path(), "load", &env)
        .expect("the stub metadata must resolve");

    assert_eq!(resolved, member.join("target").join("criterion"));
}

#[test]
fn metadata_without_a_target_directory_is_rejected() {
    let error = parse_metadata(br#"{"packages":[]}"#, Path::new("/reference"))
        .expect_err("missing target directory must fail");

    assert!(error.to_string().contains("target_directory"), "{error}");
}

#[test]
fn resolving_the_output_root_runs_only_metadata_and_writes_nothing() {
    use std::fs;

    let root = tempfile::TempDir::new().expect("temporary workspace");
    let member = root.path().join("member");
    fs::create_dir_all(&member).expect("member directory must be created");
    fs::write(
        root.path().join("Cargo.toml"),
        "[workspace]\nmembers = [\"member\"]\n",
    )
    .expect("workspace manifest must be written");
    let metadata = format!(
        "{{\"target_directory\":\"{}/target\",\"packages\":[{{\
         \"manifest_path\":\"{}/member/Cargo.toml\",\
         \"targets\":[{{\"name\":\"load\",\"kind\":[\"bench\"]}}]}}]}}",
        root.path().display(),
        root.path().display()
    );
    let runner = FakeRunner::succeeding(&metadata);
    let mut env = MockEnv::new();
    env.expect_raw()
        .returning(|_| Err(std::env::VarError::NotPresent));
    env.expect_path_buf().returning(|_| None);
    env.expect_string().returning(|_| None);
    let before = snapshot_tree(root.path()).expect("the workspace snapshot must succeed");

    let resolved = resolve_workspace_output_root_with(root.path(), "load", &env, &runner)
        .expect("the output root must resolve");

    assert_eq!(resolved, root.path().join("target/criterion"));
    assert_eq!(
        snapshot_tree(root.path()).expect("the workspace snapshot must succeed"),
        before
    );
    let calls = runner.calls();
    assert_eq!(calls.len(), 2, "one metadata query per resolution step");
    let expected = ["metadata", "--format-version", "1", "--locked", "--no-deps"];
    for call in &calls {
        assert_eq!(call.program, "cargo");
        assert_eq!(call.arguments, expected);
    }
    let first = calls.first().expect("the workspace query must be recorded");
    assert_eq!(first.directory, root.path());
    let second = calls.get(1).expect("the package query must be recorded");
    assert_eq!(second.directory, member);
}

#[test]
fn resolving_an_explicit_distinct_root_writes_nothing() {
    use std::fs;

    let workspace = tempfile::TempDir::new().expect("temporary workspace");
    let output = tempfile::TempDir::new().expect("temporary output root");
    fs::write(workspace.path().join("marker.txt"), "workspace")
        .expect("the workspace marker must be written");
    fs::write(output.path().join("marker.txt"), "output")
        .expect("the output marker must be written");
    let output_path = output.path().to_path_buf();
    let mut env = MockEnv::new();
    env.expect_raw().returning(move |key| {
        if key == "CRITERION_HOME" {
            Ok(output_path.display().to_string())
        } else {
            Err(std::env::VarError::NotPresent)
        }
    });
    env.expect_path_buf().returning(|_| None);
    env.expect_string().returning(|_| None);
    let runner = FakeRunner::succeeding("unused");
    let workspace_before =
        snapshot_tree(workspace.path()).expect("the workspace snapshot must succeed");
    let output_before = snapshot_tree(output.path()).expect("the output snapshot must succeed");

    let resolved = resolve_workspace_output_root_with(workspace.path(), "load", &env, &runner)
        .expect("the explicit root must resolve");

    assert_eq!(resolved, output.path());
    assert_eq!(
        snapshot_tree(workspace.path()).expect("the workspace snapshot must succeed"),
        workspace_before
    );
    assert_eq!(
        snapshot_tree(output.path()).expect("the output snapshot must succeed"),
        output_before
    );
    assert!(
        runner.calls().is_empty(),
        "an explicit root needs no command"
    );
}
