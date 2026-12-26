//! Finds workspace members that do not inherit the forbidding lints.
//!
//! Cargo also enrols path dependencies that `workspace.members` does not list,
//! so the members come from `cargo metadata`, not from the manifest.

use std::process::Command;

use anyhow::{Context, Result, ensure};
use camino::{Utf8Path, Utf8PathBuf};
use cap_std::{ambient_authority, fs_utf8::Dir};
use serde::Deserialize;

/// The fields read from `cargo metadata`.
#[derive(Deserialize)]
struct Metadata {
    /// With `--no-deps`, exactly the workspace members.
    packages: Vec<Package>,
    workspace_root: Utf8PathBuf,
}

#[derive(Deserialize)]
struct Package {
    manifest_path: Utf8PathBuf,
}

/// Return the directory of each member of the workspace at `root` that does not
/// inherit the workspace lints, relative to that workspace and sorted.
pub fn members_without_workspace_lints(root: &Utf8Path) -> Result<Vec<String>> {
    let metadata = metadata(root)?;
    let workspace = Dir::open_ambient_dir(&metadata.workspace_root, ambient_authority())
        .context("open the workspace")?;
    let mut found = Vec::new();
    for package in &metadata.packages {
        let path = package
            .manifest_path
            .strip_prefix(&metadata.workspace_root)
            .context("members sit inside the workspace")?;
        let text = workspace
            .read_to_string(path)
            .with_context(|| format!("read {path}"))?;
        let manifest: toml::Table =
            toml::from_str(&text).with_context(|| format!("parse {path}"))?;
        let inherits = manifest
            .get("lints")
            .and_then(|lints| lints.get("workspace"))
            .and_then(toml::Value::as_bool);
        if inherits != Some(true) {
            found.push(
                path.with_file_name("")
                    .as_str()
                    .trim_end_matches('/')
                    .to_owned(),
            );
        }
    }
    found.sort();
    Ok(found)
}

fn metadata(root: &Utf8Path) -> Result<Metadata> {
    let output = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
        ])
        .arg("--manifest-path")
        .arg(root.join("Cargo.toml"))
        .output()
        .context("run cargo metadata")?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).context("parse cargo metadata")
}
