//! Read the resolved Criterion version from the workspace lockfile.

use std::path::{Path, PathBuf};

use super::super::BaselineError;

/// Find the lockfile that governs `workspace`.
///
/// Cargo resolves a member's dependencies from the workspace root's lockfile.
/// A member directory can carry an obsolete standalone `Cargo.lock`, so the
/// search first walks up to the nearest manifest that declares `[workspace]`
/// and uses that root's lockfile. This keeps `--workspace` usable for either a
/// package directory or the workspace root.
pub(super) fn lockfile_path(workspace: &Path) -> Result<PathBuf, BaselineError> {
    // A relative `--workspace .` would otherwise walk `./Cargo.lock` and an
    // empty path, never reaching the workspace root above it.
    let start = std::path::absolute(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    if let Some(lockfile) = workspace_root_lockfile(&start)? {
        return Ok(lockfile);
    }
    if let Some(lockfile) = nearest_lockfile(&start) {
        return Ok(lockfile);
    }

    Ok(workspace.join("Cargo.lock"))
}

/// Return the lockfile at the nearest directory whose manifest declares a
/// workspace.
fn workspace_root_lockfile(start: &Path) -> Result<Option<PathBuf>, BaselineError> {
    for candidate in ancestors(start) {
        if declares_workspace(&candidate.join("Cargo.toml"))? {
            return Ok(Some(candidate.join("Cargo.lock")));
        }
    }

    Ok(None)
}

/// Return the nearest existing lockfile.
fn nearest_lockfile(start: &Path) -> Option<PathBuf> {
    ancestors(start)
        .map(|candidate| candidate.join("Cargo.lock"))
        .find(|lockfile| lockfile.is_file())
}

/// Yield `start` followed by each of its ancestors.
fn ancestors(start: &Path) -> impl Iterator<Item = &Path> {
    std::iter::successors(Some(start), |path| path.parent())
}

/// Return `true` when the manifest declares a `[workspace]` table.
fn declares_workspace(manifest: &Path) -> Result<bool, BaselineError> {
    match std::fs::read_to_string(manifest) {
        Ok(text) => toml::from_str::<toml::Table>(&text)
            .map(|table| table.contains_key("workspace"))
            .map_err(|error| BaselineError::WorkspaceManifest {
                path: manifest.to_path_buf(),
                message: error.to_string(),
                remedy: "fix the workspace manifest's TOML",
            }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(BaselineError::Read {
            path: manifest.to_path_buf(),
            source,
            remedy: "check that the workspace manifest is readable",
        }),
    }
}

/// Return every distinct version a Cargo lockfile records for `package`.
///
/// A lockfile can hold more than one semver-incompatible version of the same
/// package. Callers that must name the version actually used by a build have
/// to treat a result with more than one entry as ambiguous.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::output_root::lockfile_package_versions;
///
/// let lockfile = r#"
/// [[package]]
/// name = "criterion"
/// version = "0.5.1"
///
/// [[package]]
/// name = "criterion"
/// version = "0.5.1"
/// "#;
/// assert_eq!(lockfile_package_versions(lockfile, "criterion"), ["0.5.1"]);
/// assert_eq!(lockfile_package_versions(lockfile, "tempfile"), [] as [String; 0]);
/// ```
#[must_use]
pub fn lockfile_package_versions(lockfile: &str, package: &str) -> Vec<String> {
    let Ok(value) = toml::from_str::<toml::Value>(lockfile) else {
        return Vec::new();
    };
    let Some(packages) = value.get("package").and_then(toml::Value::as_array) else {
        return Vec::new();
    };
    let mut versions: Vec<String> = Vec::new();
    for entry in packages {
        if entry.get("name").and_then(toml::Value::as_str) != Some(package) {
            continue;
        }
        let Some(version) = entry.get("version").and_then(toml::Value::as_str) else {
            continue;
        };
        if !versions.iter().any(|existing| existing == version) {
            versions.push(version.to_owned());
        }
    }
    versions
}

/// Return the version a Cargo lockfile records for `package`.
///
/// This is the first distinct version, for callers that only inspect a
/// package expected to resolve once. [`lockfile_package_versions`] exposes
/// every version so ambiguous lockfiles can be rejected.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::output_root::lockfile_package_version;
///
/// let lockfile = r#"
/// [[package]]
/// name = "criterion"
/// version = "0.5.1"
/// "#;
/// assert_eq!(lockfile_package_version(lockfile, "criterion"), Some("0.5.1".to_owned()));
/// assert_eq!(lockfile_package_version(lockfile, "tempfile"), None);
/// ```
#[must_use]
pub fn lockfile_package_version(lockfile: &str, package: &str) -> Option<String> {
    lockfile_package_versions(lockfile, package)
        .into_iter()
        .next()
}
