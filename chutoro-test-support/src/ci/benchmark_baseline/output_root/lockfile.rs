//! Read the resolved Criterion version from the workspace lockfile.

use std::path::{Path, PathBuf};

/// Find the lockfile that governs `workspace`.
///
/// Cargo resolves a member's dependencies from the workspace root's lockfile.
/// A member directory can carry an obsolete standalone `Cargo.lock`, so the
/// search first walks up to the nearest manifest that declares `[workspace]`
/// and uses that root's lockfile. This keeps `--workspace` usable for either a
/// package directory or the workspace root.
pub(super) fn lockfile_path(workspace: &Path) -> PathBuf {
    // A relative `--workspace .` would otherwise walk `./Cargo.lock` and an
    // empty path, never reaching the workspace root above it.
    let start = std::path::absolute(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    workspace_root(&start)
        .map(|root| root.join("Cargo.lock"))
        .or_else(|| nearest_lockfile(&start))
        .unwrap_or_else(|| workspace.join("Cargo.lock"))
}

/// Walk up to the nearest directory whose manifest declares a workspace.
fn workspace_root(start: &Path) -> Option<&Path> {
    ancestors(start).find(|candidate| declares_workspace(&candidate.join("Cargo.toml")))
}

/// Walk up to the nearest existing lockfile.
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
fn declares_workspace(manifest: &Path) -> bool {
    std::fs::read_to_string(manifest).is_ok_and(|text| {
        text.lines().any(|line| {
            // TOML allows an inline comment after a table header.
            let code = line.split('#').next().unwrap_or_default().trim();
            code == "[workspace]"
        })
    })
}

/// Return the version a Cargo lockfile records for `package`.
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
    let name_line = format!("name = \"{package}\"");
    let mut lines = lockfile.lines();
    while let Some(line) = lines.next() {
        if line.trim() != name_line {
            continue;
        }
        let version_line = lines.next()?;
        return version_line
            .trim()
            .strip_prefix("version = \"")
            .and_then(|rest| rest.strip_suffix('"'))
            .map(str::to_owned);
    }

    None
}
