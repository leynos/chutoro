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
    let mut candidate = start.as_path();
    loop {
        let manifest = candidate.join("Cargo.toml");
        if manifest.is_file() && declares_workspace(&manifest) {
            return candidate.join("Cargo.lock");
        }
        let Some(parent) = candidate.parent() else {
            break;
        };
        candidate = parent;
    }

    // A tree that is not a Cargo workspace has no workspace root to find, so
    // fall back to the nearest lockfile.
    let mut nearest = start.as_path();
    loop {
        let lockfile = nearest.join("Cargo.lock");
        if lockfile.is_file() {
            return lockfile;
        }
        let Some(parent) = nearest.parent() else {
            return workspace.join("Cargo.lock");
        };
        nearest = parent;
    }
}

/// Return `true` when the manifest declares a `[workspace]` table.
fn declares_workspace(manifest: &Path) -> bool {
    std::fs::read_to_string(manifest)
        .is_ok_and(|text| text.lines().any(|line| line.trim() == "[workspace]"))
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
