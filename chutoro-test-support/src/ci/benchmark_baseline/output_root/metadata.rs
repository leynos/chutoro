//! Read Cargo's target directory and benchmark package from `cargo metadata`.
//!
//! `--no-deps` is deliberate: only the workspace root's target directory and
//! its members' targets are needed, and full metadata resolution needs the
//! crate cache and can block behind another build on a shared host.

use std::path::{Path, PathBuf};

use mockable::Env;
use serde::Deserialize;

use super::super::BaselineError;
use super::absolute_path;
use super::commands::{CommandRunner, SystemRunner};

/// Parsed subset of `cargo metadata` output.
#[derive(Debug, Deserialize)]
pub struct CargoMetadata {
    /// Directory Cargo writes build artefacts into.
    target_directory: PathBuf,
    /// Workspace member packages and their targets.
    #[serde(default)]
    packages: Vec<MetadataPackage>,
}

/// One workspace member package as reported by `cargo metadata`.
#[derive(Debug, Deserialize)]
struct MetadataPackage {
    /// Absolute path of the package's `Cargo.toml`.
    manifest_path: PathBuf,
    /// Targets declared by the package.
    #[serde(default)]
    targets: Vec<MetadataTarget>,
}

impl MetadataPackage {
    /// Return the package directory when it declares a benchmark target.
    fn has_bench_target(&self, bench: &str) -> bool {
        self.targets
            .iter()
            .any(|target| target.name == bench && target.kind.iter().any(|kind| kind == "bench"))
    }

    /// Return the package directory that contains the manifest.
    fn directory(&self) -> Option<&Path> {
        self.manifest_path.parent()
    }
}

/// One build target as reported by `cargo metadata`.
#[derive(Debug, Deserialize)]
struct MetadataTarget {
    /// Target name, as accepted by `cargo bench --bench`.
    name: String,
    /// Target kinds such as `lib`, `bin`, or `bench`.
    #[serde(default)]
    kind: Vec<String>,
}

impl CargoMetadata {
    /// Return Cargo's target directory.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_test_support::ci::benchmark_baseline::output_root::parse_metadata;
    ///
    /// let metadata = parse_metadata(
    ///     br#"{"target_directory":"/work/target","packages":[]}"#,
    ///     std::path::Path::new("/work"),
    /// )
    /// .expect("valid metadata");
    /// assert_eq!(metadata.target_directory(), std::path::Path::new("/work/target"));
    /// ```
    #[must_use]
    pub fn target_directory(&self) -> &Path {
        &self.target_directory
    }
}

/// Parse `cargo metadata` output.
///
/// # Errors
///
/// Returns an error when `cargo metadata` fails or a tool version cannot be read.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::output_root::parse_metadata;
///
/// assert!(parse_metadata(b"not json", std::path::Path::new(".")).is_err());
/// ```
pub fn parse_metadata(bytes: &[u8], workspace: &Path) -> Result<CargoMetadata, BaselineError> {
    serde_json::from_slice(bytes).map_err(|source| BaselineError::MetadataJson {
        workspace: workspace.to_path_buf(),
        source,
        remedy: "run `cargo metadata --format-version 1 --locked` in the workspace and fix the reported error",
    })
}

/// Return Cargo's target directory from `cargo metadata`.
///
/// # Errors
///
/// Returns an error when `cargo metadata` fails or a tool version cannot be read.
///
/// # Examples
///
/// ```
/// # use mockable::DefaultEnv;
/// # use chutoro_test_support::ci::benchmark_baseline::output_root::metadata_target_directory;
/// # let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
/// let target = metadata_target_directory(workspace, &DefaultEnv).expect("metadata must run");
/// assert!(target.is_absolute());
/// ```
pub fn metadata_target_directory(
    workspace: &Path,
    env: &dyn Env,
) -> Result<PathBuf, BaselineError> {
    metadata_target_directory_with(workspace, env, &SystemRunner)
}

/// Return Cargo's target directory using an explicit command runner.
///
/// # Errors
///
/// Returns an error when `cargo metadata` fails.
pub fn metadata_target_directory_with(
    workspace: &Path,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<PathBuf, BaselineError> {
    let metadata = run_metadata(workspace, env, runner)?;
    Ok(metadata.target_directory)
}

/// Return the directory of the package that declares `bench`.
///
/// Cargo runs a benchmark binary with its package's directory as the working
/// directory, so this is the base for Criterion's relative overrides.
pub(super) fn benchmark_package_directory_with(
    workspace: &Path,
    bench: &str,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<PathBuf, BaselineError> {
    let metadata = run_metadata(workspace, env, runner)?;
    let directory = benchmark_package_from_metadata(&metadata, bench).ok_or_else(|| {
        BaselineError::OutputRoot {
            reason: format!(
                "no workspace package declares a benchmark target named `{bench}` in {}",
                workspace.display()
            ),
            remedy: "pass the --bench name of a benchmark target declared in the workspace",
        }
    })?;
    absolute_path(&directory, "benchmark package")
}

/// Return the package directory for `bench` from parsed metadata.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::output_root::{
///     benchmark_package_from_metadata, parse_metadata,
/// };
///
/// let metadata = parse_metadata(
///     br#"{
///         "target_directory": "/work/target",
///         "packages": [{
///             "manifest_path": "/work/benches/Cargo.toml",
///             "targets": [{"name": "load", "kind": ["bench"]}]
///         }]
///     }"#,
///     std::path::Path::new("/work"),
/// )
/// .expect("valid metadata");
/// let directory = benchmark_package_from_metadata(&metadata, "load");
/// assert_eq!(
///     directory,
///     Some(std::path::PathBuf::from("/work/benches"))
/// );
/// ```
#[must_use]
pub fn benchmark_package_from_metadata(metadata: &CargoMetadata, bench: &str) -> Option<PathBuf> {
    metadata
        .packages
        .iter()
        .find(|package| package.has_bench_target(bench))
        .and_then(MetadataPackage::directory)
        .map(Path::to_path_buf)
}

/// Run `cargo metadata` in the workspace and parse its output.
///
/// `--no-deps` is deliberate: only `target_directory` and the workspace
/// members' targets are needed, and full metadata resolution needs the crate
/// cache and can block behind another build on a shared host.
fn run_metadata(
    workspace: &Path,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<CargoMetadata, BaselineError> {
    // `path_buf` keeps a non-Unicode executable path; `string` would silently
    // fall back to the `cargo` on PATH and query a different toolchain.
    let cargo = env
        .path_buf("CARGO")
        .unwrap_or_else(|| PathBuf::from("cargo"));
    let output = runner
        .run(
            &cargo,
            &["metadata", "--format-version", "1", "--locked", "--no-deps"],
            workspace,
        )
        .map_err(|error| BaselineError::MetadataCommand {
            workspace: workspace.to_path_buf(),
            message: error.to_string(),
            remedy: "make the Cargo binary named by `CARGO` available on PATH",
        })?;
    if !output.success {
        return Err(BaselineError::MetadataCommand {
            workspace: workspace.to_path_buf(),
            message: captured_stderr(&output.stderr),
            remedy: "run `cargo metadata --format-version 1 --locked` in the workspace and fix the reported error",
        });
    }

    parse_metadata(&output.stdout, workspace)
}

/// Return captured stderr, or a placeholder when the tool wrote nothing.
pub(super) fn captured_stderr(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr).trim().to_owned();
    if text.is_empty() {
        "tool exited without a diagnostic".to_owned()
    } else {
        text
    }
}
