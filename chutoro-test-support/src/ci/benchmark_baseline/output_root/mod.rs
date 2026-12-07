//! Resolve Criterion's output root exactly as the pinned release does.
//!
//! Criterion 0.5.1 consults `CRITERION_HOME`, then `CARGO_TARGET_DIR`, then the
//! `target_directory` reported by `cargo metadata`, then `./target/criterion`.
//! A relative value is taken relative to the benchmark process's working
//! directory, which for `cargo bench` is the directory of the package that
//! defines the benchmark target, not the workspace root. Resolving this root
//! from the environment alone would miss a configured target directory;
//! resolving it from `cargo metadata` alone would miss `CRITERION_HOME`.

use std::path::{Path, PathBuf};

use mockable::Env;

use super::BaselineError;

mod commands;
mod compiler;
mod lockfile;
mod metadata;
mod tools;

pub use commands::{CommandOutput, CommandRunner, SystemRunner};
pub use lockfile::{lockfile_package_version, lockfile_package_versions};
pub use metadata::{
    CargoMetadata, benchmark_package_from_metadata, metadata_target_directory,
    metadata_target_directory_with, parse_metadata,
};
pub use tools::{RecordedTools, record_tool_versions, record_tool_versions_with};

/// Environment variable that names Criterion's output root directly.
pub const CRITERION_HOME_ENV: &str = "CRITERION_HOME";

/// Environment variable that Cargo and Criterion use for the target root.
pub const CARGO_TARGET_DIR_ENV: &str = "CARGO_TARGET_DIR";

/// Inputs to the pure output-root resolver.
#[derive(Clone, Copy, Debug)]
pub struct OutputRootInputs<'a> {
    /// Value of `CRITERION_HOME`, when set.
    pub criterion_home: Option<&'a Path>,
    /// Value of `CARGO_TARGET_DIR`, when set.
    pub cargo_target_dir: Option<&'a Path>,
    /// `target_directory` reported by `cargo metadata`, when consulted.
    pub metadata_target_dir: Option<&'a Path>,
    /// Working directory Criterion would resolve relative values against.
    pub working_directory: &'a Path,
}

/// Resolve Criterion's output root for the supplied inputs.
///
/// `metadata_target_dir` is `None` when metadata was not consulted. The caller
/// that needs metadata must fail loudly rather than pass `None` after a
/// metadata failure, because the fallback below is Criterion's own last resort
/// for a directory that is not a Cargo workspace.
///
/// # Examples
///
/// ```
/// use std::path::Path;
/// use chutoro_test_support::ci::benchmark_baseline::output_root::{
///     OutputRootInputs, resolve_output_root,
/// };
///
/// let root = resolve_output_root(&OutputRootInputs {
///     criterion_home: Some(Path::new("custom/criterion")),
///     cargo_target_dir: None,
///     metadata_target_dir: None,
///     working_directory: Path::new("/work"),
/// });
/// assert_eq!(root, Path::new("/work/custom/criterion"));
/// ```
#[must_use]
pub fn resolve_output_root(inputs: &OutputRootInputs<'_>) -> PathBuf {
    if let Some(home) = inputs.criterion_home {
        return resolve_relative(home, inputs.working_directory);
    }
    if let Some(target) = inputs.cargo_target_dir {
        return resolve_relative(&target.join("criterion"), inputs.working_directory);
    }
    if let Some(target) = inputs.metadata_target_dir {
        return target.join("criterion");
    }
    inputs.working_directory.join("target").join("criterion")
}

/// Resolve a possibly relative path against the working directory.
fn resolve_relative(path: &Path, working_directory: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        working_directory.join(path)
    }
}

/// Resolve the output root Criterion uses for `bench`, consulting metadata
/// only if needed.
///
/// The returned root is absolute. A relative `CRITERION_HOME` or
/// `CARGO_TARGET_DIR` is resolved against the benchmark package's directory,
/// because that is the working directory Cargo gives the benchmark binary.
///
/// # Errors
///
/// Returns an error when `cargo metadata` fails, `bench` is not a benchmark
/// target in the workspace, or a path cannot be made absolute.
///
/// # Examples
///
/// ```
/// # use mockable::DefaultEnv;
/// # use chutoro_test_support::ci::benchmark_baseline::output_root::resolve_workspace_output_root;
/// # let crate_directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
/// # let workspace = crate_directory.parent().expect("crate is in the workspace");
/// let root = resolve_workspace_output_root(workspace, "hnsw", &DefaultEnv)
///     .expect("root resolves");
/// assert!(root.is_absolute());
/// ```
pub fn resolve_workspace_output_root(
    workspace: &Path,
    bench: &str,
    env: &dyn Env,
) -> Result<PathBuf, BaselineError> {
    resolve_workspace_output_root_with(workspace, bench, env, &SystemRunner)
}

/// Resolve the output root using an explicit command runner.
///
/// The runner executes `cargo metadata`; a fake runner lets a query test prove
/// which commands the resolver runs and that it writes nothing.
///
/// # Errors
///
/// Returns an error when metadata fails, `bench` is not a benchmark target in
/// the workspace, or a path cannot be made absolute.
pub fn resolve_workspace_output_root_with(
    workspace: &Path,
    bench: &str,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<PathBuf, BaselineError> {
    let criterion_home = path_override(env, CRITERION_HOME_ENV)?;
    // Criterion does not consult a lower-priority override once a higher one
    // is set, so neither does the helper. Reading it unconditionally would
    // reject a non-Unicode `CARGO_TARGET_DIR` that Criterion never looks at.
    let cargo_target_dir = if criterion_home.is_none() {
        path_override(env, CARGO_TARGET_DIR_ENV)?
    } else {
        None
    };
    let metadata_target_dir = if criterion_home.is_none() && cargo_target_dir.is_none() {
        // Criterion runs `cargo metadata` from the benchmark package, so a
        // package-local Cargo configuration can select a different target
        // directory than a query from the workspace root would report.
        let package = metadata::benchmark_package_directory_with(workspace, bench, env, runner)?;
        Some(metadata::metadata_target_directory_with(
            &package, env, runner,
        )?)
    } else {
        None
    };
    // Only a relative override depends on the benchmark process's working
    // directory; every other source already yields an absolute root.
    let has_relative_override = criterion_home.as_deref().is_some_and(Path::is_relative)
        || cargo_target_dir.as_deref().is_some_and(Path::is_relative);
    let working_directory = if has_relative_override {
        metadata::benchmark_package_directory_with(workspace, bench, env, runner)?
    } else {
        absolute_path(workspace, "workspace")?
    };

    let root = resolve_output_root(&OutputRootInputs {
        criterion_home: criterion_home.as_deref(),
        cargo_target_dir: cargo_target_dir.as_deref(),
        metadata_target_dir: metadata_target_dir.as_deref(),
        working_directory: &working_directory,
    });
    absolute_path(&root, "criterion output root")
}

/// Make a path absolute so a recorded root does not depend on the caller's
/// working directory.
pub(super) fn absolute_path(path: &Path, subject: &str) -> Result<PathBuf, BaselineError> {
    std::path::absolute(path).map_err(|source| BaselineError::OutputRoot {
        reason: format!(
            "cannot make the {subject} path {} absolute: {source}",
            path.display()
        ),
        remedy: "pass an existing workspace directory to the helper",
    })
}

/// Read a path-valued environment override without discarding non-Unicode.
///
/// `Env::string` maps a non-Unicode value to `None`, which would silently
/// fall through to a lower-priority directory; Criterion reads the value with
/// `var_os` and would use it. Reporting the override as an error keeps the
/// helper from inventorying a directory Criterion did not write.
fn path_override(env: &dyn Env, key: &'static str) -> Result<Option<PathBuf>, BaselineError> {
    match env.raw(key) {
        Ok(value) => Ok(Some(PathBuf::from(value))),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(BaselineError::OutputRoot {
            reason: format!("{key} is set to a non-Unicode path"),
            remedy: "set the override to a UTF-8 path, or unset it so metadata is consulted",
        }),
    }
}

#[cfg(test)]
mod tests;
