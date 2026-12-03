//! Record the tool versions that produced a baseline.

use std::path::{Path, PathBuf};
use std::process::Command;

use mockable::Env;

use super::super::BaselineError;
use super::lockfile::{lockfile_package_version, lockfile_path};
use super::metadata::captured_stderr;

/// Return the resolved Criterion version recorded by the workspace lockfile.
///
/// The version is read from `Cargo.lock` rather than from `cargo metadata`.
/// Full metadata resolves the whole dependency graph, which needs the crate
/// cache and can block behind other builds on a shared host; the lockfile is
/// already the resolved answer for a `--locked` build and costs one file read.
fn criterion_version(workspace: &Path) -> Result<String, BaselineError> {
    let lock_path = lockfile_path(workspace);
    let text = std::fs::read_to_string(&lock_path).map_err(|source| BaselineError::Read {
        path: lock_path.clone(),
        source,
        remedy: "run `cargo generate-lockfile` in the workspace before recording a baseline",
    })?;
    lockfile_package_version(&text, "criterion").ok_or_else(|| BaselineError::ToolVersion {
        tool: "criterion",
        message: format!(
            "no criterion package is resolved in {}",
            lock_path.display()
        ),
        remedy: "add criterion to the benchmark crate and run `cargo update -p criterion`",
    })
}

/// Tool versions recorded in every inventory manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordedTools {
    /// Resolved Criterion version.
    pub criterion: String,
    /// `cargo --version` output.
    pub cargo: String,
    /// `rustc -Vv` output.
    pub rustc: String,
}

/// Record the tool versions that produced a baseline.
///
/// # Errors
///
/// Returns an error when `cargo metadata` fails or a tool version cannot be read.
///
/// # Examples
///
/// ```
/// # use mockable::DefaultEnv;
/// # use chutoro_test_support::ci::benchmark_baseline::output_root::record_tool_versions;
/// # let crate_directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
/// # let workspace = crate_directory.parent().expect("crate is in the workspace");
/// let tools = record_tool_versions(workspace, &DefaultEnv).expect("tool versions must run");
/// assert!(!tools.cargo.is_empty());
/// ```
pub fn record_tool_versions(
    workspace: &Path,
    env: &dyn Env,
) -> Result<RecordedTools, BaselineError> {
    Ok(RecordedTools {
        criterion: criterion_version(workspace)?,
        cargo: run_tool_version(workspace, env, "cargo", &["--version"])?,
        rustc: run_tool_version(workspace, env, "rustc", &["-Vv"])?,
    })
}

/// Run a tool version command and return its trimmed output.
fn run_tool_version(
    workspace: &Path,
    env: &dyn Env,
    tool: &'static str,
    arguments: &[&str],
) -> Result<String, BaselineError> {
    // `path_buf` keeps a non-Unicode executable path; `string` would silently
    // record the version of the tool found on PATH instead.
    let executable = env
        .path_buf(tool.to_ascii_uppercase().as_str())
        .unwrap_or_else(|| PathBuf::from(tool));
    let output = Command::new(executable)
        .args(arguments)
        .current_dir(workspace)
        .output()
        .map_err(|error| BaselineError::ToolVersion {
            tool,
            message: error.to_string(),
            remedy: "make the tool available on PATH before recording a baseline",
        })?;
    if !output.status.success() {
        return Err(BaselineError::ToolVersion {
            tool,
            message: captured_stderr(&output.stderr),
            remedy: "make the tool available on PATH before recording a baseline",
        });
    }

    String::from_utf8(output.stdout)
        .map(|text| text.trim().to_owned())
        .map_err(|error| BaselineError::ToolVersion {
            tool,
            message: error.to_string(),
            remedy: "record the baseline on a host whose tool output is UTF-8",
        })
}
