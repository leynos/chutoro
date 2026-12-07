//! Record the tool versions that produced a baseline.

use std::path::{Path, PathBuf};

use mockable::Env;

use super::super::BaselineError;
use super::commands::{CommandRunner, SystemRunner};
use super::lockfile::{lockfile_package_versions, lockfile_path};
use super::metadata::captured_stderr;

/// Return the resolved Criterion version recorded by the workspace lockfile.
///
/// The version is read from `Cargo.lock` rather than from `cargo metadata`.
/// Full metadata resolves the whole dependency graph, which needs the crate
/// cache and can block behind other builds on a shared host; the lockfile is
/// already the resolved answer for a `--locked` build and costs one file read.
fn criterion_version(workspace: &Path) -> Result<String, BaselineError> {
    let lock_path = lockfile_path(workspace)?;
    let text = std::fs::read_to_string(&lock_path).map_err(|source| BaselineError::Read {
        path: lock_path.clone(),
        source,
        remedy: "run `cargo generate-lockfile` in the workspace before recording a baseline",
    })?;
    criterion_version_from_text(&text, &lock_path)
}

/// Extract the Criterion version from lockfile text.
///
/// More than one distinct version makes the benchmark's version ambiguous, so
/// recording either one silently could let compatibility compare against the
/// wrong Criterion release.
fn criterion_version_from_text(text: &str, lock_path: &Path) -> Result<String, BaselineError> {
    let versions = lockfile_package_versions(text, "criterion");
    match versions.as_slice() {
        [version] => Ok(version.clone()),
        [] => Err(BaselineError::ToolVersion {
            tool: "criterion",
            message: format!(
                "no criterion package is resolved in {}",
                lock_path.display()
            ),
            remedy: "add criterion to the benchmark crate and run `cargo update -p criterion`",
        }),
        _ => Err(BaselineError::ToolVersion {
            tool: "criterion",
            message: format!(
                "multiple criterion versions are resolved in {}: {}",
                lock_path.display(),
                versions.join(", ")
            ),
            remedy: "align the workspace on one criterion version so the recorded provenance is unambiguous",
        }),
    }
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
    record_tool_versions_with(workspace, env, &SystemRunner)
}

/// Record tool versions using an explicit command runner.
///
/// The runner executes `cargo --version` and `rustc -Vv`; the Criterion
/// version comes from the workspace lockfile.
///
/// # Errors
///
/// Returns an error when a compiler override is set, the lockfile is
/// unreadable or ambiguous, or a version command fails.
pub fn record_tool_versions_with(
    workspace: &Path,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<RecordedTools, BaselineError> {
    if compiler_override(workspace, env)? {
        return Err(BaselineError::ToolVersion {
            tool: "rustc",
            message:
                "CARGO_BUILD_RUSTC or build.rustc selects a compiler the helper cannot identify"
                    .to_owned(),
            remedy: "unset the compiler override or record the selected compiler explicitly",
        });
    }
    Ok(RecordedTools {
        criterion: criterion_version(workspace)?,
        cargo: run_tool_version(
            workspace,
            env,
            runner,
            ToolProbe {
                tool: "cargo",
                arguments: &["--version"],
            },
        )?,
        rustc: run_tool_version(
            workspace,
            env,
            runner,
            ToolProbe {
                tool: "rustc",
                arguments: &["-Vv"],
            },
        )?,
    })
}

/// Return `true` when Cargo's compiler selection is overridden.
///
/// The probe runs `rustc` from `RUSTC` or `PATH`; a `build.rustc` setting or
/// `CARGO_BUILD_RUSTC` can make Cargo use a different compiler, so accepting
/// either would record provenance that does not describe the build.
fn compiler_override(workspace: &Path, env: &dyn Env) -> Result<bool, BaselineError> {
    if env.string("CARGO_BUILD_RUSTC").is_some() {
        return Ok(true);
    }
    // Cargo home is `CARGO_HOME`, or `$HOME/.cargo` when unset.
    let cargo_home = env
        .string("CARGO_HOME")
        .or_else(|| env.string("HOME").map(|home| format!("{home}/.cargo")));
    if let Some(home) = cargo_home
        && cargo_config_sets_rustc(Path::new(&home))?
    {
        return Ok(true);
    }
    let start = std::path::absolute(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    for candidate in std::iter::successors(Some(start.as_path()), |path| path.parent()) {
        if cargo_config_sets_rustc(&candidate.join(".cargo"))? {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Return `true` when either Cargo configuration filename selects a compiler.
///
/// Cargo prefers `config` over `config.toml`; either file can set
/// `build.rustc`, so both are inspected.
fn cargo_config_sets_rustc(directory: &Path) -> Result<bool, BaselineError> {
    for name in ["config", "config.toml"] {
        if config_sets_rustc(&directory.join(name))? {
            return Ok(true);
        }
    }

    Ok(false)
}

/// Return `true` when a Cargo configuration file sets `build.rustc`.
fn config_sets_rustc(path: &Path) -> Result<bool, BaselineError> {
    match std::fs::read_to_string(path) {
        Ok(text) => toml::from_str::<toml::Table>(&text)
            .map(|table| {
                table
                    .get("build")
                    .and_then(|build| build.get("rustc"))
                    .is_some()
            })
            .map_err(|error| BaselineError::WorkspaceManifest {
                path: path.to_path_buf(),
                message: error.to_string(),
                remedy: "fix the Cargo configuration's TOML",
            }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(BaselineError::Read {
            path: path.to_path_buf(),
            source,
            remedy: "check that the Cargo configuration is readable",
        }),
    }
}

/// One tool version query.
#[derive(Clone, Copy)]
struct ToolProbe {
    /// Tool name, also the uppercase environment variable naming its binary.
    tool: &'static str,
    /// Arguments that print the version.
    arguments: &'static [&'static str],
}

/// Run a tool version command and return its trimmed output.
fn run_tool_version(
    workspace: &Path,
    env: &dyn Env,
    runner: &dyn CommandRunner,
    probe: ToolProbe,
) -> Result<String, BaselineError> {
    let ToolProbe { tool, arguments } = probe;
    // `path_buf` keeps a non-Unicode executable path; `string` would silently
    // record the version of the tool found on PATH instead.
    let executable = env
        .path_buf(tool.to_ascii_uppercase().as_str())
        .unwrap_or_else(|| PathBuf::from(tool));
    let output = runner
        .run(&executable, arguments, workspace)
        .map_err(|error| BaselineError::ToolVersion {
            tool,
            message: error.to_string(),
            remedy: "make the tool available on PATH before recording a baseline",
        })?;
    if !output.success {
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

#[cfg(test)]
mod tests {
    //! Unit tests for Criterion version recording.

    use std::path::Path;

    use mockable::MockEnv;

    use super::{compiler_override, criterion_version_from_text};
    use crate::ci::benchmark_baseline::BaselineError;

    /// A lockfile resolving two Criterion versions.
    const TWO_VERSIONS: &str = r#"
[[package]]
name = "criterion"
version = "0.5.1"

[[package]]
name = "criterion"
version = "0.6.0"
"#;

    /// A lockfile resolving one Criterion version.
    const ONE_VERSION: &str = r#"
[[package]]
name = "criterion"
version = "0.5.1"
"#;

    #[test]
    fn ambiguous_criterion_versions_are_rejected() {
        let error = criterion_version_from_text(TWO_VERSIONS, Path::new("/work/Cargo.lock"))
            .expect_err("an ambiguous lockfile must fail");

        assert!(matches!(error, BaselineError::ToolVersion { .. }));
        let message = error.to_string();
        assert!(message.contains("0.5.1"), "{message}");
        assert!(message.contains("0.6.0"), "{message}");
    }

    #[test]
    fn one_criterion_version_is_recorded() {
        let version = criterion_version_from_text(ONE_VERSION, Path::new("/work/Cargo.lock"))
            .expect("an unambiguous lockfile must record its version");

        assert_eq!(version, "0.5.1");
    }

    /// An environment with no compiler overrides.
    fn clean_env() -> MockEnv {
        let mut env = MockEnv::new();
        env.expect_string().returning(|_| None);
        env
    }

    #[test]
    fn a_cargo_build_rustc_override_is_detected() {
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(|key| (key == "CARGO_BUILD_RUSTC").then(|| "custom-rustc".to_owned()));
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        assert!(compiler_override(workspace.path(), &env).expect("the override check must run"));
    }

    #[test]
    fn a_cargo_config_rustc_override_is_detected() {
        use std::fs;

        let workspace = tempfile::TempDir::new().expect("temporary workspace");
        let config = workspace.path().join(".cargo");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(
            config.join("config.toml"),
            "[build]\nrustc = \"custom-rustc\"\n",
        )
        .expect("configuration must be written");

        assert!(
            compiler_override(workspace.path(), &clean_env()).expect("the override check must run")
        );
    }

    #[test]
    fn a_default_cargo_home_override_is_detected() {
        use std::fs;

        let home = tempfile::TempDir::new().expect("temporary home");
        let config = home.path().join(".cargo");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(config.join("config"), "[build]\nrustc = \"custom-rustc\"\n")
            .expect("configuration must be written");
        let home_path = home.path().to_path_buf();
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(move |key| (key == "HOME").then(|| home_path.display().to_string()));
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        assert!(compiler_override(workspace.path(), &env).expect("the override check must run"));
    }

    #[test]
    fn an_explicit_cargo_home_override_is_detected() {
        use std::fs;

        let home = tempfile::TempDir::new().expect("temporary cargo home");
        fs::write(
            home.path().join("config.toml"),
            "[build]\nrustc = \"custom-rustc\"\n",
        )
        .expect("configuration must be written");
        let home_path = home.path().to_path_buf();
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(move |key| (key == "CARGO_HOME").then(|| home_path.display().to_string()));
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        assert!(compiler_override(workspace.path(), &env).expect("the override check must run"));
    }

    #[test]
    fn an_absent_override_is_accepted() {
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        assert!(
            !compiler_override(workspace.path(), &clean_env())
                .expect("the override check must run")
        );
    }

    #[test]
    fn a_malformed_cargo_configuration_is_reported() {
        use std::fs;

        let workspace = tempfile::TempDir::new().expect("temporary workspace");
        let config = workspace.path().join(".cargo");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(config.join("config.toml"), "[build")
            .expect("malformed configuration must be written");

        let error = compiler_override(workspace.path(), &clean_env())
            .expect_err("a malformed configuration must fail");

        assert!(matches!(error, BaselineError::WorkspaceManifest { .. }));
        assert!(error.to_string().contains("config.toml"), "{error}");
    }
}
