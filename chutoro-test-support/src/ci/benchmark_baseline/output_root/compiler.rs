//! Detect compiler selection the version probe cannot identify.

use std::path::{Path, PathBuf};

use mockable::Env;

use super::super::BaselineError;

/// Return `true` when Cargo's compiler selection is overridden.
///
/// The probe runs `rustc` from `RUSTC` or `PATH`; a `build.rustc` setting or
/// `CARGO_BUILD_RUSTC` can make Cargo use a different compiler, so accepting
/// either would record provenance that does not describe the build.
pub(super) fn compiler_override(workspace: &Path, env: &dyn Env) -> Result<bool, BaselineError> {
    if env.string("CARGO_BUILD_RUSTC").is_some() {
        return Ok(true);
    }
    let start = std::path::absolute(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    for candidate in std::iter::successors(Some(start.as_path()), |path| path.parent()) {
        if cargo_config_sets_rustc(&candidate.join(".cargo"))? {
            return Ok(true);
        }
    }
    let home = cargo_home(env, workspace)?;
    if cargo_config_sets_rustc(&home)? {
        return Ok(true);
    }

    Ok(false)
}

/// Return the Cargo home Cargo would use.
///
/// An empty `CARGO_HOME` is unset, matching Cargo's `home` dependency, so the
/// default `$HOME/.cargo` applies. When neither variable is usable the helper
/// cannot establish compiler selection and fails closed.
fn cargo_home(env: &dyn Env, workspace: &Path) -> Result<PathBuf, BaselineError> {
    if let Some(home) = env.string("CARGO_HOME").filter(|value| !value.is_empty()) {
        return Ok(resolve_cargo_home(workspace, &home));
    }
    env.string("HOME")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || {
                Err(BaselineError::ToolVersion {
                    tool: "rustc",
                    message: "cannot determine the Cargo home".to_owned(),
                    remedy: "set CARGO_HOME or HOME so compiler selection can be established",
                })
            },
            |home| Ok(resolve_cargo_home(workspace, &home).join(".cargo")),
        )
}

/// Resolve Cargo home against the benchmark workspace when it is relative.
///
/// Cargo resolves a relative `CARGO_HOME` against the benchmark process's
/// working directory, not the helper's; using the workspace keeps the read
/// aligned with the tree being inventoried.
fn resolve_cargo_home(workspace: &Path, home: &str) -> PathBuf {
    let home_path = Path::new(home);
    if home_path.is_absolute() {
        return home_path.to_path_buf();
    }
    let absolute_workspace =
        std::path::absolute(workspace).unwrap_or_else(|_| workspace.to_path_buf());

    absolute_workspace.join(home_path)
}

/// Return `true` when the Cargo configuration Cargo would read selects a
/// compiler.
///
/// When both filenames exist Cargo reads `config` only, so a `config.toml`
/// that Cargo ignores must not reject the inventory.
fn cargo_config_sets_rustc(directory: &Path) -> Result<bool, BaselineError> {
    let legacy = directory.join("config");
    if legacy.exists() {
        return config_sets_rustc(&legacy);
    }

    config_sets_rustc(&directory.join("config.toml"))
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

#[cfg(test)]
mod tests {
    //! Tests for compiler-override detection.

    use mockable::MockEnv;
    use rstest::rstest;

    use super::compiler_override;
    use crate::ci::benchmark_baseline::BaselineError;

    /// An environment with no compiler overrides.
    fn clean_env() -> MockEnv {
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(|key| (key == "HOME").then(|| "/nonexistent-cargo-home".to_owned()));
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

    /// Return whether an override in `home_key`'s configuration is detected.
    fn home_config_override(home_key: &'static str, config_relative: &str) -> bool {
        use std::fs;

        let home = tempfile::TempDir::new().expect("temporary home");
        let config = home.path().join(config_relative);
        fs::create_dir_all(config.parent().expect("config parent"))
            .expect("configuration directory must be created");
        fs::write(&config, "[build]\nrustc = \"custom-rustc\"\n")
            .expect("configuration must be written");
        let home_path = home.path().to_path_buf();
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(move |key| (key == home_key).then(|| home_path.display().to_string()));
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        compiler_override(workspace.path(), &env).expect("the override check must run")
    }

    #[test]
    fn a_default_cargo_home_override_is_detected() {
        assert!(home_config_override("HOME", ".cargo/config"));
    }

    #[test]
    fn an_explicit_cargo_home_override_is_detected() {
        assert!(home_config_override("CARGO_HOME", "config.toml"));
    }

    #[test]
    fn a_relative_cargo_home_is_resolved_against_the_workspace() {
        use std::fs;

        let workspace = tempfile::TempDir::new().expect("temporary workspace");
        let config = workspace.path().join("cargo-home");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(config.join("config"), "[build]\nrustc = \"custom-rustc\"\n")
            .expect("configuration must be written");
        // The helper's own working directory is this repository, which has no
        // `cargo-home`, so only workspace-relative resolution can find it.
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(|key| (key == "CARGO_HOME").then(|| "cargo-home".to_owned()));

        assert!(compiler_override(workspace.path(), &env).expect("the check must run"));
    }

    #[rstest]
    #[case::rustc("[build]\nrustc = \"custom-rustc\"\n")]
    #[case::malformed("[build")]
    fn a_shadowed_config_toml_is_ignored(#[case] shadowed: &str) {
        use std::fs;

        let workspace = tempfile::TempDir::new().expect("temporary workspace");
        let config = workspace.path().join(".cargo");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(config.join("config"), "[build]\nrustflags = []\n")
            .expect("the preferred configuration must be written");
        fs::write(config.join("config.toml"), shadowed)
            .expect("the shadowed configuration must be written");

        assert!(
            !compiler_override(workspace.path(), &clean_env())
                .expect("a shadowed file must be ignored")
        );
    }

    #[test]
    fn a_relative_home_is_resolved_against_the_workspace() {
        use std::fs;

        let workspace = tempfile::TempDir::new().expect("temporary workspace");
        let config = workspace.path().join("home").join(".cargo");
        fs::create_dir_all(&config).expect("configuration directory must be created");
        fs::write(config.join("config"), "[build]\nrustc = \"custom-rustc\"\n")
            .expect("configuration must be written");
        let mut env = MockEnv::new();
        env.expect_string()
            .returning(|key| (key == "HOME").then(|| "home".to_owned()));

        assert!(compiler_override(workspace.path(), &env).expect("the check must run"));
    }

    #[test]
    fn an_empty_cargo_home_uses_the_default_home() {
        use std::fs;

        let home = tempfile::TempDir::new().expect("temporary home");
        let config = home.path().join(".cargo");
        fs::create_dir(&config).expect("configuration directory must be created");
        fs::write(config.join("config"), "[build]\nrustc = \"custom-rustc\"\n")
            .expect("configuration must be written");
        let home_path = home.path().to_path_buf();
        let mut env = MockEnv::new();
        env.expect_string().returning(move |key| match key {
            "CARGO_HOME" => Some(String::new()),
            "HOME" => Some(home_path.display().to_string()),
            _ => None,
        });
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        assert!(compiler_override(workspace.path(), &env).expect("the check must run"));
    }

    #[test]
    fn an_undeterminable_cargo_home_fails_closed() {
        let mut env = MockEnv::new();
        env.expect_string().returning(|_| None);
        let workspace = tempfile::TempDir::new().expect("temporary workspace");

        let error = compiler_override(workspace.path(), &env)
            .expect_err("an unknown Cargo home must fail closed");

        assert!(matches!(error, BaselineError::ToolVersion { .. }));
        assert!(error.to_string().contains("Cargo home"), "{error}");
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
