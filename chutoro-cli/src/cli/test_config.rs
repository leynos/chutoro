//! Unit tests for layered CLI configuration.
//!
//! Every case injects its discovery and merge sources. No test reads or mutates
//! the process environment, so the matrix can run concurrently.

use std::io;
use std::path::Path;
use std::sync::Arc;

use cap_std::{ambient_authority, fs::Dir};
use clap::{ArgMatches, CommandFactory, FromArgMatches};
use ortho_config::MapEnv;
use rstest::{fixture, rstest};
use tempfile::TempDir;

use super::{Cli, CliError, ResolvedRunSettings, resolve_run_settings_with_sources};

/// File body used by the presence matrix: every value differs from the
/// environment and command-line cases.
const MATRIX_FILE: &str = "[cmds.run]\nmin_cluster_size = 6\nmax_bytes = \"6K\"\n";

/// Value the matrix writes to the environment layer.
const MATRIX_ENV_SIZE: &str = "7K";

/// Value the matrix passes on the command line.
const MATRIX_CLI_SIZE: &str = "8K";

/// Create an isolated project directory for one case.
#[fixture]
pub(super) fn project_dir() -> io::Result<TempDir> {
    TempDir::new()
}

/// Parse `args` into the CLI value and its clap match tree.
fn cli_and_matches(args: &[&str]) -> (Cli, ArgMatches) {
    let matches = Cli::command()
        .try_get_matches_from(args)
        .expect("valid CLI arguments must parse");
    let cli = Cli::from_arg_matches(&matches).expect("matches must yield a CLI");
    (cli, matches)
}

/// Build an environment source whose home and XDG locations sit under `dir`.
pub(super) fn project_env(dir: &TempDir) -> MapEnv {
    MapEnv::new()
        .with_current_dir(dir.path())
        .with_var("HOME", dir.path().join("home"))
        .with_var("XDG_CONFIG_HOME", dir.path().join("xdg"))
        .with_var("XDG_CONFIG_DIRS", dir.path().join("xdg-dirs"))
}

/// Resolve settings with the project directory as both base and working
/// directory.
pub(super) fn resolve(
    args: &[&str],
    dir: &TempDir,
    env: MapEnv,
) -> Result<ResolvedRunSettings, CliError> {
    let (cli, matches) = cli_and_matches(args);
    let shared_env = Arc::new(env);
    resolve_run_settings_with_sources(&cli, &matches, dir.path(), &shared_env)
}

/// Open the parent capability and file name for a configuration path.
fn config_target(path: &Path) -> (Dir, std::ffi::OsString) {
    let parent = path
        .parent()
        .expect("configuration path must have a parent");
    let name = path
        .file_name()
        .expect("configuration path must have a file name")
        .to_os_string();
    let dir = Dir::open_ambient_dir(parent, ambient_authority())
        .expect("configuration parent must be opened");
    (dir, name)
}

/// Write `body` to `path`.
pub(super) fn write_config(path: &Path, body: &str) {
    let (dir, name) = config_target(path);
    dir.write(name, body)
        .expect("configuration file must be written");
}

/// Remove a configuration file staged inside its parent directory.
pub(super) fn remove_config(path: &Path) {
    let (dir, name) = config_target(path);
    dir.remove_file(name)
        .expect("configuration file must be removable");
}

/// A text invocation with optional run-level flags.
fn text_args(cli_size: bool) -> Vec<&'static str> {
    let mut args = vec!["chutoro", "run"];
    if cli_size {
        args.extend(["--min-cluster-size", "8", "--max-bytes", MATRIX_CLI_SIZE]);
    }
    args.extend(["text", "words.txt"]);
    args
}

/// Return the highest-precedence present value, or `fallback` when none is
/// present.
fn highest_present<T>(file: Option<T>, env: Option<T>, cli: Option<T>, fallback: T) -> T {
    cli.or(env).or(file).unwrap_or(fallback)
}

#[rstest]
fn precedence_matrix_uses_highest_present_source(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[values(false, true)] file_present: bool,
    #[values(false, true)] env_present: bool,
    #[values(false, true)] cli_present: bool,
) {
    let dir = dir_result.expect("temporary directory must be created");
    if file_present {
        write_config(&dir.path().join(".chutoro.toml"), MATRIX_FILE);
    }
    let mut env = project_env(&dir);
    if env_present {
        env = env
            .with_var("CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE", "7")
            .with_var("CHUTORO_CMDS_RUN_MAX_BYTES", MATRIX_ENV_SIZE);
    }

    let settings = resolve(&text_args(cli_present), &dir, env).expect("layers must merge");
    let expected_min = highest_present(
        file_present.then_some(6_usize),
        env_present.then_some(7_usize),
        cli_present.then_some(8_usize),
        5,
    );
    let expected_max = highest_present(
        file_present.then_some(Some(6_u64 * 1024)),
        env_present.then_some(Some(7_u64 * 1024)),
        cli_present.then_some(Some(8_u64 * 1024)),
        None::<u64>,
    );

    assert_eq!(settings.min_cluster_size, expected_min);
    assert_eq!(settings.max_bytes, expected_max);
}

#[rstest]
fn explicit_cli_value_equal_to_default_wins(#[from(project_dir)] dir_result: io::Result<TempDir>) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        "[cmds.run]\nmin_cluster_size = 7\n",
    );

    let settings = resolve(
        &[
            "chutoro",
            "run",
            "--min-cluster-size",
            "5",
            "text",
            "words.txt",
        ],
        &dir,
        project_env(&dir),
    )
    .expect("explicit default must merge");

    assert_eq!(settings.min_cluster_size, 5);
}

#[rstest]
fn discovery_merges_home_xdg_and_project_in_order(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let home_config = dir.path().join("home").join(".chutoro.toml");
    let xdg_config = dir.path().join("xdg").join("chutoro").join("config.toml");
    let project_config = dir.path().join(".chutoro.toml");
    let project = Dir::open_ambient_dir(dir.path(), ambient_authority())
        .expect("project directory must be opened");
    project
        .create_dir_all("home")
        .expect("home directory must be created");
    project
        .create_dir_all("xdg/chutoro")
        .expect("XDG directory must be created");
    write_config(&home_config, "[cmds.run]\nmin_cluster_size = 6\n");
    write_config(&xdg_config, "[cmds.run]\nmin_cluster_size = 7\n");
    write_config(&project_config, "[cmds.run]\nmin_cluster_size = 8\n");

    let project_settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("discovered files must merge");
    assert_eq!(project_settings.min_cluster_size, 8);

    remove_config(&project_config);
    let xdg_settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("XDG file must remain");
    assert_eq!(xdg_settings.min_cluster_size, 7);

    remove_config(&xdg_config);
    let home_settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("home file must remain");
    assert_eq!(home_settings.min_cluster_size, 6);
}

#[rstest]
#[case::malformed("[cmds.run\n")]
#[case::unknown_suffix("[cmds.run]\nmax_bytes = \"nope\"\n")]
#[case::negative("[cmds.run]\nmax_bytes = -1\n")]
fn invalid_file_is_a_configuration_error(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] body: &str,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(&dir.path().join(".chutoro.toml"), body);

    let error = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect_err("invalid configuration must fail");
    assert!(matches!(error, CliError::Config { .. }));
}

#[rstest]
fn invalid_environment_value_is_a_configuration_error(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let env = project_env(&dir).with_var("CHUTORO_CMDS_RUN_MAX_BYTES", "nope");

    let error = resolve(&["chutoro", "run", "text", "words.txt"], &dir, env)
        .expect_err("invalid environment value must fail");
    assert!(matches!(error, CliError::Config { .. }));
}

#[rstest]
fn unknown_keys_are_ignored(#[from(project_dir)] dir_result: io::Result<TempDir>) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        "[cmds.run]\nmin_cluster_size = 6\nfuture_key = true\n",
    );

    let settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("unknown keys must be tolerated");
    assert_eq!(settings.min_cluster_size, 6);
}

#[rstest]
fn unselected_source_settings_do_not_affect_a_run(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        "[cmds.text]\nname = []\n",
    );

    let settings = resolve(
        &[
            "chutoro",
            "run",
            "parquet",
            "vectors.parquet",
            "--column",
            "features",
        ],
        &dir,
        project_env(&dir),
    )
    .expect("an invalid text section must not fail a Parquet run");
    assert_eq!(settings.source_name, None);

    let error = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect_err("the selected text section must reject the invalid name");
    assert!(matches!(error, CliError::Config { .. }));
}

#[rstest]
fn max_bytes_accepts_suffixes_from_every_source(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        "[cmds.run]\nmax_bytes = \"2G\"\n",
    );
    let file_settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("file suffix must parse");
    assert_eq!(file_settings.max_bytes, Some(2 * 1024 * 1024 * 1024));

    let env = project_env(&dir).with_var("CHUTORO_CMDS_RUN_MAX_BYTES", "3M");
    let env_settings = resolve(&["chutoro", "run", "text", "words.txt"], &dir, env)
        .expect("environment suffix must parse");
    assert_eq!(env_settings.max_bytes, Some(3 * 1024 * 1024));

    let cli_settings = resolve(
        &["chutoro", "run", "--max-bytes", "4K", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("command-line suffix must parse");
    assert_eq!(cli_settings.max_bytes, Some(4 * 1024));
}

/// One source subcommand's namespace, operands, and environment key.
pub(super) struct SourceCase {
    /// Clap subcommand name.
    pub(super) command: &'static str,
    /// Positional and source-specific command-line operands.
    pub(super) operands: &'static [&'static str],
    /// Environment variable that overrides the source name.
    pub(super) env_key: &'static str,
}

#[rstest]
#[case::parquet(SourceCase {
    command: "parquet",
    operands: &["vectors.parquet", "--column", "features"],
    env_key: "CHUTORO_CMDS_PARQUET_NAME",
})]
#[case::text(SourceCase {
    command: "text",
    operands: &["words.txt"],
    env_key: "CHUTORO_CMDS_TEXT_NAME",
})]
fn source_name_uses_highest_present_source(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: SourceCase,
    #[values(0_u8, 1, 2, 3, 4, 5, 6, 7)] presence: u8,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let file_present = presence & 1 != 0;
    let env_present = presence & 2 != 0;
    let cli_present = presence & 4 != 0;

    if file_present {
        write_config(
            &dir.path().join(".chutoro.toml"),
            &format!("[cmds.{}]\nname = \"file-name\"\n", case.command),
        );
    }
    let mut env = project_env(&dir);
    if env_present {
        env = env.with_var(case.env_key, "env-name");
    }

    let mut args = vec!["chutoro", "run", case.command];
    args.extend(case.operands);
    if cli_present {
        args.extend(["--name", "cli-name"]);
    }

    let settings = resolve(&args, &dir, env).expect("source layers must merge");
    let expected = if cli_present {
        Some("cli-name")
    } else if env_present {
        Some("env-name")
    } else if file_present {
        Some("file-name")
    } else {
        None
    };
    assert_eq!(settings.source_name.as_deref(), expected);
}
