//! Layered configuration for the chutoro CLI.
//!
//! The command-line surface stays in the `commands` module. This module owns the
//! `OrthoConfig`-derived settings types, the shared byte-size parser, and the
//! resolution entry points that merge built-in defaults, TOML configuration
//! files, `CHUTORO_CMDS_*` environment variables, and explicit command-line
//! values. The result is a plain [`ResolvedRunSettings`] value; the clustering
//! domain never depends on `OrthoConfig`.

use std::path::Path;
use std::sync::Arc;

use clap::{ArgAction, ArgMatches, Parser};
use ortho_config::{
    EnvSource, OrthoConfig, ProcessEnv, ScanEnvSource, SharedScanEnvSource, SubcommandCliMatches,
    SubcommandFileContext, load_and_merge_subcommand_for_with_matches_with_sources_at,
};
use serde::{Deserialize, Serialize};

use super::byte_size::ByteSize;
use super::commands::{Cli, CliError, Command, DEFAULT_MIN_CLUSTER_SIZE, RunCommand, RunSource};
use super::name_de::deserialize_name;
use super::name_env::{NameMerge, NamedSource, explicit_source_name, merge_source_name};

pub(crate) use super::byte_size::parse_byte_size;

/// Name of the `run` subcommand's configuration namespace.
///
/// `OrthoConfig` scopes subcommand values below `CMDS_`, so the loader reads
/// `CHUTORO_CMDS_*` and leaves controls such as `CHUTORO_LOG_FORMAT` alone.
const RUN_COMMAND: &str = "run";

/// Name of the Parquet subcommand's configuration namespace.
const PARQUET_COMMAND: &str = "parquet";

/// Name of the text subcommand's configuration namespace.
const TEXT_COMMAND: &str = "text";

/// Environment variable carrying the Parquet source-name override.
pub(super) const PARQUET_NAME_ENV: &str = "CHUTORO_CMDS_PARQUET_NAME";

/// Environment variable carrying the text source-name override.
pub(super) const TEXT_NAME_ENV: &str = "CHUTORO_CMDS_TEXT_NAME";

/// Run-level settings shared by every data source.
///
/// The clap spelling mirrors the published `run` command so the match-aware
/// loader can consult the real `ArgMatches`. The structure is not used to parse
/// the command line; [`crate::cli::RunCommand`] remains its owner.
#[derive(Debug, Clone, Parser, Serialize, Deserialize, OrthoConfig)]
#[command(name = "run")]
#[ortho_config(prefix = "CHUTORO_")]
struct RunSettings {
    /// Minimum number of items retained in a cluster.
    #[arg(long = "min-cluster-size", default_value_t = DEFAULT_MIN_CLUSTER_SIZE)]
    #[ortho_config(cli_default_as_absent)]
    min_cluster_size: usize,

    /// Whether the whole dataset may be returned as one cluster.
    #[arg(
        long = "allow-single-cluster",
        default_value_t = false,
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
    )]
    #[ortho_config(cli_default_as_absent)]
    allow_single_cluster: bool,

    /// Maximum estimated memory allowed for the pipeline.
    #[arg(long = "max-bytes")]
    max_bytes: Option<ByteSize>,
}

impl Default for RunSettings {
    /// Mirror the clap defaults so the match-aware loader starts from the same
    /// values an invocation without flags would see.
    fn default() -> Self {
        Self {
            min_cluster_size: DEFAULT_MIN_CLUSTER_SIZE,
            allow_single_cluster: false,
            max_bytes: None,
        }
    }
}

impl RunSettings {
    /// Build the CLI layer from the parsed `run` command.
    fn from_cli(command: &RunCommand) -> Self {
        Self {
            min_cluster_size: command.min_cluster_size,
            allow_single_cluster: command.allow_single_cluster,
            max_bytes: command.max_bytes.map(ByteSize::new),
        }
    }
}

/// Parquet-specific configuration.
#[derive(Debug, Clone, Default, Parser, Serialize, Deserialize, OrthoConfig)]
#[command(name = "parquet")]
#[ortho_config(prefix = "CHUTORO_")]
struct ParquetSettings {
    /// Override name for the data source.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_name")]
    name: Option<String>,
}

impl ParquetSettings {
    /// Build the explicit layer from the CLI name or the raw environment name.
    const fn from_explicit(name: Option<String>) -> Self {
        Self { name }
    }
}

/// Text-specific configuration.
#[derive(Debug, Clone, Default, Parser, Serialize, Deserialize, OrthoConfig)]
#[command(name = "text")]
#[ortho_config(prefix = "CHUTORO_")]
struct TextSettings {
    /// Override name for the data source.
    #[arg(long)]
    #[serde(default, deserialize_with = "deserialize_name")]
    name: Option<String>,
}

impl TextSettings {
    /// Build the explicit layer from the CLI name or the raw environment name.
    const fn from_explicit(name: Option<String>) -> Self {
        Self { name }
    }
}

/// Effective run settings after every configuration layer has been merged.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ResolvedRunSettings {
    /// Minimum number of items retained in a cluster.
    pub min_cluster_size: usize,
    /// Whether the whole dataset may be returned as one cluster.
    pub allow_single_cluster: bool,
    /// Maximum estimated memory allowed for the pipeline, in bytes.
    pub max_bytes: Option<u64>,
    /// Effective data-source name override for the selected source.
    pub source_name: Option<String>,
}

impl ResolvedRunSettings {
    /// Build the CLI-only settings used by direct library callers.
    pub(crate) fn from_cli(cli: &Cli) -> Self {
        let Command::Run(command) = &cli.command;
        Self::from_run_command(command)
    }

    /// Build the CLI-only settings used by direct library callers.
    pub(crate) fn from_run_command(command: &RunCommand) -> Self {
        let source_name = match &command.source {
            RunSource::Parquet(args) => args.name.clone(),
            RunSource::Text(args) => args.name.clone(),
        };
        Self {
            min_cluster_size: command.min_cluster_size,
            allow_single_cluster: command.allow_single_cluster,
            max_bytes: command.max_bytes,
            source_name,
        }
    }
}

/// Resolve the effective run settings from the process environment and
/// discovered configuration files.
///
/// The binary calls this after clap has parsed the command line. Unit tests and
/// embedders that must not read process state call
/// [`resolve_run_settings_with_sources`] instead.
///
/// # Errors
/// Returns [`CliError::Config`] when a discovered file or environment value is
/// invalid, and [`CliError::CliTreeMismatch`] if `matches` does not contain the
/// subcommand selected by `cli`.
///
/// # Examples
/// ```no_run
/// use clap::{CommandFactory, FromArgMatches};
/// use chutoro_cli::cli::{Cli, resolve_run_settings};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let matches = Cli::command().try_get_matches_from([
///     "chutoro", "run", "text", "words.txt",
/// ])?;
/// let cli = Cli::from_arg_matches(&matches)?;
/// let settings = resolve_run_settings(&cli, &matches)?;
/// assert_eq!(settings.min_cluster_size, 5);
/// # Ok(())
/// # }
/// ```
pub fn resolve_run_settings(
    cli: &Cli,
    matches: &ArgMatches,
) -> Result<ResolvedRunSettings, CliError> {
    let env = Arc::new(ProcessEnv);
    resolve_run_settings_with_sources(cli, matches, Path::new("."), &env)
}

/// Resolve the effective run settings from injected discovery and merge
/// sources.
///
/// `base` is the project directory searched for `./.chutoro.toml`. The
/// environment source answers discovery lookups and supplies the
/// `CHUTORO_CMDS_*` merge layer; callers pinning a working directory through
/// [`ortho_config::MapEnv::with_current_dir`] keep the load hermetic.
///
/// # Errors
/// Returns [`CliError::Config`] when a discovered file or environment value is
/// invalid, and [`CliError::CliTreeMismatch`] if `matches` does not contain the
/// subcommand selected by `cli`.
///
/// # Examples
/// ```
/// use std::path::Path;
/// use std::sync::Arc;
/// use clap::{CommandFactory, FromArgMatches};
/// use chutoro_cli::cli::{Cli, resolve_run_settings_with_sources};
/// use ortho_config::MapEnv;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let matches = Cli::command().try_get_matches_from([
///     "chutoro", "run", "text", "words.txt",
/// ])?;
/// let cli = Cli::from_arg_matches(&matches)?;
/// let env = MapEnv::new()
///     .with_current_dir("/nonexistent/chutoro-project")
///     .with_var("HOME", "/nonexistent/chutoro-home")
///     .with_var("XDG_CONFIG_HOME", "/nonexistent/chutoro-xdg")
///     .with_var("XDG_CONFIG_DIRS", "/nonexistent/chutoro-xdg-dirs")
///     .with_var("CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE", "2");
/// let settings = resolve_run_settings_with_sources(
///     &cli,
///     &matches,
///     Path::new("/nonexistent/chutoro-project"),
///     &Arc::new(env),
/// )?;
/// assert_eq!(settings.min_cluster_size, 2);
/// # Ok(())
/// # }
/// ```
pub fn resolve_run_settings_with_sources<E>(
    cli: &Cli,
    matches: &ArgMatches,
    base: &Path,
    env: &Arc<E>,
) -> Result<ResolvedRunSettings, CliError>
where
    E: EnvSource + ScanEnvSource + 'static,
{
    let Command::Run(command) = &cli.command;
    let run_matches = selected_run_matches(cli, matches)?;

    let owned_env: Arc<E> = Arc::clone(env);
    let merge: SharedScanEnvSource = owned_env;
    let files = SubcommandFileContext::new(base, env.as_ref());

    let run_cli = RunSettings::from_cli(command);
    let run = load_and_merge_subcommand_for_with_matches_with_sources_at(
        &SubcommandCliMatches::new(&run_cli, run_matches),
        files,
        merge.clone(),
    )?;

    let source_name = match &command.source {
        RunSource::Parquet(args) => {
            let source_cli = ParquetSettings::from_explicit(explicit_source_name(
                args.name.as_ref(),
                env.as_ref(),
                PARQUET_NAME_ENV,
            ));
            merge_source_name(&source_cli, NameMerge { files, merge })?
        }
        RunSource::Text(args) => {
            let source_cli = TextSettings::from_explicit(explicit_source_name(
                args.name.as_ref(),
                env.as_ref(),
                TEXT_NAME_ENV,
            ));
            merge_source_name(&source_cli, NameMerge { files, merge })?
        }
    };

    Ok(ResolvedRunSettings {
        min_cluster_size: run.min_cluster_size,
        allow_single_cluster: run.allow_single_cluster,
        max_bytes: run.max_bytes.map(ByteSize::get),
        source_name,
    })
}

impl NamedSource for ParquetSettings {
    fn name(&self) -> Option<String> {
        self.name.clone()
    }
}

impl NamedSource for TextSettings {
    fn name(&self) -> Option<String> {
        self.name.clone()
    }
}

/// Return the clap matches for the `run` command after checking that its
/// selected source is present in the same tree.
fn selected_run_matches<'a>(
    cli: &Cli,
    matches: &'a ArgMatches,
) -> Result<&'a ArgMatches, CliError> {
    let Command::Run(command) = &cli.command;
    let run_matches = matches
        .subcommand_matches(RUN_COMMAND)
        .ok_or(CliError::CliTreeMismatch)?;
    match &command.source {
        RunSource::Parquet(_) => run_matches.subcommand_matches(PARQUET_COMMAND),
        RunSource::Text(_) => run_matches.subcommand_matches(TEXT_COMMAND),
    }
    .ok_or(CliError::CliTreeMismatch)?;
    Ok(run_matches)
}
