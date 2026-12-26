//! Command implementations and argument parsing for the chutoro CLI.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chutoro_core::{Chutoro, ChutoroBuilder, ChutoroError, DataSource};
use chutoro_providers_dense::{DenseMatrixProvider, DenseMatrixProviderError};
use chutoro_providers_text::{TextProvider, TextProviderError};
use clap::{ArgAction, Args, Parser, Subcommand, ValueEnum};
use ortho_config::OrthoError;
use thiserror::Error;
use tracing::{info, instrument};

use super::config::ResolvedRunSettings;
use super::source_label::{derive_data_source_name, path_label};
use super::summary::ExecutionSummary;

pub(super) use super::config::parse_byte_size;

/// Default minimum number of items retained in a cluster.
pub(crate) const DEFAULT_MIN_CLUSTER_SIZE: usize = 5;

/// Top-level CLI options parsed by [`clap`].
#[derive(Debug, Parser, Clone)]
#[command(name = "chutoro", about = "Execute the chutoro clustering pipeline.")]
pub struct Cli {
    /// Command to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Supported CLI commands.
#[derive(Debug, Subcommand, Clone)]
pub enum Command {
    /// Execute the clustering pipeline.
    Run(RunCommand),
}

impl Command {
    /// Return the command name used in tracing fields.
    const fn name(&self) -> &'static str {
        match self {
            Self::Run(_) => "run",
        }
    }
}

/// Options accepted by the `run` command.
#[derive(Debug, Args, Clone)]
pub struct RunCommand {
    /// Minimum number of items per cluster.
    #[arg(
        long = "min-cluster-size",
        default_value_t = DEFAULT_MIN_CLUSTER_SIZE,
        value_parser = clap::value_parser!(usize),
    )]
    pub min_cluster_size: usize,

    /// Allow the whole dataset to be returned as one cluster.
    ///
    /// `--allow-single-cluster=false` overrides a configured `true`.
    #[arg(
        long = "allow-single-cluster",
        default_value_t = false,
        action = ArgAction::Set,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
    )]
    pub allow_single_cluster: bool,

    /// Maximum estimated memory (in bytes) allowed for the pipeline.
    ///
    /// Supports human-readable suffixes: K, M, G, T (case-insensitive).
    /// Example: `--max-bytes 2G` or `--max-bytes 2147483648`.
    #[arg(long = "max-bytes", value_parser = parse_byte_size)]
    pub max_bytes: Option<u64>,

    /// Data source configuration.
    #[command(subcommand)]
    pub source: RunSource,
}

/// Input data sources supported by the CLI.
#[derive(Debug, Subcommand, Clone)]
pub enum RunSource {
    /// Execute against a Parquet file containing a `FixedSizeList<Float32, D>` column.
    Parquet(ParquetArgs),
    /// Execute against a UTF-8 text corpus, one string per line.
    Text(TextArgs),
}

impl RunSource {
    /// Return the source kind used in tracing fields.
    const fn kind(&self) -> &'static str {
        match self {
            Self::Parquet(_) => "parquet",
            Self::Text(_) => "text",
        }
    }
}

/// Parquet ingestion arguments.
#[derive(Debug, Args, Clone)]
pub struct ParquetArgs {
    /// Path to the Parquet file containing feature vectors.
    pub path: PathBuf,

    /// Column containing `FixedSizeList<Float32, D>` rows.
    #[arg(long)]
    pub column: String,

    /// Override name for the data source (defaults to the file name).
    #[arg(long)]
    pub name: Option<String>,
}

/// Text ingestion arguments.
#[derive(Debug, Args, Clone)]
pub struct TextArgs {
    /// Path to a UTF-8 text file with one string per line.
    pub path: PathBuf,

    /// Distance metric to use when comparing lines.
    #[arg(long, value_enum, default_value_t = TextMetric::Levenshtein)]
    pub metric: TextMetric,

    /// Override name for the data source (defaults to the file name).
    #[arg(long)]
    pub name: Option<String>,
}

/// Supported text metrics.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TextMetric {
    /// Compute Levenshtein edit distance between lines.
    Levenshtein,
}

impl TextMetric {
    /// Return the metric name used by tracing and diagnostics.
    const fn label(self) -> &'static str {
        match self {
            Self::Levenshtein => "levenshtein",
        }
    }
}

/// Errors surfaced while executing CLI commands.
#[derive(Debug, Error)]
pub enum CliError {
    /// File I/O failed while loading an input source.
    #[error("failed to open `{path}`: {source}")]
    Io {
        /// Path that triggered the failure.
        path: PathBuf,
        /// Underlying operating system error.
        #[source]
        source: io::Error,
    },
    /// Dense matrix ingestion failed.
    #[error(transparent)]
    Dense(#[from] DenseMatrixProviderError),
    /// Text ingestion failed.
    #[error(transparent)]
    Text(#[from] TextProviderError),
    /// Core orchestration failed.
    #[error(transparent)]
    Core(#[from] ChutoroError),
    /// Configuration discovery or merging failed.
    #[error("failed to load configuration: {cause}")]
    Config {
        /// Underlying `OrthoConfig` failure.
        #[from]
        cause: Arc<OrthoError>,
    },
    /// The parsed clap tree did not contain the selected run subcommand.
    #[error("internal error: clap did not produce matches for the selected subcommand")]
    CliTreeMismatch,
}

/// Executes the CLI command represented by `cli`.
///
/// # Errors
/// Returns [`CliError`] when parsing or execution fails.
///
/// # Examples
/// ```
/// # use std::error::Error;
/// # use chutoro_cli::cli::{Cli, Command, RunCommand, RunSource, TextArgs, TextMetric, run_cli};
/// # use tempfile::NamedTempFile;
/// #
/// # fn main() -> Result<(), Box<dyn Error>> {
/// let file = NamedTempFile::new()?;
/// std::fs::write(file.path(), "alpha\nbeta\n")?;
/// let cli = Cli {
///     command: Command::Run(RunCommand {
///         min_cluster_size: 1,
///         allow_single_cluster: false,
///         max_bytes: None,
///         source: RunSource::Text(TextArgs {
///             path: file.path().to_path_buf(),
///             metric: TextMetric::Levenshtein,
///             name: None,
///         }),
///     }),
/// };
/// let summary = run_cli(cli)?;
/// assert_eq!(summary.result.assignments().len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn run_cli(cli: Cli) -> Result<ExecutionSummary, CliError> {
    let settings = ResolvedRunSettings::from_cli(&cli);
    run_cli_with_settings(cli, settings)
}

/// Execute the CLI command using settings resolved from every configuration
/// layer.
///
/// The binary resolves settings with
/// [`crate::cli::resolve_run_settings`] before calling this function. The
/// CLI-only [`run_cli`] wrapper exists for direct library callers and tests.
///
/// # Errors
/// Returns [`CliError`] when the command fails.
///
/// # Examples
/// ```
/// # use std::error::Error;
/// # use chutoro_cli::cli::{
/// #     Cli, Command, ResolvedRunSettings, RunCommand, RunSource, TextArgs, TextMetric,
/// #     run_cli_with_settings,
/// # };
/// # use tempfile::NamedTempFile;
/// #
/// # fn main() -> Result<(), Box<dyn Error>> {
/// let file = NamedTempFile::new()?;
/// std::fs::write(file.path(), "alpha\nbeta\n")?;
/// let cli = Cli {
///     command: Command::Run(RunCommand {
///         min_cluster_size: 1,
///         allow_single_cluster: false,
///         max_bytes: None,
///         source: RunSource::Text(TextArgs {
///             path: file.path().to_path_buf(),
///             metric: TextMetric::Levenshtein,
///             name: None,
///         }),
///     }),
/// };
/// let settings = ResolvedRunSettings {
///     min_cluster_size: 1,
///     allow_single_cluster: false,
///     max_bytes: None,
///     source_name: Some("words".into()),
/// };
/// let summary = run_cli_with_settings(cli, settings)?;
/// assert_eq!(summary.data_source, "words");
/// # Ok(())
/// # }
/// ```
#[instrument(
    name = "cli.run",
    err,
    skip(cli, settings),
    fields(command = %cli.command.name())
)]
pub fn run_cli_with_settings(
    cli: Cli,
    settings: ResolvedRunSettings,
) -> Result<ExecutionSummary, CliError> {
    match cli.command {
        Command::Run(run) => run_command_with_settings(run, settings),
    }
}

/// Execute the selected run subcommand with its CLI-only settings.
#[cfg(test)]
pub(super) fn run_command(command: RunCommand) -> Result<ExecutionSummary, CliError> {
    let settings = ResolvedRunSettings::from_run_command(&command);
    run_command_with_settings(command, settings)
}

/// Execute the selected run subcommand with resolved settings.
#[instrument(
    name = "cli.execute",
    err,
    skip(command, settings),
    fields(
        min_cluster_size = settings.min_cluster_size,
        allow_single_cluster = settings.allow_single_cluster,
        max_bytes = ?settings.max_bytes,
        source = %command.source.kind()
    ),
)]
pub(super) fn run_command_with_settings(
    command: RunCommand,
    settings: ResolvedRunSettings,
) -> Result<ExecutionSummary, CliError> {
    let mut builder = ChutoroBuilder::new()
        .with_min_cluster_size(settings.min_cluster_size)
        .with_allow_single_cluster(settings.allow_single_cluster);
    if let Some(bytes) = settings.max_bytes {
        builder = builder.with_max_bytes(bytes);
    }
    let chutoro = builder.build()?;

    let summary = match command.source {
        RunSource::Parquet(args) => run_parquet(&chutoro, args, settings.source_name)?,
        RunSource::Text(args) => run_text(&chutoro, args, settings.source_name)?,
    };

    info!(
        data_source = summary.data_source.as_str(),
        clusters = summary.result.cluster_count(),
        "command completed"
    );
    Ok(summary)
}

/// Load a Parquet source and execute the clustering pipeline.
#[instrument(
    name = "cli.run_parquet",
    err,
    skip(chutoro, args, source_name),
    fields(
        path = %path_label(&args.path),
        column = %args.column,
        override_name = %source_name.as_deref().unwrap_or("<derived>")
    ),
)]
pub(super) fn run_parquet(
    chutoro: &Chutoro,
    args: ParquetArgs,
    source_name: Option<String>,
) -> Result<ExecutionSummary, CliError> {
    let ParquetArgs { path, column, .. } = args;
    let chosen_name = derive_data_source_name(&path, source_name.as_deref());
    let provider = DenseMatrixProvider::try_from_parquet_path(chosen_name, &path, &column)?;
    execute_with_provider(chutoro, &provider)
}

/// Load a text source and execute the clustering pipeline.
#[instrument(
    name = "cli.run_text",
    err,
    skip(chutoro, args, source_name),
    fields(
        path = %path_label(&args.path),
        metric = args.metric.label(),
        override_name = %source_name.as_deref().unwrap_or("<derived>")
    ),
)]
pub(super) fn run_text(
    chutoro: &Chutoro,
    args: TextArgs,
    source_name: Option<String>,
) -> Result<ExecutionSummary, CliError> {
    let TextArgs { path, metric, .. } = args;
    let chosen_name = derive_data_source_name(&path, source_name.as_deref());
    let reader = open_text_reader(&path)?;
    let provider = match metric {
        TextMetric::Levenshtein => TextProvider::try_from_reader(chosen_name, reader)?,
    };
    execute_with_provider(chutoro, &provider)
}

/// Open a text source while retaining the path in any I/O error.
#[instrument(
    name = "cli.open_text_reader",
    err,
    skip(path),
    fields(path = %path_label(path))
)]
pub(super) fn open_text_reader(path: &Path) -> Result<BufReader<File>, CliError> {
    let file = File::open(path).map_err(|source| CliError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(BufReader::new(file))
}

/// Run the clustering pipeline for a data-source provider.
fn execute_with_provider<D>(chutoro: &Chutoro, provider: &D) -> Result<ExecutionSummary, CliError>
where
    D: DataSource + Sync,
{
    let result = chutoro.run(provider)?;
    Ok(ExecutionSummary {
        data_source: provider.name().to_owned(),
        result,
    })
}
