//! Command-line interface orchestration for the chutoro CPU pipeline.
//!
//! The CLI currently offers a minimal `run` command that loads either a Parquet
//! dense matrix or a line-based UTF-8 text corpus and executes the CPU
//! clustering pipeline.

mod byte_size;
mod commands;
mod config;
mod name_de;
mod name_env;
mod source_label;
mod summary;

pub use commands::{
    Cli, CliError, Command, ParquetArgs, RunCommand, RunSource, TextArgs, TextMetric, run_cli,
    run_cli_with_settings,
};
pub use config::{ResolvedRunSettings, resolve_run_settings, resolve_run_settings_with_sources};
pub use summary::{ExecutionSummary, render_summary};

#[cfg(test)]
mod test_config;

#[cfg(test)]
mod test_config_scalars;

#[cfg(test)]
mod tests;
