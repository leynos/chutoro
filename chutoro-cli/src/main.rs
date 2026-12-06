//! CLI entry point for executing the chutoro CPU clustering pipeline.
//!
//! Parses command-line arguments with clap, executes the clustering pipeline,
//! renders the summary to stdout, and maps errors to
//! appropriate exit codes. Logging is initialized eagerly so subsequent
//! operations can emit structured diagnostics via `tracing`.

use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{CommandFactory, FromArgMatches};

use chutoro_cli::{
    cli::{Cli, CliError, render_summary, resolve_run_settings, run_cli_with_settings},
    logging::{self, LoggingError},
};
use tracing::error;

/// Parse CLI arguments, resolve configuration, execute the command, render the
/// summary, and flush the output stream.
fn try_main() -> Result<()> {
    // Parse through the match tree so configuration can distinguish an
    // explicit command-line value from a clap default. `get_matches` keeps
    // clap's successful help exit and its parse-failure status.
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).context("failed to parse command-line arguments")?;
    let settings =
        resolve_run_settings(&cli, &matches).context("failed to resolve configuration")?;
    let summary = run_cli_with_settings(cli, settings).context("failed to execute command")?;
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    render_summary(&summary, &mut writer).context("failed to render summary")?;
    writer.flush().context("failed to flush output")?;
    Ok(())
}

fn main() -> ExitCode {
    if let Err(err) = logging::init_logging() {
        report_logging_init_error(&err);
        return ExitCode::FAILURE;
    }

    if let Err(err) = try_main() {
        let (code, data_source_code) = err
            .chain()
            .find_map(|cause| {
                // Downcast each cause so context layers do not obscure `CliError`
                // instances that carry structured codes.
                let error_cause: &(dyn std::error::Error + 'static) = cause;
                error_cause
                    .downcast_ref::<CliError>()
                    .and_then(|cli_error| match cli_error {
                        CliError::Core(core) => Some((Some(core.code()), core.data_source_code())),
                        _ => None,
                    })
            })
            .unwrap_or((None, None));

        // `anyhow::Error`'s plain `Display` prints only the outermost context.
        // Configuration failures need the cause chain so the diagnostic names
        // the file or invalid value; every pre-existing failure keeps its old
        // single-context rendering.
        let is_configuration_failure = err.chain().any(|cause| {
            let error_cause: &(dyn std::error::Error + 'static) = cause;
            error_cause
                .downcast_ref::<CliError>()
                .is_some_and(|cli_error| matches!(cli_error, CliError::Config { .. }))
        });
        let rendered_error = if is_configuration_failure {
            format!("{err:#}")
        } else {
            err.to_string()
        };

        error!(
            error = %rendered_error,
            code = ?code.map(chutoro_core::ChutoroErrorCode::as_str),
            data_source_code = ?data_source_code.map(chutoro_core::DataSourceErrorCode::as_str),
            "command execution failed"
        );
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

/// Emit a fallback diagnostic to stderr when tracing initialization fails.
#[expect(
    clippy::print_stderr,
    reason = "Emit one-off diagnostic before tracing is initialized"
)]
fn report_logging_init_error(err: &LoggingError) {
    eprintln!("failed to initialize logging: {err}");
}
