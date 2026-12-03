//! Collect, normalize, and report runner-placement telemetry.
//!
//! The binary is the adapter around the pure `ci::ci_telemetry` module. It
//! reads bounded files and the GitHub environment, never executes artefact
//! content, and prints stable JSON Lines or TSV for the collector workflow
//! and the `make ci-telemetry-series` target.
//!
//! Subcommands are `normalize`, `health`, `missing`, and `series`; run with
//! `--help` for the usage line. Usage errors exit 2 and data errors exit 1.

mod args;
mod commands;
mod error;
mod io;

use std::ffi::OsString;
use std::io::Write as _;
use std::process::ExitCode;

use mockable::DefaultEnv;

fn main() -> ExitCode {
    init_tracing();
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            let mut stderr = std::io::stderr().lock();
            writeln!(stderr, "ci_telemetry: {error}").unwrap_or(());
            if matches!(&error, error::CliError::Usage(_)) {
                writeln!(stderr, "{}", args::USAGE).unwrap_or(());
            }
            ExitCode::from(error.exit_code())
        }
    }
}

/// Parse the invocation and dispatch it.
fn run() -> Result<u8, error::CliError> {
    let arguments: Vec<OsString> = std::env::args_os().skip(1).collect();
    let wants_help = arguments.iter().any(|argument| {
        argument
            .to_str()
            .is_some_and(|value| value == "--help" || value == "-h")
    });
    if wants_help {
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{}", args::USAGE).unwrap_or(());
        return Ok(0);
    }
    let parsed = args::Args::parse(arguments.into_iter())?;
    commands::run(&parsed, &DefaultEnv)
}

/// Initialize non-failing stderr tracing for the process.
fn init_tracing() {
    let _subscriber_init_result = tracing_subscriber::fmt()
        .with_target(false)
        .without_time()
        .with_writer(std::io::stderr)
        .try_init();
}
