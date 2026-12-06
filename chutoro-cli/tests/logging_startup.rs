//! Process-level checks for the CLI's logging start-up.
//!
//! Logging is installed once per process, so only a freshly spawned binary
//! shows what an operator sees on `stderr` before any command runs.

use std::{
    io::{self, Write},
    process::{Command, Output},
};

/// Text corpus the `run text` command clusters without external fixtures.
const CORPUS: &[u8] = b"alpha\nbeta\ngamma\n";

/// Message the CLI emits once a command has completed.
const COMPLETION_EVENT: &str = "command completed";

/// Diagnostic printed when logging initialization finds a taken global slot.
const CONFLICT_WARNING: &str = "structured logging already configured";

/// Remove ANSI control sequences so span names match without colour codes.
fn strip_ansi(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '\u{1b}' && characters.peek() == Some(&'[') {
            characters.next();
            skip_csi_parameters(&mut characters);
        } else {
            cleaned.push(character);
        }
    }
    cleaned
}

/// Consume a CSI sequence's parameter and intermediate bytes.
fn skip_csi_parameters(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for next in characters.by_ref() {
        if ('@'..='~').contains(&next) {
            break;
        }
    }
}

/// Run the CLI binary Cargo built for this package with `args` and `envs`.
///
/// The child starts with a cleared environment and an isolated home and XDG
/// tree, so neither the host's logging settings nor a developer's
/// `.chutoro.toml` can reach the case.
fn run_cli_with_env(args: &[&str], envs: &[(&str, &str)]) -> io::Result<Output> {
    let sandbox = tempfile::tempdir()?;
    let home = sandbox.path().join("home");
    let xdg = sandbox.path().join("xdg");
    let xdg_dirs = sandbox.path().join("xdg-dirs");

    Command::new(env!("CARGO_BIN_EXE_chutoro-cli"))
        .args(args)
        .current_dir(sandbox.path())
        .env_clear()
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("XDG_CONFIG_DIRS", &xdg_dirs)
        .envs(envs.iter().copied())
        .output()
}

/// Run the CLI binary Cargo built for this package with `args`.
fn run_cli(args: &[&str]) -> io::Result<Output> {
    run_cli_with_env(args, &[])
}

/// Run the `text` command over [`CORPUS`] with the supplied logging settings.
fn run_corpus(envs: &[(&str, &str)]) -> io::Result<Output> {
    let mut corpus = tempfile::NamedTempFile::new()?;
    corpus.write_all(CORPUS)?;
    corpus.flush()?;
    let path = corpus.path().to_string_lossy().into_owned();
    let args = [
        "run",
        "--min-cluster-size",
        "1",
        "text",
        path.as_str(),
        "--metric",
        "levenshtein",
    ];
    run_cli_with_env(&args, envs)
}

/// Assert that `output` completed successfully and return its diagnostics.
///
/// Checking the exit status here keeps every test in this module focused on
/// the content it cares about; a crashed process otherwise surfaces as a
/// puzzling content assertion rather than a clear status failure.
fn stderr_of_successful_run(output: &Output) -> String {
    assert!(
        output.status.success(),
        "the chutoro-cli binary should exit successfully"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Assert that the process reported no logging conflict on `stderr`.
fn assert_no_logging_conflict(stderr: &str) {
    assert!(
        !stderr.contains(CONFLICT_WARNING),
        "unexpected logging conflict on stderr: {stderr}"
    );
}

/// A standalone process owns both the `tracing` dispatcher and the `log`
/// bridge, so start-up must not report a conflict with another logger.
#[test]
fn help_starts_without_a_logging_conflict_warning() {
    let stderr = stderr_of_successful_run(
        &run_cli(&["--help"]).expect("the chutoro-cli binary should start"),
    );

    assert_no_logging_conflict(&stderr);
}

/// A completed command must report its event on `stderr`, which proves the
/// subscriber is installed and honours `RUST_LOG` instead of merely staying
/// quiet.
#[test]
fn a_completed_run_logs_its_event() {
    let stderr = stderr_of_successful_run(
        &run_corpus(&[("RUST_LOG", "info")]).expect("the chutoro-cli binary should start"),
    );

    assert!(
        stderr.contains(COMPLETION_EVENT),
        "expected the completion event on stderr: {stderr}"
    );
    let plain = strip_ansi(&stderr);
    assert!(
        plain.contains("cli.run{command=run}"),
        "expected the cli.run span on stderr: {plain}"
    );
    assert_no_logging_conflict(&stderr);
}

/// Selecting JSON output must produce the same event as structured data,
/// which proves `CHUTORO_LOG_FORMAT` reaches the installed formatter.
#[test]
fn a_completed_run_logs_json_when_requested() {
    let stderr = stderr_of_successful_run(
        &run_corpus(&[("RUST_LOG", "info"), ("CHUTORO_LOG_FORMAT", "json")])
            .expect("the chutoro-cli binary should start"),
    );
    let json_event = format!("\"message\":\"{COMPLETION_EVENT}\"");

    assert!(
        stderr.contains(&json_event),
        "expected a JSON completion event on stderr: {stderr}"
    );
    assert_no_logging_conflict(&stderr);
}

/// A successful run prints its summary on `stdout` and nothing on `stderr`
/// unless the operator asks for diagnostics with `RUST_LOG`.
#[test]
fn successful_run_is_quiet_on_stderr_by_default() {
    let mut corpus = tempfile::Builder::new()
        .prefix("words")
        .suffix(".txt")
        .tempfile()
        .expect("a temporary corpus should be created");
    corpus
        .write_all(b"apple\napply\napples\nappel\n")
        .expect("the corpus should be written");
    let path = corpus
        .path()
        .to_str()
        .expect("the temporary path should be UTF-8");

    let output = run_cli(&["run", "--min-cluster-size", "2", "text", path])
        .expect("the chutoro-cli binary should start");

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.starts_with("data source: words"),
        "unexpected stdout: {stdout}"
    );
    let stderr = stderr_of_successful_run(&output);
    assert!(
        stderr.is_empty(),
        "unexpected diagnostics on stderr: {stderr}"
    );
}
