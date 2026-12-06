//! Shared process-level helpers for the CLI configuration tests.
//!
//! Each helper stages inputs in an isolated temporary project directory and
//! spawns the built binary with a cleared environment, its own home and XDG
//! tree, and that directory as its working directory.

use std::io;
use std::process::{Command, Output};

use cap_std::{ambient_authority, fs::Dir};
use rstest::fixture;
use tempfile::TempDir;

/// Corpus with five lines, enough for the default minimum cluster size.
pub const FULL_CORPUS: &str = "alpha\nbeta\ngamma\ndelta\nepsilon\n";

/// Corpus with four lines, fewer than the default minimum cluster size.
pub const SHORT_CORPUS: &str = "alpha\nbeta\ngamma\ndelta\n";

/// Create an isolated working directory for one case.
#[fixture]
pub fn project_dir() -> io::Result<TempDir> {
    TempDir::new()
}

/// Run the built binary with a cleared environment and `dir` as its project
/// directory.
pub fn run_cli(dir: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> io::Result<Output> {
    let home = dir.path().join("home");
    let xdg = dir.path().join("xdg");
    let xdg_dirs = dir.path().join("xdg-dirs");
    let project = Dir::open_ambient_dir(dir.path(), ambient_authority())?;
    project.create_dir_all("home")?;
    project.create_dir_all("xdg")?;
    project.create_dir_all("xdg-dirs")?;

    Command::new(env!("CARGO_BIN_EXE_chutoro-cli"))
        .args(args)
        .current_dir(dir.path())
        .env_clear()
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("XDG_CONFIG_DIRS", &xdg_dirs)
        .envs(envs.iter().copied())
        .output()
}

/// Write a corpus into `dir` and return its file name.
pub fn write_corpus(dir: &TempDir, name: &str, contents: &str) -> io::Result<String> {
    let project = Dir::open_ambient_dir(dir.path(), ambient_authority())?;
    project.write(name, contents)?;
    Ok(name.to_owned())
}

/// Write `.chutoro.toml` into `dir`.
pub fn write_config(dir: &TempDir, body: &str) -> io::Result<()> {
    let project = Dir::open_ambient_dir(dir.path(), ambient_authority())?;
    project.write(".chutoro.toml", body)
}

/// Assert that a successful run rendered `name` and no diagnostics.
pub fn assert_text_summary(output: &Output, name: &str, items: usize) {
    assert!(
        output.status.success(),
        "the run should succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let expected = format!("data source: {name}");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some(expected.as_str()));
    assert!(
        lines
            .next()
            .is_some_and(|line| line.starts_with("clusters: "))
    );
    assert_eq!(
        lines.count(),
        items,
        "the summary should hold one assignment per input line"
    );
    assert!(
        output.stderr.is_empty(),
        "a successful run should be quiet: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Assert that the process failed and return its stderr.
pub fn stderr_of_failure(output: &Output) -> String {
    assert_eq!(
        output.status.code(),
        Some(1),
        "configuration failures must use exit status 1"
    );
    assert!(
        output.stdout.is_empty(),
        "a failed run must not write a summary: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Configuration-file setup for one scenario.
pub enum ConfigSetup {
    /// No configuration file.
    Absent,
    /// A TOML file with the supplied body.
    File(&'static str),
    /// A directory occupying the configuration path.
    Directory,
}

/// Inputs shared by the text-source process scenarios.
pub struct TextScenario {
    /// Corpus contents written to `words.txt`.
    pub corpus: &'static str,
    /// Configuration-file setup.
    pub config: ConfigSetup,
    /// Environment variables supplied to the child.
    pub env: &'static [(&'static str, &'static str)],
    /// Explicit minimum cluster size, or `None`.
    pub cli_size: Option<&'static str>,
    /// Explicit data-source name, or `None`.
    pub cli_name: Option<&'static str>,
    /// Explicit maximum memory, or `None`.
    pub cli_max_bytes: Option<&'static str>,
}

impl TextScenario {
    /// Stage the inputs and run the text command.
    ///
    /// # Errors
    /// Returns the staging or process-spawn failure.
    pub fn run(&self, dir: &TempDir) -> io::Result<Output> {
        let corpus = write_corpus(dir, "words.txt", self.corpus)?;
        match self.config {
            ConfigSetup::Absent => {}
            ConfigSetup::File(body) => write_config(dir, body)?,
            ConfigSetup::Directory => {
                let project = Dir::open_ambient_dir(dir.path(), ambient_authority())?;
                project.create_dir(".chutoro.toml")?;
            }
        }

        let mut args = vec!["run"];
        if let Some(size) = self.cli_size {
            args.extend(["--min-cluster-size", size]);
        }
        if let Some(limit) = self.cli_max_bytes {
            args.extend(["--max-bytes", limit]);
        }
        args.extend(["text", corpus.as_str()]);
        if let Some(name) = self.cli_name {
            args.extend(["--name", name]);
        }
        run_cli(dir, &args, self.env)
    }
}

/// Expected result for a scenario.
pub enum ExpectedOutcome {
    /// The run succeeds and reports this data-source name.
    Success {
        /// Expected `data source:` value.
        name: &'static str,
    },
    /// The run fails and its stderr contains this fragment.
    Failure {
        /// Fragment the diagnostic must contain.
        stderr: &'static str,
    },
    /// The memory guard refuses the run.
    MemoryGuard,
}

/// Assert that the run was refused by the memory guard, not by another
/// failure.
///
/// This is the observable effect of an effective `max_bytes` limit: a run
/// whose limit were ignored would succeed instead.
pub fn assert_memory_limit_refusal(output: &Output) {
    assert_eq!(
        output.status.code(),
        Some(1),
        "a refused run must exit with status 1"
    );
    assert!(
        output.stdout.is_empty(),
        "a refused run must not write a summary: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("CHUTORO_MEMORY_LIMIT_EXCEEDED"),
        "the diagnostic should name the memory guard: {stderr}"
    );
    assert!(
        stderr.contains("exceeds the configured limit"),
        "the diagnostic should state the configured limit: {stderr}"
    );
}
