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
