//! Run external commands behind an injectable seam.
//!
//! Resolving an output root and recording tool versions consult Cargo and
//! `rustc`. Those calls are isolated behind [`CommandRunner`] so a query can be
//! tested with a fake runner that proves the call set and the absence of
//! filesystem writes.

use std::io;
use std::path::Path;
use std::process::Command;

/// Captured, tool-agnostic result of one external command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommandOutput {
    /// Whether the command exited successfully.
    pub success: bool,
    /// Captured standard output.
    pub stdout: Vec<u8>,
    /// Captured standard error.
    pub stderr: Vec<u8>,
}

/// Runs one external command for provenance queries.
pub trait CommandRunner {
    /// Run `program` with `arguments` in `directory` and capture its output.
    ///
    /// # Errors
    ///
    /// Returns an error when the command cannot be started or awaited.
    fn run(
        &self,
        program: &Path,
        arguments: &[&str],
        directory: &Path,
    ) -> io::Result<CommandOutput>;
}

/// Runs commands with the process environment's toolchain.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemRunner;

impl CommandRunner for SystemRunner {
    /// Run the command and capture its output.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::path::Path;
    /// use chutoro_test_support::ci::benchmark_baseline::output_root::{
    ///     CommandRunner, SystemRunner,
    /// };
    ///
    /// let output = SystemRunner
    ///     .run(Path::new("rustc"), &["--version"], Path::new("."))
    ///     .expect("rustc runs");
    /// assert!(output.success);
    /// ```
    fn run(
        &self,
        program: &Path,
        arguments: &[&str],
        directory: &Path,
    ) -> io::Result<CommandOutput> {
        Command::new(program)
            .args(arguments)
            .current_dir(directory)
            .output()
            .map(|output| CommandOutput {
                success: output.status.success(),
                stdout: output.stdout,
                stderr: output.stderr,
            })
    }
}
