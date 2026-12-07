//! Shared test seams for the benchmark baseline helper.

use std::cell::RefCell;
use std::io;
use std::path::{Path, PathBuf};

use super::output_root::{CommandOutput, CommandRunner};

/// One command observed by [`FakeRunner`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct RecordedCall {
    /// Executable name or path as requested.
    pub(crate) program: String,
    /// Arguments passed to the command.
    pub(crate) arguments: Vec<String>,
    /// Working directory the command ran in.
    pub(crate) directory: PathBuf,
}

/// A command runner that returns fixed output and records every call.
pub(crate) struct FakeRunner {
    stdout: Vec<u8>,
    calls: RefCell<Vec<RecordedCall>>,
}

impl FakeRunner {
    /// Return a runner that succeeds with `stdout` for every command.
    pub(crate) fn succeeding(stdout: &str) -> Self {
        Self {
            stdout: stdout.as_bytes().to_vec(),
            calls: RefCell::new(Vec::new()),
        }
    }

    /// Return the calls observed so far.
    pub(crate) fn calls(&self) -> Vec<RecordedCall> {
        self.calls.borrow().clone()
    }
}

impl CommandRunner for FakeRunner {
    fn run(
        &self,
        program: &Path,
        arguments: &[&str],
        directory: &Path,
    ) -> io::Result<CommandOutput> {
        self.calls.borrow_mut().push(RecordedCall {
            program: program.display().to_string(),
            arguments: arguments.iter().map(|value| (*value).to_owned()).collect(),
            directory: directory.to_path_buf(),
        });
        Ok(CommandOutput {
            success: true,
            stdout: self.stdout.clone(),
            stderr: Vec::new(),
        })
    }
}

/// Return a sorted snapshot of every entry beneath `root`.
///
/// A query test compares two snapshots to prove that resolving a root or
/// inventorying a tree wrote nothing.
pub(crate) fn snapshot_tree(root: &Path) -> Vec<(PathBuf, bool)> {
    let mut entries = Vec::new();
    collect_entries(root, root, &mut entries);
    entries.sort();

    entries
}

/// Collect entries beneath `directory` into `entries`.
fn collect_entries(root: &Path, directory: &Path, entries: &mut Vec<(PathBuf, bool)>) {
    let Ok(read) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
        let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
        entries.push((relative, is_dir));
        if is_dir {
            collect_entries(root, &path, entries);
        }
    }
}
