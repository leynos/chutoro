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

/// The kind of one entry in a tree snapshot.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum EntryKind {
    /// A traversable directory.
    Directory,
    /// A regular file, whose contents are recorded.
    File,
    /// A symlink or other non-file entry.
    Other,
}

/// One entry in a tree snapshot: relative path, kind, and file contents.
pub(crate) type SnapshotEntry = (PathBuf, EntryKind, Vec<u8>);

/// Return a sorted snapshot of every entry beneath `root`.
///
/// A query test compares two snapshots to prove that resolving a root or
/// inventorying a tree wrote nothing. File contents are recorded so a change
/// to an existing file is visible, and any traversal or read error is
/// returned rather than treated as an empty tree.
pub(crate) fn snapshot_tree(root: &Path) -> io::Result<Vec<SnapshotEntry>> {
    let mut entries = Vec::new();
    collect_entries(root, root, &mut entries)?;
    entries.sort();

    Ok(entries)
}

/// Collect entries beneath `directory` into `entries`.
fn collect_entries(
    root: &Path,
    directory: &Path,
    entries: &mut Vec<SnapshotEntry>,
) -> io::Result<()> {
    for entry_result in std::fs::read_dir(directory)? {
        let entry = entry_result?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
        if file_type.is_dir() {
            entries.push((relative, EntryKind::Directory, Vec::new()));
            collect_entries(root, &path, entries)?;
        } else if file_type.is_file() {
            entries.push((relative, EntryKind::File, std::fs::read(&path)?));
        } else {
            entries.push((relative, EntryKind::Other, Vec::new()));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    //! Tests for the fake runner and the tree snapshot.

    use super::{EntryKind, snapshot_tree};

    #[test]
    fn a_content_change_is_visible_without_a_new_path() {
        let directory = tempfile::TempDir::new().expect("temporary directory");
        let file = directory.path().join("file");
        std::fs::write(&file, "one").expect("the file must be written");
        let before = snapshot_tree(directory.path()).expect("the snapshot must succeed");

        std::fs::write(&file, "two").expect("the file must be rewritten");
        let after = snapshot_tree(directory.path()).expect("the snapshot must succeed");

        assert_ne!(before, after);
        assert_eq!(before.len(), after.len());
        assert_eq!(before.first().map(|entry| entry.1), Some(EntryKind::File));
    }

    #[test]
    fn a_traversal_error_is_reported() {
        let directory = tempfile::TempDir::new().expect("temporary directory");
        let missing = directory.path().join("missing");

        assert!(snapshot_tree(&missing).is_err());
    }
}
