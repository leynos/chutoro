//! Decide whether two output options name one filesystem destination.
//!
//! `normalize` writes the observation file and then the health summary. If
//! both options name one file the second write silently replaces the first,
//! so the paths are compared before either write. Existing files are
//! identified by device and inode, which catches hard links and symlinks;
//! paths that do not exist yet are resolved component by component so a
//! later `..` removes the directory a symlink really names.

use std::path::{Component, Path, PathBuf};

use crate::error::CliError;

/// Largest number of dangling symlink hops followed for one path.
const MAX_SYMLINK_HOPS: usize = 40;

/// Return whether two output paths name the same filesystem destination.
///
/// Existing files are compared by identity first, then after resolving
/// symlinks. Paths that do not exist yet are resolved component by component,
/// so `results.jsonl` and `nested/../results.jsonl` compare equal while
/// `link/../results.jsonl` follows the directory `link` really names.
pub fn same_destination(left: &str, right: &str) -> Result<bool, CliError> {
    let left_path = Path::new(left);
    let right_path = Path::new(right);
    if is_same_file(left_path, right_path) {
        return Ok(true);
    }
    if let (Ok(left_canon), Ok(right_canon)) = (
        std::fs::canonicalize(left_path),
        std::fs::canonicalize(right_path),
    ) {
        // Two hard links have different canonical paths but one identity,
        // which `is_same_file` already rejected, so equal canonical paths
        // here mean the same directory entry.
        return Ok(left_canon == right_canon);
    }
    Ok(resolve_destination(left_path)? == resolve_destination(right_path)?)
}

/// Return whether two existing paths name one file, including hard links.
#[cfg(unix)]
fn is_same_file(left: &Path, right: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    match (std::fs::metadata(left), std::fs::metadata(right)) {
        (Ok(left_meta), Ok(right_meta)) => {
            left_meta.dev() == right_meta.dev() && left_meta.ino() == right_meta.ino()
        }
        _ => false,
    }
}

/// Return whether two existing paths name one file.
///
/// Windows has no stable device/inode pair in the standard library, so the
/// canonical-path comparison in [`same_destination`] is the only check there.
#[cfg(not(unix))]
fn is_same_file(_left: &Path, _right: &Path) -> bool {
    false
}

/// Resolve one path as far as the filesystem allows.
///
/// Components are walked in order. Each normal component is canonicalized as
/// soon as its prefix exists, which follows a symlink before any later `..`
/// is applied; a `..` therefore removes the directory the link really names
/// rather than the lexical parent of the link. Components below the deepest
/// existing ancestor stay unresolved, so a file that does not exist yet is
/// still compared by its real destination. A final symlink whose target does
/// not exist is followed explicitly, because `write_text` will follow it and
/// create the target when the file is written.
fn resolve_destination(path: &Path) -> Result<PathBuf, CliError> {
    let absolute =
        std::path::absolute(path).map_err(|_| CliError::Input("an output path is invalid"))?;
    let mut resolved = absolute;
    let mut hops = 0;
    loop {
        resolved = resolve_components(&resolved);
        let Some(target) = dangling_link_target(&resolved) else {
            return Ok(resolved);
        };
        hops += 1;
        if hops > MAX_SYMLINK_HOPS {
            return Ok(resolved);
        }
        resolved = target;
    }
}

/// Follow every component of an absolute path that exists.
fn resolve_components(absolute: &Path) -> PathBuf {
    let mut resolved = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::Prefix(_) => {
                resolved.push(component.as_os_str());
            }
            Component::Normal(name) => {
                resolved.push(name);
                if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                    resolved = canonical;
                }
            }
        }
    }
    resolved
}

/// Return the target of a final symlink whose target does not exist.
fn dangling_link_target(path: &Path) -> Option<PathBuf> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.file_type().is_symlink() {
        return None;
    }
    let target = std::fs::read_link(path).ok()?;
    let parent = path.parent()?;
    Some(if target.is_absolute() {
        target
    } else {
        parent.join(target)
    })
}

#[cfg(test)]
mod tests {
    //! Tests for output-destination identity.

    use super::*;

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn equivalent_spellings_share_a_destination() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let plain = dir.path().join("results.jsonl");
        let nested = dir.path().join("nested/../results.jsonl");
        assert!(
            same_destination(&text(&plain), &text(&nested)).expect("paths must resolve"),
            "a lexical parent component must not create a second destination"
        );
    }

    #[cfg(unix)]
    #[test]
    fn hard_links_share_a_destination() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let first = dir.path().join("first.jsonl");
        let second = dir.path().join("second.jsonl");
        std::fs::write(&first, b"record").expect("write first link");
        std::fs::hard_link(&first, &second).expect("hard link");
        assert!(
            same_destination(&text(&first), &text(&second)).expect("paths must resolve"),
            "two hard links name one file even though their paths differ"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_target_shares_a_destination() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let real = dir.path().join("real");
        std::fs::create_dir(&real).expect("real directory");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        assert!(
            same_destination(&text(&real.join("out.json")), &text(&link.join("out.json")))
                .expect("paths must resolve"),
            "a symlinked parent must resolve to one destination"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_is_followed_before_a_parent_component() {
        let dir = tempfile::tempdir().expect("temporary directory");
        std::fs::create_dir_all(dir.path().join("real/child")).expect("symlink target");
        std::os::unix::fs::symlink(dir.path().join("real/child"), dir.path().join("alias"))
            .expect("symlink");
        let through_alias = dir.path().join("alias/../results.jsonl");
        let direct = dir.path().join("real/results.jsonl");
        assert!(
            same_destination(&text(&through_alias), &text(&direct)).expect("paths must resolve"),
            "a parent component after a symlink must remove the real directory"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_final_symlink_is_followed_to_its_target() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let target = dir.path().join("records.jsonl");
        let alias = dir.path().join("alias.jsonl");
        std::os::unix::fs::symlink("records.jsonl", &alias).expect("symlink");
        assert!(
            same_destination(&text(&alias), &text(&target)).expect("paths must resolve"),
            "a dangling output symlink still writes through to its target"
        );
    }

    #[test]
    fn different_names_are_distinct_destinations() {
        let dir = tempfile::tempdir().expect("temporary directory");
        let left = dir.path().join("left.jsonl");
        let right = dir.path().join("right.jsonl");
        assert!(
            !same_destination(&text(&left), &text(&right)).expect("paths must resolve"),
            "distinct output names must remain distinct"
        );
    }
}
