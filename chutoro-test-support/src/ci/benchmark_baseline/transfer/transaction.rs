//! Prepare and commit reference baselines as one transaction.
//!
//! Every baseline is copied into a temporary sibling before any destination is
//! changed. A later source failure therefore leaves all existing destinations
//! untouched; the commit phase renames prepared directories into place and
//! restores earlier destinations if a later rename fails.

use std::fs;
use std::path::{Path, PathBuf};

use tempfile::{Builder, TempDir};

use super::super::error::BaselineError;
use super::{FaultInjector, StageRequest, StagedCase};

/// Files Criterion needs to compare one identifier.
const REQUIRED_FILES: [&str; 3] = ["benchmark.json", "estimates.json", "sample.json"];

/// Prepare and commit every comparable baseline, then remove stale changes.
pub(super) fn run(
    request: &StageRequest<'_>,
    inject: FaultInjector<'_>,
) -> Result<Vec<StagedCase>, BaselineError> {
    let prepared = prepare_all(request, inject)?;
    let mut committed = commit_all(prepared)?;
    // Keep the previous destinations until stale-change cleanup succeeds: a
    // cleanup failure must not leave the tree half-transitioned.
    if let Err(error) = remove_stale_changes(request) {
        rollback(&mut committed);
        return Err(error);
    }

    Ok(committed
        .into_iter()
        .map(|entry| StagedCase {
            full_id: entry.pair.id,
            destination: entry.pair.destination,
        })
        .collect())
}

/// One source and destination pair being staged.
#[derive(Clone, Debug)]
struct StagePair {
    /// Reference baseline directory.
    source: PathBuf,
    /// Destination baseline directory.
    destination: PathBuf,
    /// Criterion's full benchmark identifier.
    id: String,
}

/// A baseline copied into a temporary sibling and awaiting commit.
struct Prepared {
    /// The source and destination it belongs to.
    pair: StagePair,
    /// The complete copy waiting to be renamed into place.
    temporary: TempDir,
}

/// A baseline renamed into place with its previous destination retained.
struct Committed {
    /// The source and destination it belongs to.
    pair: StagePair,
    /// The previous destination, deleted only after every commit succeeds.
    backup: Option<TempDir>,
}

/// Copy every comparable baseline into a temporary sibling.
fn prepare_all(
    request: &StageRequest<'_>,
    inject: FaultInjector<'_>,
) -> Result<Vec<Prepared>, BaselineError> {
    let mut prepared = Vec::new();
    for case in request.comparable {
        let pair = StagePair {
            source: request
                .reference_root
                .join(&case.reference_directory)
                .join(request.reference_baseline),
            destination: request
                .current_root
                .join(&case.current_directory)
                .join(request.reference_baseline),
            id: case.full_id.clone(),
        };
        prepared.push(prepare_one(pair, inject)?);
    }

    Ok(prepared)
}

/// Stage one identifier into a temporary sibling directory.
fn prepare_one(pair: StagePair, inject: FaultInjector<'_>) -> Result<Prepared, BaselineError> {
    validate_files(&pair.source, &pair.id)?;
    let parent = pair
        .destination
        .parent()
        .ok_or_else(|| BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: pair.source.clone(),
            destination_directory: pair.destination.clone(),
            message: "destination has no parent directory".to_owned(),
            remedy: "stage into a benchmark identifier directory beneath the output root",
        })?;
    fs::create_dir_all(parent).map_err(|source_error| BaselineError::StageCopy {
        id: pair.id.clone(),
        source_directory: pair.source.clone(),
        destination_directory: pair.destination.clone(),
        message: source_error.to_string(),
        remedy: "ensure the current Criterion output root is writable",
    })?;

    let temporary = temporary_directory(parent, &pair.id)?;
    copy_files(&pair, temporary.path(), inject)?;
    validate_files(temporary.path(), &pair.id)?;

    Ok(Prepared { pair, temporary })
}

/// Rename every prepared baseline into place, rolling back on failure.
fn commit_all(prepared: Vec<Prepared>) -> Result<Vec<Committed>, BaselineError> {
    let mut committed: Vec<Committed> = Vec::new();
    for item in prepared {
        if let Err(error) = commit_one(item, &mut committed) {
            rollback(&mut committed);
            return Err(error);
        }
    }

    Ok(committed)
}

/// Commit one prepared baseline, retaining the destination it replaced.
fn commit_one(item: Prepared, committed: &mut Vec<Committed>) -> Result<(), BaselineError> {
    let backup = if item.pair.destination.exists() {
        Some(move_to_backup(&item.pair)?)
    } else {
        None
    };

    if let Err(error) = fs::rename(item.temporary.path(), &item.pair.destination) {
        restore_backup(backup, &item.pair)?;
        return Err(BaselineError::StageCopy {
            id: item.pair.id.clone(),
            source_directory: item.pair.source.clone(),
            destination_directory: item.pair.destination.clone(),
            message: error.to_string(),
            remedy: "ensure the current Criterion output root is writable",
        });
    }

    // The rename consumed the directory; `keep` only stops the now-stale
    // cleanup path from targeting a path that no longer exists.
    let _renamed = item.temporary.keep();
    committed.push(Committed {
        pair: item.pair,
        backup,
    });

    Ok(())
}

/// Restore every committed destination to its previous state.
///
/// Rollback is best effort and runs only after a later commit failed. A
/// restore failure is logged because the original staging error is the one
/// the lane must report.
fn rollback(committed: &mut Vec<Committed>) {
    for entry in committed.drain(..).rev() {
        remove_committed(&entry);
        restore_previous(entry);
    }
}

/// Remove the newly committed destination before restoring the previous one.
fn remove_committed(entry: &Committed) {
    let destination = &entry.pair.destination;
    match fs::remove_dir_all(destination) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            tracing::warn!(
                path = %destination.display(),
                error = %error,
                "could not remove a partially committed staging destination",
            );
        }
    }
}

/// Restore one retained destination after a later commit failed.
fn restore_previous(entry: Committed) {
    let Some(backup) = entry.backup else {
        return;
    };
    let previous = backup.path().join("previous");
    match fs::rename(&previous, &entry.pair.destination) {
        Ok(()) => {
            let _kept = backup.keep();
        }
        Err(error) => {
            let retained = backup.keep();
            tracing::warn!(
                path = %entry.pair.destination.display(),
                retained = %retained.display(),
                error = %error,
                "could not restore a staging destination after a later commit failed; previous baseline retained",
            );
        }
    }
}

/// Create a temporary sibling directory beneath `parent`.
fn temporary_directory(parent: &Path, id: &str) -> Result<TempDir, BaselineError> {
    Builder::new()
        .prefix(".benchmark-baseline-stage-")
        .tempdir_in(parent)
        .map_err(|error| BaselineError::StageCopy {
            id: id.to_owned(),
            source_directory: parent.to_path_buf(),
            destination_directory: parent.to_path_buf(),
            message: error.to_string(),
            remedy: "ensure the current Criterion output root is writable",
        })
}

/// Copy each required file into the temporary directory.
fn copy_files(
    pair: &StagePair,
    destination: &Path,
    inject: FaultInjector<'_>,
) -> Result<(), BaselineError> {
    for (index, file) in REQUIRED_FILES.iter().enumerate() {
        let from = pair.source.join(file);
        let to = destination.join(file);
        fs::copy(&from, &to).map_err(|error| BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: from.clone(),
            destination_directory: to.clone(),
            message: error.to_string(),
            remedy: "check that the reference baseline files are readable",
        })?;
        if let Some(message) = inject(index) {
            return Err(BaselineError::StageCopy {
                id: pair.id.clone(),
                source_directory: pair.source.clone(),
                destination_directory: pair.destination.clone(),
                message: message.to_owned(),
                remedy: "check that the reference baseline files are readable",
            });
        }
    }

    Ok(())
}

/// Validate that every required file exists and carries content.
fn validate_files(directory: &Path, id: &str) -> Result<(), BaselineError> {
    for file in REQUIRED_FILES {
        let path = directory.join(file);
        let valid =
            fs::metadata(&path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0);
        if !valid {
            return Err(BaselineError::MissingRequiredFile {
                id: id.to_owned(),
                path,
                remedy: "delete the partial baseline and rerun the save step",
            });
        }
    }

    Ok(())
}

/// Move an existing destination into a temporary backup directory.
fn move_to_backup(pair: &StagePair) -> Result<TempDir, BaselineError> {
    let parent = pair
        .destination
        .parent()
        .ok_or_else(|| BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: pair.source.clone(),
            destination_directory: pair.destination.clone(),
            message: "destination has no parent directory".to_owned(),
            remedy: "stage into a benchmark identifier directory beneath the output root",
        })?;
    let backup = Builder::new()
        .prefix(".benchmark-baseline-backup-")
        .tempdir_in(parent)
        .map_err(|error| BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: pair.source.clone(),
            destination_directory: pair.destination.clone(),
            message: error.to_string(),
            remedy: "ensure the current Criterion output root is writable",
        })?;
    fs::rename(&pair.destination, backup.path().join("previous")).map_err(|error| {
        BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: pair.source.clone(),
            destination_directory: pair.destination.clone(),
            message: error.to_string(),
            remedy: "remove the stale destination baseline and rerun staging",
        }
    })?;

    Ok(backup)
}

/// Restore a backed-up destination after a failed rename.
///
/// A restoration that itself fails must not delete the backup: the previous
/// baseline is still the only copy of that data, so the directory is
/// `keep`t and its path is reported in the returned error.
fn restore_backup(backup: Option<TempDir>, pair: &StagePair) -> Result<(), BaselineError> {
    let Some(previous_directory) = backup else {
        return Ok(());
    };
    let previous = previous_directory.path().join("previous");
    if let Err(error) = fs::rename(&previous, &pair.destination) {
        let retained = previous_directory.keep();
        return Err(BaselineError::StageCopy {
            id: pair.id.clone(),
            source_directory: pair.source.clone(),
            destination_directory: pair.destination.clone(),
            message: format!(
                "restoring the previous baseline failed ({error}); it is retained at {}",
                retained.display()
            ),
            remedy: "restore the retained baseline by hand and rerun staging",
        });
    }

    Ok(())
}

/// Remove stale comparison output for identifiers about to be compared.
fn remove_stale_changes(request: &StageRequest<'_>) -> Result<(), BaselineError> {
    for case in request.comparable {
        let change_directory = request
            .current_root
            .join(&case.current_directory)
            .join("change");
        if change_directory.exists() {
            fs::remove_dir_all(&change_directory).map_err(|error| BaselineError::Remove {
                path: change_directory.clone(),
                source: error,
                remedy: "ensure the current Criterion output root is writable",
            })?;
        }
    }

    Ok(())
}
