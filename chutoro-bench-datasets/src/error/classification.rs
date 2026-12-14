//! Failure classification for retry routing.
//!
//! Split from [`RecipeError`](super::RecipeError)'s definition so that module
//! stays within the repository's 400-line ceiling. [`class`] maps every
//! [`RecipeError`](super::RecipeError) variant to a
//! [`FailureClass`](super::FailureClass); the per-payload helpers below keep
//! that one match small and give each family a single documented home.

use std::{error::Error, io::ErrorKind};

use super::{CleanupFailure, FailureClass, IntegrityFailure, PortFailure, RecipeError};

/// Classify a whole [`RecipeError`] for retry routing.
///
/// Every remaining variant is a contract failure: API misuse, a malformed pin,
/// a validation or prepare/publish rejection, an unsupported or invalid lock
/// name, an oversized fetch, or an opaque unclassified adapter error. Grouping
/// them together keeps the retry decision explicit for the only retryable
/// cases — lock contention and transient I/O.
pub(super) fn class(error: &RecipeError) -> FailureClass {
    match error {
        RecipeError::Integrity(failure) => classify_integrity(failure),
        RecipeError::Transfer(failure) => failure.class(),
        RecipeError::Archive(failure) => failure.class(),
        RecipeError::Port(failure) => classify_port(failure),
        RecipeError::PortIo { source, .. } | RecipeError::StagingLockIo { source, .. } => {
            classify_io(source)
        }
        RecipeError::StagingLockContended { .. } => FailureClass::Transient,
        RecipeError::Cleanup { source, .. } => classify_cleanup_source(source.as_ref()),
        RecipeError::InvalidSource(_)
        | RecipeError::InvalidVersion(_)
        | RecipeError::Validate(_)
        | RecipeError::Prepare(_)
        | RecipeError::Publish(_)
        | RecipeError::FetchSizeExceeded(_)
        | RecipeError::StagingLockUnsupportedPlatform
        | RecipeError::StagingLockInvalidName(_)
        | RecipeError::Other(_) => FailureClass::Contract,
    }
}

/// Classify an integrity failure.
///
/// Every parse failure and a digest mismatch are [`FailureClass::Pin`]: the
/// fetched bytes or the pinned value do not agree, and no retry of the same
/// request changes that. Stage B may refine a mismatch reached through the
/// transfer path before it becomes fatal, but the class itself stays `Pin`.
const fn classify_integrity(_failure: &IntegrityFailure) -> FailureClass {
    FailureClass::Pin
}

/// Classify a port failure.
///
/// The payload carries only a free-form reason, so a port failure is a
/// [`FailureClass::Local`] problem by default: an adapter that knows more
/// should surface a specific variant instead.
const fn classify_port(_failure: &PortFailure) -> FailureClass {
    FailureClass::Local
}

/// Map an [`std::io::Error`] to a failure class by its [`std::io::ErrorKind`].
///
/// Transient kinds are the ones a retry can plausibly clear: an interrupted
/// call, a would-block, or a timeout. Permission, missing-file, already-exists,
/// and out-of-space errors are local and fatal to the same request, so they are
/// never retried.
fn classify_io(error: &std::io::Error) -> FailureClass {
    match error.kind() {
        ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut => {
            FailureClass::Transient
        }
        _ => FailureClass::Local,
    }
}

/// Classify a cleanup failure from the phase error it retains.
///
/// A cleanup failure is dominated by whatever caused the abort, so the phase
/// error's own class is the closest honest answer; a cleanup error with no
/// reachable phase error is a [`FailureClass::Local`] problem.
fn classify_cleanup_source(source: &(dyn Error + Send + Sync + 'static)) -> FailureClass {
    // A `Cleanup` whose source is itself a driver `CleanupFailure` would
    // otherwise recurse through `phase_error.class()` without bound. Only the
    // outer, driver-created payload is classified by its retained phase error;
    // a nested one is a defect and falls back to the local class.
    source
        .downcast_ref::<CleanupFailure>()
        .map_or(FailureClass::Local, |failure| match failure.phase_error() {
            RecipeError::Cleanup { .. } => FailureClass::Local,
            phase_error => phase_error.class(),
        })
}
