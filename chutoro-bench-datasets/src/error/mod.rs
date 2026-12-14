//! Typed failures emitted by dataset recipes and their I/O ports.

mod classification;
mod cleanup_failure;
mod constructors;
mod failure_class;
mod failures;
mod payloads;

pub use cleanup_failure::CleanupFailure;
pub use failure_class::FailureClass;
pub use failures::{ArchiveFailure, TransferFailure};
pub use payloads::{FetchSizeExceeded, IntegrityFailure, PortFailure};

use std::{error::Error, sync::Arc};

use thiserror::Error;

use crate::{Phase, PortName};

/// Failure raised by a dataset recipe, driver, or port adapter.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum RecipeError {
    /// The supplied source string uses an unsupported URL scheme.
    #[error("invalid source URL: {0}")]
    InvalidSource(Arc<str>),
    /// The supplied recipe version is not `major.minor.patch`.
    #[error("invalid recipe version: {0}")]
    InvalidVersion(Arc<str>),
    /// A source checksum could not be parsed, or fetched bytes did not match.
    #[error("integrity failed: {0}")]
    Integrity(#[source] Box<IntegrityFailure>),
    /// The resumable transfer path failed.
    ///
    /// Boxed like [`RecipeError::Integrity`] so the concrete variants Stage B
    /// adds stay behind one pointer and cannot enlarge `RecipeError`.
    #[error("transfer failed: {0}")]
    Transfer(#[source] Box<TransferFailure>),
    /// Archive extraction failed.
    ///
    /// Boxed like [`RecipeError::Transfer`] for the variants Stage C adds.
    #[error("archive extraction failed: {0}")]
    Archive(#[source] Box<ArchiveFailure>),
    /// A port failed while servicing the recipe.
    #[error("{0}")]
    Port(PortFailure),
    /// A port failed with an I/O error whose kind decides whether to retry.
    ///
    /// [`RecipeError::Port`] carries only a formatted string, which loses the
    /// [`std::io::ErrorKind`] that distinguishes a transient read fault from a
    /// local one. This variant keeps the source so
    /// [`RecipeError::class`] can map `TimedOut`/`WouldBlock` to
    /// [`FailureClass::Transient`](crate::FailureClass).
    #[error("port {port:?} I/O failed: {source}")]
    PortIo {
        /// Port that failed.
        port: PortName,
        /// Operating-system failure, retained for its kind.
        #[source]
        source: std::io::Error,
    },
    /// Validation rejected fetched data.
    #[error("validate failed: {0}")]
    Validate(Arc<str>),
    /// Preparation failed after validation.
    #[error("prepare failed: {0}")]
    Prepare(Arc<str>),
    /// Publishing failed after preparation.
    #[error("publish failed: {0}")]
    Publish(Arc<str>),
    /// Fetching would exceed the mandatory byte cap.
    #[error("{0}")]
    FetchSizeExceeded(FetchSizeExceeded),
    /// Staging locks are unavailable on this target.
    #[error("staging locks are not supported on this target")]
    StagingLockUnsupportedPlatform,
    /// The requested staging lockfile name is invalid.
    #[error("invalid staging lock name: {0}")]
    StagingLockInvalidName(Arc<str>),
    /// A staging lock is held by this process or by another holder.
    #[error("staging lock {path} is held; waited {waited_millis} ms")]
    StagingLockContended {
        /// Lockfile path reported to the caller.
        path: Arc<str>,
        /// Milliseconds spent before giving up; zero for in-process rejection.
        waited_millis: u64,
    },
    /// Opening, creating, or locking a staging file failed.
    #[error("staging lock {path} failed: {source}")]
    StagingLockIo {
        /// Lockfile path reported to the caller.
        path: Arc<str>,
        /// Operating-system failure.
        #[source]
        source: std::io::Error,
    },
    /// Cleanup failed after a phase error.
    ///
    /// The driver creates this variant through
    /// [`RecipeError::cleanup_with_phase_error`], which stores a
    /// [`CleanupFailure`] in `source`. That payload retains both the cleanup
    /// failure and the original phase error, and exposes the phase error as
    /// its source chain. [`RecipeError::cleanup`] stores only the cleanup
    /// failure. Use [`RecipeError::cleanup_failure`] to borrow the retained
    /// pair, and [`CleanupFailure::cleanup_error`] to borrow the cleanup
    /// failure from a driver-created payload.
    #[error("cleanup failed in phase {phase:?}: {source}")]
    Cleanup {
        /// Phase that failed before cleanup ran.
        phase: Phase,
        /// Cleanup failure source.
        ///
        /// [`RecipeError::cleanup_with_phase_error`] stores a boxed
        /// [`CleanupFailure`] here so both failures survive. The original
        /// phase error is that payload's source, so [`Error::source`] walks
        /// from the cleanup failure to the reason the recipe failed and on to
        /// any error the phase error wraps.
        #[source]
        source: Box<dyn Error + Send + Sync>,
    },
    /// Opaque adapter-specific failure.
    #[error(transparent)]
    Other(Box<dyn Error + Send + Sync>),
}

// The 32-byte bound is a hard budget, not a target: `clippy::result_large_err`
// is denied workspace-wide. `tests/error.rs` asserts the same bound in
// `recipe_error_size_budget_is_respected`, so a breach is visible from the
// test suite as well as at compile time.
const _: () = assert!(std::mem::size_of::<RecipeError>() <= 32);
