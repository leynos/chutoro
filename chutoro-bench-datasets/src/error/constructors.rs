//! Constructor methods for [`RecipeError`](super::RecipeError).
//!
//! Split from the enum definition so `error/mod.rs` stays under the
//! repository's 400-line source-file limit. The methods are ordinary
//! `impl RecipeError` functions; the enum and its size guard remain in the
//! parent module.

use std::{error::Error, sync::Arc};

use crate::{FetchSizeExceeded, IntegrityFailure, PortFailure, PortName, SourceUrl};

use super::{FailureClass, RecipeError, classification};

impl RecipeError {
    /// Create an invalid-source failure from the rejected value.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::invalid_source("ftp://example.test/data.bin");
    /// assert!(matches!(error, RecipeError::InvalidSource(_)));
    /// ```
    #[must_use]
    pub fn invalid_source(value: impl Into<Arc<str>>) -> Self {
        Self::InvalidSource(value.into())
    }

    /// Create an invalid-version failure from the rejected value.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::invalid_version("1.2");
    /// assert!(matches!(error, RecipeError::InvalidVersion(_)));
    /// ```
    #[must_use]
    pub fn invalid_version(value: impl Into<Arc<str>>) -> Self {
        Self::InvalidVersion(value.into())
    }

    /// Create an integrity failure from a typed parse failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{IntegrityFailure, RecipeError};
    ///
    /// let error = RecipeError::integrity(IntegrityFailure::MissingAlgorithmPrefix);
    /// assert!(matches!(error, RecipeError::Integrity(_)));
    /// assert_eq!(
    ///     error.to_string(),
    ///     "integrity failed: checksum is missing an algorithm prefix",
    /// );
    /// ```
    #[must_use]
    pub fn integrity(failure: IntegrityFailure) -> Self {
        Self::Integrity(Box::new(failure))
    }

    /// Create a port failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{PortName, RecipeError};
    ///
    /// let error = RecipeError::port(PortName::Fetcher, "source missing");
    /// assert!(matches!(error, RecipeError::Port(_)));
    /// assert_eq!(error.to_string(), "port Fetcher failed: source missing");
    /// ```
    #[must_use]
    pub fn port(port: PortName, reason: impl Into<Arc<str>>) -> Self {
        Self::Port(PortFailure {
            port,
            reason: reason.into(),
        })
    }

    /// Create a port I/O failure that keeps the operating-system error kind.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{FailureClass, PortName, RecipeError};
    ///
    /// let transient = RecipeError::port_io(
    ///     PortName::Storage,
    ///     std::io::Error::from(std::io::ErrorKind::TimedOut),
    /// );
    /// assert_eq!(transient.class(), FailureClass::Transient);
    ///
    /// let local = RecipeError::port_io(
    ///     PortName::Storage,
    ///     std::io::Error::from(std::io::ErrorKind::NotFound),
    /// );
    /// assert_eq!(local.class(), FailureClass::Local);
    /// ```
    #[must_use]
    pub const fn port_io(port: PortName, source: std::io::Error) -> Self {
        Self::PortIo { port, source }
    }

    /// Create a validation failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::validate("manifest missing");
    /// assert!(matches!(error, RecipeError::Validate(_)));
    /// assert_eq!(error.to_string(), "validate failed: manifest missing");
    /// ```
    #[must_use]
    pub fn validate(reason: impl Into<Arc<str>>) -> Self {
        Self::Validate(reason.into())
    }

    /// Create a preparation failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::prepare("archive corrupt");
    /// assert!(matches!(error, RecipeError::Prepare(_)));
    /// assert_eq!(error.to_string(), "prepare failed: archive corrupt");
    /// ```
    #[must_use]
    pub fn prepare(reason: impl Into<Arc<str>>) -> Self {
        Self::Prepare(reason.into())
    }

    /// Create a publish failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::publish("object already exists");
    /// assert!(matches!(error, RecipeError::Publish(_)));
    /// assert_eq!(error.to_string(), "publish failed: object already exists");
    /// ```
    #[must_use]
    pub fn publish(reason: impl Into<Arc<str>>) -> Self {
        Self::Publish(reason.into())
    }

    /// Create a fetch-size failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{FetchSizeExceeded, RecipeError, SourceUrl};
    ///
    /// let source = SourceUrl::parse("https://example.test/data.bin")?;
    /// let error = RecipeError::fetch_size_exceeded(source, 1024);
    /// assert!(matches!(
    ///     error,
    ///     RecipeError::FetchSizeExceeded(FetchSizeExceeded {
    ///         limit_bytes: 1024,
    ///         ..
    ///     })
    /// ));
    /// # Ok::<(), RecipeError>(())
    /// ```
    #[must_use]
    pub const fn fetch_size_exceeded(url: SourceUrl, limit_bytes: usize) -> Self {
        Self::FetchSizeExceeded(FetchSizeExceeded { url, limit_bytes })
    }

    /// Create an unsupported-platform staging-lock failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// assert!(matches!(
    ///     RecipeError::staging_lock_unsupported_platform(),
    ///     RecipeError::StagingLockUnsupportedPlatform
    /// ));
    /// ```
    #[must_use]
    pub const fn staging_lock_unsupported_platform() -> Self {
        Self::StagingLockUnsupportedPlatform
    }

    /// Create an invalid staging-lock name failure from the rejected value.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::staging_lock_invalid_name("../escape.lock");
    /// assert!(matches!(error, RecipeError::StagingLockInvalidName(_)));
    /// ```
    #[must_use]
    pub fn staging_lock_invalid_name(value: impl Into<Arc<str>>) -> Self {
        Self::StagingLockInvalidName(value.into())
    }

    /// Create a contended staging-lock failure.
    ///
    /// `waited_millis` is zero when the process-wide registry rejected a
    /// duplicate acquisition before any system call.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let error = RecipeError::staging_lock_contended("cache/data.lock", 0);
    /// assert!(matches!(
    ///     error,
    ///     RecipeError::StagingLockContended { waited_millis: 0, .. }
    /// ));
    /// ```
    #[must_use]
    pub fn staging_lock_contended(path: impl Into<Arc<str>>, waited_millis: u64) -> Self {
        Self::StagingLockContended {
            path: path.into(),
            waited_millis,
        }
    }

    /// Create a staging-lock I/O failure while preserving its source.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let source = std::io::Error::other("open failed");
    /// let error = RecipeError::staging_lock_io("cache/data.lock", source);
    /// assert!(matches!(error, RecipeError::StagingLockIo { .. }));
    /// ```
    #[must_use]
    pub fn staging_lock_io(path: impl Into<Arc<str>>, source: std::io::Error) -> Self {
        Self::StagingLockIo {
            path: path.into(),
            source,
        }
    }

    /// Create an opaque adapter-specific failure while preserving its source.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// let source = std::io::Error::other("adapter failed");
    /// let error = RecipeError::other(source);
    /// assert!(matches!(error, RecipeError::Other(_)));
    /// assert_eq!(error.to_string(), "adapter failed");
    /// ```
    #[must_use]
    pub fn other(source: impl Error + Send + Sync + 'static) -> Self {
        Self::Other(Box::new(source))
    }

    /// Classify this failure for retry routing.
    ///
    /// The mapping is the single source of truth for [`RecipeError::is_retryable`]
    /// and for any adapter that asks whether to retry. `Other` is classified as
    /// [`FailureClass::Contract`] on purpose: an unclassified failure must never
    /// be retried by default.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{FailureClass, RecipeError};
    ///
    /// // Bad input pins the failure to a contract error, never a retry.
    /// assert_eq!(
    ///     RecipeError::validate("bad").class(),
    ///     FailureClass::Contract,
    /// );
    /// // Contention is the one transient, retryable class among these.
    /// assert_eq!(
    ///     RecipeError::staging_lock_contended("cache/x.lock", 5).class(),
    ///     FailureClass::Transient,
    /// );
    /// assert!(RecipeError::staging_lock_contended("cache/x.lock", 5).is_retryable());
    /// assert!(!RecipeError::validate("bad").is_retryable());
    /// ```
    #[must_use]
    pub fn class(&self) -> FailureClass {
        classification::class(self)
    }

    /// Report whether this failure is worth retrying automatically.
    ///
    /// A thin wrapper over [`RecipeError::class`] so callers ask one question.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeError;
    ///
    /// assert!(RecipeError::staging_lock_contended("cache/x.lock", 5).is_retryable());
    /// assert!(!RecipeError::validate("bad").is_retryable());
    /// ```
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        self.class().is_retryable()
    }
}
