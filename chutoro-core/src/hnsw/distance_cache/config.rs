//! Configuration for the HNSW distance cache.
//!
//! Kept beside the cache implementation so capacity and expiry policy are
//! documented without pushing the cache module past the repository's
//! per-file length limit.

use std::{num::NonZeroUsize, time::Duration};

/// Configuration parameters for the distance cache used by [`crate::CpuHnsw`].
///
/// # Examples
/// ```
/// use chutoro_core::DistanceCacheConfig;
/// use std::num::NonZeroUsize;
///
/// let config = DistanceCacheConfig::new(NonZeroUsize::new(1024).unwrap())
///     .with_ttl(None);
/// assert_eq!(config.max_entries().get(), 1024);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceCacheConfig {
    /// Maximum number of distances retained across all shards.
    max_entries: NonZeroUsize,
    /// Optional age after which a cache entry expires.
    ttl: Option<Duration>,
}

impl DistanceCacheConfig {
    /// Default maximum number of cached distances retained before eviction.
    pub const DEFAULT_MAX_ENTRIES: usize = 1_048_576;

    /// Builds a configuration with the provided maximum capacity.
    #[must_use]
    pub const fn new(max_entries: NonZeroUsize) -> Self {
        Self {
            max_entries,
            ttl: None,
        }
    }

    /// Sets an optional time-to-live applied to cached entries.
    #[must_use]
    pub const fn with_ttl(mut self, ttl: Option<Duration>) -> Self {
        self.ttl = ttl;
        self
    }

    /// Updates the maximum number of cached entries retained before eviction.
    ///
    /// # Examples
    /// ```rust
    /// use chutoro_core::DistanceCacheConfig;
    /// use std::num::NonZeroUsize;
    ///
    /// let config = DistanceCacheConfig::default()
    ///     .with_max_entries(NonZeroUsize::new(2).unwrap());
    /// assert_eq!(config.max_entries().get(), 2);
    /// ```
    #[must_use]
    pub const fn with_max_entries(mut self, max: NonZeroUsize) -> Self {
        self.max_entries = max;
        self
    }

    /// Returns the maximum number of cached distances retained before eviction.
    #[must_use]
    pub const fn max_entries(&self) -> NonZeroUsize {
        self.max_entries
    }

    /// Returns the configured time-to-live, if any.
    #[must_use]
    pub const fn ttl(&self) -> Option<Duration> {
        self.ttl
    }
}

impl Default for DistanceCacheConfig {
    fn default() -> Self {
        let max_entries = NonZeroUsize::new(Self::DEFAULT_MAX_ENTRIES).unwrap_or(NonZeroUsize::MIN);
        Self::new(max_entries)
    }
}
