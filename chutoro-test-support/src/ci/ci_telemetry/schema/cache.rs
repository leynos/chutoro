//! Cache kind, restore, reset, and statistics-status vocabulary.

use serde::{Deserialize, Serialize};

/// The kind of cache a lane restores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheKind {
    /// The lane restores no cache.
    #[default]
    #[serde(rename = "none")]
    None,
    /// The lane restores an sccache compiler cache.
    #[serde(rename = "sccache")]
    Sccache,
    /// The lane restores a tool archive, as the Verus lane does.
    #[serde(rename = "archive")]
    Archive,
}

impl CacheKind {
    /// Return the stable record spelling of this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Sccache => "sccache",
            Self::Archive => "archive",
        }
    }

    /// Parse the stable record spelling of a kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "none" => Some(Self::None),
            "sccache" => Some(Self::Sccache),
            "archive" => Some(Self::Archive),
            _ => None,
        }
    }
}

/// How the cache archive restore classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheRestore {
    /// The lane restores no cache.
    #[serde(rename = "not-applicable")]
    NotApplicable,
    /// The exact primary key was restored.
    #[serde(rename = "exact-hit")]
    ExactHit,
    /// A restore-key prefix matched a different key.
    #[serde(rename = "prefix-hit")]
    PrefixHit,
    /// Nothing matched, so the cache was never read.
    #[serde(rename = "miss")]
    Miss,
    /// The restore step did not succeed, so its outcome is unknown.
    #[serde(rename = "failed")]
    Failed,
}

impl CacheRestore {
    /// Return the stable record spelling of this outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotApplicable => "not-applicable",
            Self::ExactHit => "exact-hit",
            Self::PrefixHit => "prefix-hit",
            Self::Miss => "miss",
            Self::Failed => "failed",
        }
    }

    /// Parse the stable record spelling of an outcome.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "not-applicable" => Some(Self::NotApplicable),
            "exact-hit" => Some(Self::ExactHit),
            "prefix-hit" => Some(Self::PrefixHit),
            "miss" => Some(Self::Miss),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }

    /// Report whether the cache was consulted at all.
    #[must_use]
    pub const fn cache_was_read(self) -> bool {
        matches!(self, Self::ExactHit | Self::PrefixHit)
    }
}

/// The outcome of the sccache counter-reset step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheReset {
    /// The lane has no sccache server to reset.
    #[serde(rename = "not-applicable")]
    NotApplicable,
    /// The counters were reset.
    #[serde(rename = "success")]
    Success,
    /// The reset step failed.
    #[serde(rename = "failure")]
    Failure,
    /// The reset step was cancelled.
    #[serde(rename = "cancelled")]
    Cancelled,
    /// The reset step was skipped.
    #[serde(rename = "skipped")]
    Skipped,
}

impl CacheReset {
    /// Return the stable record spelling of this outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotApplicable => "not-applicable",
            Self::Success => "success",
            Self::Failure => "failure",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
        }
    }

    /// Parse the stable record spelling of an outcome.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "not-applicable" => Some(Self::NotApplicable),
            "success" => Some(Self::Success),
            "failure" => Some(Self::Failure),
            "cancelled" => Some(Self::Cancelled),
            "skipped" => Some(Self::Skipped),
            _ => None,
        }
    }
}

/// Whether the sccache statistics payload could be captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SccacheStatus {
    /// The lane did not run an sccache server.
    #[serde(rename = "not-applicable")]
    NotApplicable,
    /// The statistics payload is present.
    #[serde(rename = "ok")]
    Ok,
    /// The lane ran sccache, but the statistics could not be captured.
    #[serde(rename = "unavailable")]
    Unavailable,
}

impl SccacheStatus {
    /// Return the stable record spelling of this status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotApplicable => "not-applicable",
            Self::Ok => "ok",
            Self::Unavailable => "unavailable",
        }
    }

    /// Parse the stable record spelling of a status.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "not-applicable" => Some(Self::NotApplicable),
            "ok" => Some(Self::Ok),
            "unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }
}
