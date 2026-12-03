//! Cache kind, restore, reset, and statistics-status vocabulary.

use serde::{Deserialize, Serialize};

/// Generate a `parse` method from a table of stable spellings.
///
/// The four cache enumerations have the same parsing shape, so the table is
/// written once in the macro body and each type supplies only its spellings.
macro_rules! string_enum {
    ($type:ty, { $($name:literal => $variant:ident),+ $(,)? }) => {
        impl $type {
            /// Parse the stable record spelling.
            #[must_use]
            pub fn parse(value: &str) -> Option<Self> {
                match value {
                    $($name => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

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

string_enum!(CacheKind, {
    "none" => None,
    "sccache" => Sccache,
    "archive" => Archive,
});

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

string_enum!(CacheRestore, {
    "not-applicable" => NotApplicable,
    "exact-hit" => ExactHit,
    "prefix-hit" => PrefixHit,
    "miss" => Miss,
    "failed" => Failed,
});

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

string_enum!(CacheReset, {
    "not-applicable" => NotApplicable,
    "success" => Success,
    "failure" => Failure,
    "cancelled" => Cancelled,
    "skipped" => Skipped,
});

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

string_enum!(SccacheStatus, {
    "not-applicable" => NotApplicable,
    "ok" => Ok,
    "unavailable" => Unavailable,
});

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
}
