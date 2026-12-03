//! The evidence state of one lane instance.

use serde::{Deserialize, Serialize};

/// The evidence state of one lane instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecordState {
    /// A started lane whose record is present and valid.
    #[serde(rename = "completed-with-record")]
    CompletedWithRecord,
    /// A started lane whose record is absent.
    #[serde(rename = "completed-without-record")]
    CompletedWithoutRecord,
    /// A lane whose record is present but fails validation.
    #[serde(rename = "record-invalid")]
    RecordInvalid,
    /// A lane GitHub did not start, or cancelled before it could report.
    #[serde(rename = "skipped")]
    Skipped,
}

impl RecordState {
    /// Return the stable output spelling of this state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompletedWithRecord => "completed-with-record",
            Self::CompletedWithoutRecord => "completed-without-record",
            Self::RecordInvalid => "record-invalid",
            Self::Skipped => "skipped",
        }
    }

    /// Report whether this state carries a valid record.
    #[must_use]
    pub const fn has_record(self) -> bool {
        matches!(self, Self::CompletedWithRecord)
    }
}
