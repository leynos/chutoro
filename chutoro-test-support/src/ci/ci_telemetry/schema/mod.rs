//! Closed types and bounds shared by the runner-placement telemetry pipeline.
//!
//! Every value that crosses a lane, the collector, or the published series is
//! one of a small set of enumerations or an integer of bounded width. The
//! bounds in this module are the whole defence against an artefact that tries
//! to grow a record, a log line, or a field without limit; parsers reject a
//! value that exceeds them rather than truncating it.

mod cache;
mod event;
mod runner;
mod state;
mod validate;

pub use cache::{CacheKind, CacheReset, CacheRestore, SccacheStatus};
pub use event::{Event, EventArm};
pub use runner::{RunnerClass, RunnerEnvironment};
pub use state::RecordState;
pub use validate::{
    is_display_name, is_identifier, is_problem_note, is_runner_label, is_workflow_file,
};

/// Version of the lane record and normalized observation schemas.
pub const SCHEMA_VERSION: u32 = 1;

/// Largest lane record the collector accepts.
pub const MAX_RECORD_BYTES: usize = 16 * 1024;

/// Largest sccache statistics payload the collector accepts.
pub const MAX_SCCACHE_BYTES: usize = 64 * 1024;

/// Longest identifier, matrix value, or display name accepted.
pub const MAX_FIELD_CHARS: usize = 64;

/// Largest number of disk checkpoints a lane may declare or record.
pub const MAX_DISK_CHECKPOINTS: usize = 4;

/// Largest number of requested runner labels kept from REST data.
pub const MAX_LABELS: usize = 16;

/// Largest number of artefact directories one run may contribute.
pub const MAX_ARTEFACTS: usize = 256;

/// Largest number of problems reported for one lane.
pub const MAX_PROBLEMS: usize = 8;

/// Longest human-readable problem note.
pub const MAX_PROBLEM_CHARS: usize = 120;
