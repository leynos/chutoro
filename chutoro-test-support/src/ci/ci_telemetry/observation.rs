//! The normalized record published for one lane instance.
//!
//! An observation is the join of one REST job with at most one lane record.
//! It is the unit published to the telemetry branch and the unit the series
//! command reads back. Fields that only a valid lane record can supply are
//! optional; the state says why they are absent.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::record::DiskReading;
use super::sccache::SccacheStats;
use super::schema::{
    CacheKind, CacheReset, CacheRestore, Event, EventArm, RecordState, RunnerClass,
    RunnerEnvironment, SCHEMA_VERSION, SccacheStatus,
};

/// Cache evidence carried by one lane instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CacheEvidence {
    /// Cache kind the lane declared.
    pub kind: CacheKind,
    /// Restore classification.
    pub restore: CacheRestore,
    /// sccache counter-reset outcome.
    pub reset: CacheReset,
    /// Whether the statistics payload was captured.
    pub sccache_status: SccacheStatus,
    /// Bounded statistics, when the payload parsed.
    pub sccache: Option<SccacheStats>,
}

/// One normalized lane instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    /// Schema version of this observation.
    pub schema_version: u32,
    /// Evidence state.
    pub state: RecordState,
    /// Workflow file name.
    pub workflow: String,
    /// Workflow display name.
    pub workflow_name: String,
    /// Job identifier.
    pub job: String,
    /// Matrix axis, or `none`.
    pub matrix_axis: String,
    /// Matrix value, or `none`.
    pub matrix_value: String,
    /// Run identifier.
    pub run_id: u64,
    /// Run attempt identifier.
    pub run_attempt: u32,
    /// Job identifier from REST.
    pub job_id: u64,
    /// Run creation timestamp from REST.
    pub run_created_at: String,
    /// Event that started the run.
    pub event: Event,
    /// Runner-selection arm, when a valid record supplies it.
    pub event_arm: Option<EventArm>,
    /// Billing class, when a valid record supplies it.
    pub runner_class: Option<RunnerClass>,
    /// Runner environment, when a valid record supplies it.
    pub runner_environment: Option<RunnerEnvironment>,
    /// Requested runner labels from REST.
    pub requested_labels: Vec<String>,
    /// Seconds from job creation to start, from REST only.
    pub queue_wait_seconds: Option<u64>,
    /// Seconds from job start to completion, from REST only.
    pub duration_seconds: Option<u64>,
    /// Job status from REST.
    pub status: String,
    /// Job conclusion from REST, or `none` when it has not concluded.
    pub conclusion: String,
    /// Job start timestamp from REST.
    pub started_at: Option<String>,
    /// Job completion timestamp from REST.
    pub completed_at: Option<String>,
    /// Cache evidence, when the lane promised it.
    pub cache: Option<CacheEvidence>,
    /// Disk readings keyed by checkpoint.
    pub disk: BTreeMap<String, DiskReading>,
    /// Bounded reasons a record failed validation.
    pub problems: Vec<String>,
}

impl Observation {
    /// Build the identity-only observation for a lane that has no record yet.
    #[must_use]
    pub fn empty(identity: LaneIdentity<'_>, run: &super::rest::Run, event: Event) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            state: RecordState::CompletedWithoutRecord,
            workflow: identity.workflow.to_owned(),
            workflow_name: identity.workflow_name.to_owned(),
            job: identity.job.to_owned(),
            matrix_axis: identity.matrix_axis.to_owned(),
            matrix_value: identity.matrix_value.to_owned(),
            run_id: run.id,
            run_attempt: run.run_attempt,
            job_id: 0,
            run_created_at: run.created_at.clone(),
            event,
            event_arm: None,
            runner_class: None,
            runner_environment: None,
            requested_labels: Vec::new(),
            queue_wait_seconds: None,
            duration_seconds: None,
            status: String::new(),
            conclusion: String::new(),
            started_at: None,
            completed_at: None,
            cache: None,
            disk: BTreeMap::new(),
            problems: Vec::new(),
        }
    }
}

/// The inventory identity one observation belongs to.
#[derive(Debug, Clone, Copy)]
pub struct LaneIdentity<'a> {
    /// Workflow file name.
    pub workflow: &'a str,
    /// Workflow display name.
    pub workflow_name: &'a str,
    /// Job identifier.
    pub job: &'a str,
    /// Matrix axis, or `none`.
    pub matrix_axis: &'a str,
    /// Matrix value, or `none`.
    pub matrix_value: &'a str,
}
