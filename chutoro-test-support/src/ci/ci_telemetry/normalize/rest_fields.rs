//! Copy the authoritative REST fields and decide whether GitHub started a job.
//!
//! These helpers are separated from the join so the observation-building code
//! reads as identity, evidence, and timing rather than transport details.

use super::super::observation::Observation;
use super::super::rest::Job;
use super::super::time::parse_rfc3339_utc;

/// Copy the authoritative REST fields onto an observation.
pub(super) fn fill_rest(observation: &mut Observation, job: &Job) {
    observation.job_id = job.id;
    observation.requested_labels.clone_from(&job.labels);
    observation.status.clone_from(&job.status);
    job.conclusion
        .as_deref()
        .unwrap_or("none")
        .clone_into(&mut observation.conclusion);
    observation.started_at.clone_from(&job.started_at);
    observation.completed_at.clone_from(&job.completed_at);
    observation.queue_wait_seconds =
        difference(job.created_at.as_deref(), job.started_at.as_deref());
    observation.duration_seconds =
        difference(job.started_at.as_deref(), job.completed_at.as_deref());
}

/// Return the whole seconds between two timestamps when the order is sane.
fn difference(from: Option<&str>, to: Option<&str>) -> Option<u64> {
    let start = parse_rfc3339_utc(from?)?;
    let end = parse_rfc3339_utc(to?)?;
    u64::try_from(end.checked_sub(start)?).ok()
}

/// Report whether GitHub did not start this job, or cancelled it outright.
pub(super) fn is_skipped(job: &Job) -> bool {
    job.status != "completed"
        || job.started_at.is_none()
        || matches!(
            job.conclusion.as_deref(),
            Some("skipped" | "cancelled" | "action_required" | "stale")
        )
}
