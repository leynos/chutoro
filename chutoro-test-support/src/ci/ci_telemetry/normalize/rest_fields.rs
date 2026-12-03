//! Copy the authoritative REST fields and decide whether GitHub started a job.
//!
//! These helpers are separated from the join so the observation-building code
//! reads as identity, evidence, and timing rather than transport details.

use super::super::observation::Observation;
use super::super::rest::Job;
use super::super::time::parse_rfc3339_utc_nanos;

/// Nanoseconds in one second, for converting a full instant back to seconds.
const NANOS_PER_SECOND: i128 = 1_000_000_000;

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
///
/// The subtraction happens at full nanosecond precision, so a sub-second
/// interval truncates to zero rather than being rounded up by discarding the
/// fractional parts first.
fn difference(from: Option<&str>, to: Option<&str>) -> Option<u64> {
    let start = instant(from?)?;
    let end = instant(to?)?;
    let elapsed = end.checked_sub(start)?;
    if elapsed < 0 {
        return None;
    }
    u64::try_from(elapsed.div_euclid(NANOS_PER_SECOND)).ok()
}

/// Return one timestamp as nanoseconds since the epoch.
fn instant(value: &str) -> Option<i128> {
    let (seconds, nanos) = parse_rfc3339_utc_nanos(value)?;
    i128::from(seconds)
        .checked_mul(NANOS_PER_SECOND)?
        .checked_add(i128::from(nanos))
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

#[cfg(test)]
mod tests {
    //! Tests for the timestamp difference.

    use super::difference;

    #[test]
    fn a_sub_second_interval_is_zero_whole_seconds() {
        assert_eq!(
            difference(
                Some("2026-12-03T12:00:00.900Z"),
                Some("2026-12-03T12:00:01.100Z")
            ),
            Some(0)
        );
    }

    #[test]
    fn a_reversed_sub_second_interval_is_rejected() {
        assert_eq!(
            difference(
                Some("2026-12-03T12:00:01.100Z"),
                Some("2026-12-03T12:00:00.900Z")
            ),
            None
        );
    }

    #[test]
    fn whole_seconds_are_preserved() {
        assert_eq!(
            difference(Some("2026-12-03T12:00:00Z"), Some("2026-12-03T12:00:01Z")),
            Some(1)
        );
    }

    #[test]
    fn a_missing_timestamp_is_rejected() {
        assert_eq!(difference(None, Some("2026-12-03T12:00:00Z")), None);
    }
}
