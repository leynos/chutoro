//! Join authoritative REST job data with the records lanes upload.
//!
//! The join is deliberately one-sided. GitHub's job payload supplies the
//! timing, conclusion, and requested labels; a lane record supplies only the
//! arm it took, the cache evidence it captured, and the disk readings it
//! took. A record contributes nothing unless its identity, run, and attempt
//! all match the REST job, and a lane that started without a valid record is
//! reported rather than omitted.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use super::health::Health;
use super::inventory::{Inventory, Lane, Workflow};
use super::observation::{LaneIdentity, Observation};
use super::record::{LaneKey, LaneRecord, lenient_identity};
use super::rest::{Job, RestError, Run};
use super::schema::{Event, MAX_ARTEFACTS, MAX_PROBLEM_CHARS, MAX_PROBLEMS, RecordState};
use super::time::parse_rfc3339_utc;

mod evidence;

use evidence::completed;

/// One lane artefact, as the adapter read it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Artefact {
    /// Contents of `record.kv`.
    pub record: String,
    /// Contents of `sccache.json`, when the lane captured one.
    pub sccache: Option<String>,
}

/// A problem the collector cannot recover from.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum NormalizeError {
    /// The REST payload was malformed.
    #[error(transparent)]
    Rest(#[from] RestError),
    /// The run's display name is not in the inventory.
    #[error("the run belongs to no inventoried workflow")]
    UnknownWorkflow,
    /// The collector was handed more artefacts than it accepts.
    #[error("the collector received too many lane artefacts")]
    TooManyArtefacts,
}

/// The normalized result of one run attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedRun {
    /// The run the observations belong to.
    pub run: Run,
    /// Workflow file name.
    pub workflow_file: String,
    /// Observations ordered by lane identity.
    pub observations: Vec<Observation>,
    /// Whether the jobs payload contained any inventory lane.
    pub structural_ok: bool,
}

impl NormalizedRun {
    /// Build the health summary for this run.
    #[must_use]
    pub fn health(&self) -> Health {
        Health::from_observations(
            Some((
                &self.workflow_file,
                &self.run.name,
                self.run.id,
                self.run.run_attempt,
            )),
            &self.observations,
        )
    }
}

/// One REST job matched to the inventory lane it instantiates.
struct Instance<'a> {
    /// The inventory lane.
    lane: &'a Lane,
    /// The REST job.
    job: &'a Job,
    /// The matrix value, or `none`.
    matrix_value: String,
}

impl Instance<'_> {
    /// Return the identity this instance claims.
    fn key(&self, workflow: &Workflow) -> LaneKey {
        LaneKey {
            workflow: workflow.file.clone(),
            job: self.lane.job.clone(),
            matrix_axis: self.lane.matrix_axis().to_owned(),
            matrix_value: self.matrix_value.clone(),
        }
    }
}

/// A valid record matched to its instance.
struct Candidate {
    /// The parsed record.
    record: LaneRecord,
    /// The sccache payload from the same artefact, when present.
    sccache: Option<String>,
}

/// The records collected for one run, indexed by identity.
#[derive(Default)]
struct Candidates {
    /// Identities the run's inventory lanes expect.
    expected: BTreeSet<LaneKey>,
    /// Records that parsed and matched an instance.
    valid: BTreeMap<LaneKey, Candidate>,
    /// Identities whose only record failed to parse or match the attempt.
    invalid: BTreeSet<LaneKey>,
    /// Identities claimed by more than one valid record.
    duplicate: BTreeSet<LaneKey>,
}

/// The run-wide inputs every observation shares.
struct Join<'a> {
    /// The inventoried workflow.
    workflow: &'a Workflow,
    /// The run payload.
    run: &'a Run,
    /// The run's event in the closed vocabulary.
    event: Event,
}

/// Normalize one run attempt.
///
/// # Errors
///
/// Returns [`NormalizeError`] when the run payload or its event is invalid,
/// the workflow is not inventoried, or the artefact count exceeds its bound.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::inventory::Inventory;
/// use chutoro_test_support::ci::ci_telemetry::normalize::normalize;
/// use chutoro_test_support::ci::ci_telemetry::rest::{Run, parse_jobs_pages};
///
/// let inventory = Inventory::parse(include_str!(
///     "../../../../../tools/ci-telemetry/lanes.toml"
/// ))
/// .expect("inventory must parse");
/// let run = Run::parse(
///     r#"{"id":1,"name":"CI","event":"pull_request","run_attempt":1,
///         "created_at":"2026-12-03T12:00:00Z","status":"completed",
///         "conclusion":"success"}"#,
/// )
/// .expect("run must parse");
/// let jobs = parse_jobs_pages(
///     r#"{"jobs":[{"id":2,"name":"build-test","status":"completed",
///         "conclusion":"success","run_attempt":1,
///         "created_at":"2026-12-03T12:00:00Z",
///         "started_at":"2026-12-03T12:00:10Z",
///         "completed_at":"2026-12-03T12:10:10Z"}]}"#,
/// )
/// .expect("jobs must parse");
/// let normalized = normalize(&inventory, &run, &jobs, &[]).expect("join must succeed");
/// let observation = normalized.observations.first().expect("one observation");
/// assert_eq!(observation.queue_wait_seconds, Some(10));
/// assert_eq!(observation.state.as_str(), "completed-without-record");
/// ```
pub fn normalize(
    inventory: &Inventory,
    run: &Run,
    jobs: &[Job],
    artefacts: &[Artefact],
) -> Result<NormalizedRun, NormalizeError> {
    if artefacts.len() > MAX_ARTEFACTS {
        return Err(NormalizeError::TooManyArtefacts);
    }
    let event = run.event()?;
    let workflow = inventory
        .workflow_by_name(&run.name)
        .ok_or(NormalizeError::UnknownWorkflow)?;
    let instances = instances(workflow, jobs);
    let candidates = Candidates::collect(workflow, run, &instances, artefacts);
    let join = Join {
        workflow,
        run,
        event,
    };
    let observations = instances
        .iter()
        .map(|instance| observe(&join, instance, &candidates))
        .collect();
    Ok(NormalizedRun {
        run: run.clone(),
        workflow_file: workflow.file.clone(),
        observations,
        structural_ok: !instances.is_empty(),
    })
}

/// Match REST jobs to inventory lanes, sorted and deduplicated by identity.
fn instances<'a>(workflow: &'a Workflow, jobs: &'a [Job]) -> Vec<Instance<'a>> {
    let mut found: Vec<_> = jobs
        .iter()
        .filter_map(|job| match_lane(workflow, job))
        .collect();
    found.sort_by(|left, right| {
        (left.lane.job.as_str(), left.matrix_value.as_str())
            .cmp(&(right.lane.job.as_str(), right.matrix_value.as_str()))
    });
    found.dedup_by(|left, right| {
        left.lane.job == right.lane.job && left.matrix_value == right.matrix_value
    });
    found
}

/// Match one REST job name to a lane and its matrix value.
fn match_lane<'a>(workflow: &'a Workflow, job: &'a Job) -> Option<Instance<'a>> {
    let (prefix, matrix) = split_matrix_name(&job.name);
    workflow
        .lane
        .iter()
        .find_map(|lane| match_lane_entry(lane, job, prefix, matrix))
}

/// Split a reported job name into its base name and optional matrix value.
fn split_matrix_name(name: &str) -> (&str, Option<&str>) {
    let Some((prefix, rest)) = name.split_once(" (") else {
        return (name, None);
    };
    rest.strip_suffix(')')
        .map_or((name, None), |value| (prefix, Some(value)))
}

/// Match one lane definition against a split job name.
fn match_lane_entry<'a>(
    lane: &'a Lane,
    job: &'a Job,
    prefix: &str,
    matrix: Option<&str>,
) -> Option<Instance<'a>> {
    if lane.job != prefix {
        return None;
    }
    match (lane.matrix_axis.is_some(), matrix) {
        (false, None) => Some(Instance {
            lane,
            job,
            matrix_value: "none".to_owned(),
        }),
        (true, Some(value)) if is_matrix_value(value) => Some(Instance {
            lane,
            job,
            matrix_value: value.to_owned(),
        }),
        _ => None,
    }
}

/// Report whether a matrix value is a single bounded identifier.
fn is_matrix_value(value: &str) -> bool {
    if !super::schema::is_identifier(value) {
        return false;
    }
    !value.contains(',')
}

impl Candidates {
    /// Collect and classify the artefacts against the expected identities.
    fn collect(
        workflow: &Workflow,
        run: &Run,
        instances: &[Instance<'_>],
        artefacts: &[Artefact],
    ) -> Self {
        let mut candidates = Self {
            expected: instances
                .iter()
                .map(|instance| instance.key(workflow))
                .collect(),
            ..Self::default()
        };
        for artefact in artefacts {
            candidates.add(run, artefact);
        }
        candidates
    }

    /// Classify one artefact.
    fn add(&mut self, run: &Run, artefact: &Artefact) {
        match LaneRecord::parse(&artefact.record) {
            Ok(record) => self.add_valid(run, artefact, record),
            Err(_) => self.add_invalid(&artefact.record),
        }
    }

    /// Classify a record that parsed.
    fn add_valid(&mut self, run: &Run, artefact: &Artefact, record: LaneRecord) {
        let key = record.key();
        if !self.expected.contains(&key) {
            return;
        }
        if record.run_id != run.id || record.run_attempt != run.run_attempt {
            self.invalid.insert(key);
            return;
        }
        if self.valid.contains_key(&key) {
            self.duplicate.insert(key);
            return;
        }
        self.valid.insert(
            key,
            Candidate {
                record,
                sccache: artefact.sccache.clone(),
            },
        );
    }

    /// Attribute an unparseable record to its lane, if its identity survives.
    fn add_invalid(&mut self, record: &str) {
        let Some(identity) = lenient_identity(record) else {
            return;
        };
        let key = LaneKey {
            workflow: identity.workflow,
            job: identity.job,
            matrix_axis: identity.matrix_axis,
            matrix_value: identity.matrix_value,
        };
        if self.expected.contains(&key) && !self.valid.contains_key(&key) {
            self.invalid.insert(key);
        }
    }
}

/// Build the observation for one instance.
fn observe(join: &Join<'_>, instance: &Instance<'_>, candidates: &Candidates) -> Observation {
    let key = instance.key(join.workflow);
    let identity = LaneIdentity {
        workflow: &join.workflow.file,
        workflow_name: &join.workflow.name,
        job: &instance.lane.job,
        matrix_axis: instance.lane.matrix_axis(),
        matrix_value: &instance.matrix_value,
    };
    let mut observation = Observation::empty(identity, join.run, join.event);
    fill_rest(&mut observation, instance.job);

    if is_skipped(instance.job) {
        observation.state = RecordState::Skipped;
        return observation;
    }
    if candidates.duplicate.contains(&key) {
        return invalidate(
            observation,
            vec!["more than one record claims this lane".to_owned()],
        );
    }
    if let Some(candidate) = candidates.valid.get(&key) {
        return completed(observation, join.event, instance, candidate);
    }
    if candidates.invalid.contains(&key) {
        return invalidate(
            observation,
            vec!["the lane record failed validation".to_owned()],
        );
    }
    observation
}

/// Copy the authoritative REST fields onto an observation.
fn fill_rest(observation: &mut Observation, job: &Job) {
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
fn is_skipped(job: &Job) -> bool {
    job.status != "completed"
        || job.started_at.is_none()
        || matches!(
            job.conclusion.as_deref(),
            Some("skipped" | "cancelled" | "action_required" | "stale")
        )
}

/// Mark an observation invalid with bounded, fixed problem notes.
fn invalidate(mut observation: Observation, problems: Vec<String>) -> Observation {
    observation.state = RecordState::RecordInvalid;
    observation.problems = problems
        .into_iter()
        .filter(|problem| problem.chars().count() <= MAX_PROBLEM_CHARS)
        .take(MAX_PROBLEMS)
        .collect();
    observation
}

#[cfg(test)]
mod tests;
