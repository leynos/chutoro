//! Evidence checks that turn a candidate record into a valid observation.
//!
//! A record can be well formed and still disagree with the lane it claims:
//! the wrong event, a cache kind the inventory does not promise, a missing
//! disk checkpoint, or a runner class the REST labels contradict. These
//! checks collect bounded problems; any problem degrades the observation to
//! `record-invalid` rather than publishing partial evidence.

use super::super::inventory::Lane;
use super::super::observation::{CacheEvidence, Observation};
use super::super::record::LaneRecord;
use super::super::sccache::SccacheStats;
use super::super::schema::{
    CacheKind, CacheReset, Event, RecordState, RunnerEnvironment, SccacheStatus,
};
use super::{Candidate, Instance, invalidate};

/// The labels GitHub attaches to a job that ran in its own hosted pool.
const GITHUB_HOSTED_LABELS: [&str; 5] = [
    "ubuntu-latest",
    "ubuntu-24.04",
    "ubuntu-22.04",
    "windows-latest",
    "macos-latest",
];

/// The paid pool labels this repository's runs request.
///
/// A Ubicloud runner may report only its shape label, so these count as
/// self-hosted evidence even when `self-hosted` is absent.
const UBICLOUD_LABELS: [&str; 2] = ["ubicloud-standard-2", "ubicloud-standard-4"];

/// The lane and record a check applies to.
#[derive(Clone, Copy)]
struct RecordEvidence<'a> {
    /// The inventory lane.
    lane: &'a Lane,
    /// The parsed record.
    record: &'a LaneRecord,
}

/// Apply a valid candidate, degrading to invalid if its evidence disagrees.
pub(super) fn completed(
    mut observation: Observation,
    event: Event,
    instance: &Instance<'_>,
    candidate: &Candidate,
) -> Observation {
    let record = &candidate.record;
    let mut problems = Vec::new();
    let evidence = RecordEvidence {
        lane: instance.lane,
        record,
    };
    validate_evidence(
        evidence,
        event,
        &observation.requested_labels,
        &mut problems,
    );
    let cache = cache_evidence(evidence, candidate.sccache.as_deref(), &mut problems);
    if !problems.is_empty() {
        return invalidate(observation, problems);
    }
    observation.state = RecordState::CompletedWithRecord;
    observation.event_arm = Some(record.event_arm);
    observation.runner_class = Some(record.runner_class);
    observation.runner_environment = Some(record.runner_environment);
    observation.cache = cache;
    observation.disk = record.disk.clone();
    observation
}

/// Validate the record's evidence against the lane and the REST data.
fn validate_evidence(
    evidence: RecordEvidence<'_>,
    event: Event,
    labels: &[String],
    problems: &mut Vec<String>,
) {
    if evidence.record.event != event {
        problems.push("the record event disagrees with the run".to_owned());
    }
    if evidence.record.cache_kind != evidence.lane.cache {
        problems.push("the record cache kind disagrees with the inventory".to_owned());
    }
    validate_disk(evidence.lane, evidence.record, problems);
    if let Some(expected) = pool_evidence(labels)
        && expected != evidence.record.runner_environment
    {
        problems.push("the record runner class disagrees with REST labels".to_owned());
    }
}

/// Validate the disk checkpoints against the inventory's declaration.
fn validate_disk(lane: &Lane, record: &LaneRecord, problems: &mut Vec<String>) {
    if record.disk.len() != lane.disk_checkpoints.len() {
        problems.push("the record disk checkpoints disagree with the inventory".to_owned());
        return;
    }
    check_required_checkpoints(lane, record, problems);
    check_undeclared_checkpoints(lane, record, problems);
}

/// Report a declared checkpoint the record did not take.
fn check_required_checkpoints(lane: &Lane, record: &LaneRecord, problems: &mut Vec<String>) {
    for checkpoint in &lane.disk_checkpoints {
        if !record.disk.contains_key(checkpoint) {
            problems.push("the record is missing a declared disk checkpoint".to_owned());
        }
    }
}

/// Report a recorded checkpoint the inventory did not declare.
fn check_undeclared_checkpoints(lane: &Lane, record: &LaneRecord, problems: &mut Vec<String>) {
    for checkpoint in record.disk.keys() {
        if !lane.disk_checkpoints.contains(checkpoint) {
            problems.push("the record has an undeclared disk checkpoint".to_owned());
        }
    }
}

/// Build the cache evidence, recording a problem when it is inconsistent.
fn cache_evidence(
    evidence: RecordEvidence<'_>,
    sccache: Option<&str>,
    problems: &mut Vec<String>,
) -> Option<CacheEvidence> {
    match evidence.lane.cache {
        CacheKind::None => None,
        CacheKind::Archive => Some(CacheEvidence {
            kind: CacheKind::Archive,
            restore: evidence.record.cache_restore,
            reset: CacheReset::NotApplicable,
            sccache_status: SccacheStatus::NotApplicable,
            sccache: None,
        }),
        CacheKind::Sccache => {
            let counters = sccache_stats(evidence.record.sccache_status, sccache, problems);
            Some(CacheEvidence {
                kind: CacheKind::Sccache,
                restore: evidence.record.cache_restore,
                reset: evidence.record.cache_reset,
                sccache_status: evidence.record.sccache_status,
                sccache: counters,
            })
        }
    }
}

/// Parse the sccache payload when the record says it was captured.
fn sccache_stats(
    status: SccacheStatus,
    sccache: Option<&str>,
    problems: &mut Vec<String>,
) -> Option<SccacheStats> {
    if status != SccacheStatus::Ok {
        return None;
    }
    let Some(payload) = sccache else {
        problems.push("the sccache statistics are missing".to_owned());
        return None;
    };
    let counters = SccacheStats::parse(payload).ok();
    if counters.is_none() {
        problems.push("the sccache statistics failed validation".to_owned());
    }
    counters
}

/// Return the runner pool the requested labels identify, if any.
fn pool_evidence(labels: &[String]) -> Option<RunnerEnvironment> {
    if labels
        .iter()
        .any(|label| label == "self-hosted" || UBICLOUD_LABELS.contains(&label.as_str()))
    {
        return Some(RunnerEnvironment::SelfHosted);
    }
    if labels
        .iter()
        .any(|label| GITHUB_HOSTED_LABELS.contains(&label.as_str()))
    {
        return Some(RunnerEnvironment::GitHubHosted);
    }
    None
}
