//! Tests for record evidence and validation.

use super::super::*;
use super::support::*;
use crate::ci::ci_telemetry::schema::{
    CacheKind, CacheRestore, EventArm, RecordState, RunnerClass,
};

#[test]
fn a_valid_record_supplies_evidence_and_rest_supplies_timing() {
    let normalized = normalize_build(&[Artefact {
        record: build_record(1, BUILD_CACHE),
        sccache: Some(SCCACHE.to_owned()),
    }])
    .expect("fixture must normalize");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(observation.state, RecordState::CompletedWithRecord);
    assert_eq!(observation.queue_wait_seconds, Some(10));
    assert_eq!(observation.duration_seconds, Some(60));
    assert_eq!(observation.event_arm, Some(EventArm::PullRequest));
    assert_eq!(observation.runner_class, Some(RunnerClass::Paid));
    let cache = observation.cache.as_ref().expect("cache evidence");
    assert_eq!(cache.restore, CacheRestore::ExactHit);
    let stats = cache.sccache.as_ref().expect("sccache evidence");
    assert_eq!(stats.cache_hits, 5);
    assert_eq!(stats.hit_rate, Some(0.5));
    assert_eq!(
        observation
            .disk
            .get("end")
            .map(|reading| reading.available_bytes),
        Some(40)
    );
}

#[test]
fn a_started_lane_without_a_record_is_missing() {
    let normalized = normalize_build(&[]).expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::CompletedWithoutRecord
    );
    let health = normalized.health();
    assert!(!health.ok);
    assert_eq!(health.missing, 1);
}

#[test]
fn a_malformed_record_attributes_to_its_lane() {
    let record =
        build_record(1, BUILD_CACHE).replace("event_arm=pull-request", "event_arm=scheduled");
    let normalized = normalize_build(&[Artefact {
        record,
        sccache: None,
    }])
    .expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::RecordInvalid
    );
    assert_ne!(
        first(&normalized).expect("one observation").problems,
        Vec::<String>::new()
    );
}

#[test]
fn a_record_missing_a_required_field_is_invalid() {
    // Dropping a whole line leaves the remaining fields well formed, so the
    // failure is attributable to the absent field rather than malformed text.
    let record = build_record(1, BUILD_CACHE).replace("runner_environment=self-hosted\n", "");
    let normalized = normalize_build(&[Artefact {
        record,
        sccache: Some(SCCACHE.to_owned()),
    }])
    .expect("fixture must normalize");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(observation.state, RecordState::RecordInvalid);
    assert!(
        observation
            .problems
            .iter()
            .any(|problem| problem.contains("failed validation")),
        "a partial record must report its validation failure"
    );
}

#[test]
fn an_attempt_mismatch_is_invalid() {
    let normalized = normalize_build(&[Artefact {
        record: build_record(2, BUILD_CACHE),
        sccache: Some(SCCACHE.to_owned()),
    }])
    .expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::RecordInvalid
    );
}

#[test]
fn duplicate_records_are_invalid() {
    let artefact = Artefact {
        record: build_record(1, BUILD_CACHE),
        sccache: Some(SCCACHE.to_owned()),
    };
    let normalized =
        normalize_build(&[artefact.clone(), artefact]).expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::RecordInvalid
    );
    assert!(
        first(&normalized)
            .expect("one observation")
            .problems
            .iter()
            .any(|problem| problem.contains("more than one"))
    );
}

#[test]
fn a_claimed_sccache_payload_must_exist() {
    let normalized = normalize_build(&[Artefact {
        record: build_record(1, BUILD_CACHE),
        sccache: None,
    }])
    .expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::RecordInvalid
    );
    assert!(
        first(&normalized)
            .expect("one observation")
            .problems
            .iter()
            .any(|problem| problem.contains("sccache statistics are missing"))
    );
}

#[test]
fn the_runner_class_must_agree_with_rest_labels() {
    let jobs = vec![job("build-test", "success", &["ubuntu-latest"], true).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: build_record(1, BUILD_CACHE),
            sccache: Some(SCCACHE.to_owned()),
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::RecordInvalid
    );
}

#[test]
fn an_archive_lane_carries_restore_evidence_only() {
    let record = "schema_version=1\nworkflow=ci.yml\njob=verus-proofs\n\
                  matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
                  event_arm=pull-request\nrunner_class=paid\n\
                  runner_environment=self-hosted\nrun_id=7\nrun_attempt=1\n\
                  cache_kind=archive\ncache_restore=prefix-hit\n\
                  cache_reset=not-applicable\nsccache_status=not-applicable\n";
    let jobs = vec![
        job(
            "verus-proofs",
            "success",
            &["self-hosted", "ubicloud-standard-2"],
            true,
        )
        .expect("job"),
    ];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: record.to_owned(),
            sccache: None,
        }],
    )
    .expect("join must succeed");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(observation.state, RecordState::CompletedWithRecord);
    let cache = observation.cache.as_ref().expect("cache evidence");
    assert_eq!(cache.kind, CacheKind::Archive);
    assert_eq!(cache.restore, CacheRestore::PrefixHit);
    assert!(cache.sccache.is_none());
}

#[test]
fn a_ubicloud_label_is_self_hosted_evidence() {
    let jobs = vec![job("build-test", "success", &["ubicloud-standard-2"], true).expect("job")];
    let agreeing = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: build_record(1, BUILD_CACHE),
            sccache: Some(SCCACHE.to_owned()),
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&agreeing).expect("one observation").state,
        RecordState::CompletedWithRecord
    );

    // A paid shape alone must contradict a record that claims GitHub hosting.
    let hosted = build_record(1, BUILD_CACHE)
        .replace("runner_class=paid", "runner_class=hosted")
        .replace(
            "runner_environment=self-hosted",
            "runner_environment=github-hosted",
        );
    let disagreeing = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: hosted,
            sccache: Some(SCCACHE.to_owned()),
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&disagreeing).expect("one observation").state,
        RecordState::RecordInvalid
    );
}

#[test]
fn a_record_for_another_workflow_is_ignored() {
    let other = build_record(1, BUILD_CACHE).replace("workflow=ci.yml", "workflow=kani-pr.yml");
    let normalized = normalize_build(&[Artefact {
        record: other,
        sccache: Some(SCCACHE.to_owned()),
    }])
    .expect("fixture must normalize");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::CompletedWithoutRecord
    );
}
