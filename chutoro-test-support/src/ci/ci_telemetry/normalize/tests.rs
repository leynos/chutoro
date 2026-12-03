//! Tests for joining REST jobs with lane records.

use super::*;
use crate::ci::ci_telemetry::inventory::Inventory;
use crate::ci::ci_telemetry::observation::Observation;
use crate::ci::ci_telemetry::rest::parse_jobs_pages;
use crate::ci::ci_telemetry::schema::{
    CacheKind, CacheRestore, EventArm, RecordState, RunnerClass,
};

/// Return the single observation a one-lane fixture produces.
fn first(normalized: &NormalizedRun) -> Option<&Observation> {
    normalized.observations.first()
}

const LANES: &str = include_str!("../../../../../tools/ci-telemetry/lanes.toml");

/// The repository inventory.
fn inventory() -> Result<Inventory, String> {
    Inventory::parse(LANES).map_err(|error| error.to_string())
}

/// A completed run of `name`.
fn run(name: &str, event: &str, attempt: u32) -> Result<Run, String> {
    Run::parse(&format!(
        r#"{{"id":7,"name":"{name}","event":"{event}","run_attempt":{attempt},
            "created_at":"2026-12-03T12:00:00Z","status":"completed",
            "conclusion":"success"}}"#
    ))
    .map_err(|error| error.to_string())
}

/// One completed job starting ten seconds after creation.
fn job(name: &str, conclusion: &str, labels: &[&str], started: bool) -> Result<Job, String> {
    let rendered_labels = labels
        .iter()
        .map(|label| format!("\"{label}\""))
        .collect::<Vec<_>>()
        .join(",");
    let started_field = if started {
        r#""started_at":"2026-12-03T12:00:10Z","completed_at":"2026-12-03T12:01:10Z","#
    } else {
        ""
    };
    let jobs = parse_jobs_pages(&format!(
        r#"{{"jobs":[{{"id":2,"name":"{name}","status":"completed",
            "conclusion":"{conclusion}","run_attempt":1,
            "created_at":"2026-12-03T12:00:00Z",{started_field}
            "labels":[{rendered_labels}]}}]}}"#
    ))
    .map_err(|error| error.to_string())?;
    jobs.into_iter()
        .next()
        .ok_or_else(|| "the fixture produced no job".to_owned())
}

/// A cache block for a build-test record.
const BUILD_CACHE: &str = "cache_kind=sccache\ncache_restore=exact-hit\n\
                           cache_reset=success\nsccache_status=ok";

/// A record for `ci.yml:build-test`.
fn build_record(attempt: u32, cache: &str) -> String {
    format!(
        "schema_version=1\nworkflow=ci.yml\njob=build-test\n\
         matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
         event_arm=pull-request\nrunner_class=paid\nrunner_environment=self-hosted\n\
         run_id=7\nrun_attempt={attempt}\n{cache}\n\
         disk_start_total_bytes=100\ndisk_start_available_bytes=80\n\
         disk_end_total_bytes=100\ndisk_end_available_bytes=40\n"
    )
}

/// The sccache payload matching `BUILD_CACHE`.
const SCCACHE: &str = r#"{"stats":{"compile_requests":10,
    "cache_hits":{"counts":{"Rust":5}},"cache_misses":{"counts":{"Rust":5}}},
    "cache_size":1024,"max_cache_size":2048}"#;

/// Normalize one build-test job with the supplied artefacts.
fn normalize_build(artefacts: &[Artefact]) -> Result<NormalizedRun, String> {
    let jobs = vec![job(
        "build-test",
        "success",
        &["self-hosted", "ubicloud-standard-4"],
        true,
    )?];
    normalize(
        &inventory()?,
        &run("CI", "pull_request", 1)?,
        &jobs,
        artefacts,
    )
    .map_err(|error| error.to_string())
}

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
fn a_skipped_unexpanded_matrix_job_is_out_of_scope() {
    let jobs = vec![job("property-tests-pr", "skipped", &[], false).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("Property Tests", "schedule", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::Skipped
    );
    assert!(normalized.health().ok);
}

#[test]
fn a_skipped_job_needs_no_record() {
    let jobs = vec![job("build-test", "skipped", &["ubuntu-latest"], false).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::Skipped
    );
    assert!(normalized.health().ok);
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
fn a_matrix_instance_is_matched_by_its_parenthesised_value() {
    let record = "schema_version=1\nworkflow=property-tests.yml\n\
                  job=property-tests-pr\nmatrix_axis=suite\nmatrix_value=hnsw\n\
                  event=pull_request\nevent_arm=pull-request\n\
                  runner_class=paid\nrunner_environment=self-hosted\n\
                  run_id=7\nrun_attempt=1\ncache_kind=none\n\
                  cache_restore=not-applicable\ncache_reset=not-applicable\n\
                  sccache_status=not-applicable\n";
    let jobs = vec![
        job(
            "property-tests-pr (hnsw)",
            "success",
            &["self-hosted"],
            true,
        )
        .expect("job"),
    ];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("Property Tests", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: record.to_owned(),
            sccache: None,
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::CompletedWithRecord
    );
    assert_eq!(
        first(&normalized).expect("one observation").matrix_value,
        "hnsw"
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

#[test]
fn an_uninventoried_run_is_rejected() {
    let error = normalize(
        &inventory().expect("inventory"),
        &run("Nightly Kani", "schedule", 1).expect("run"),
        &[],
        &[],
    )
    .expect_err("workflow must be rejected");
    assert_eq!(error, NormalizeError::UnknownWorkflow);
}

#[test]
fn a_jobs_payload_with_no_inventory_lane_is_not_healthy() {
    let jobs = vec![job("unrelated", "success", &["ubuntu-latest"], true).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    assert!(!normalized.structural_ok);
    assert!(!normalized.health().ok);
}

#[test]
fn the_kani_lane_requires_both_disk_checkpoints() {
    let record = |checkpoints: &str| {
        format!(
            "schema_version=1\nworkflow=kani-pr.yml\njob=kani\n\
             matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
             event_arm=pull-request\nrunner_class=paid\n\
             runner_environment=self-hosted\nrun_id=7\nrun_attempt=1\n\
             cache_kind=none\ncache_restore=not-applicable\n\
             cache_reset=not-applicable\nsccache_status=not-applicable\n{checkpoints}"
        )
    };
    let jobs = vec![job("kani", "success", &["self-hosted"], true).expect("job")];
    let both = normalize(
        &inventory().expect("inventory"),
        &run("Kani PR", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: record(
                "disk_after-install_total_bytes=100\ndisk_after-install_available_bytes=60\n\
                 disk_after-suite_total_bytes=100\ndisk_after-suite_available_bytes=50\n",
            ),
            sccache: None,
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&both).expect("one observation").state,
        RecordState::CompletedWithRecord
    );

    let one = normalize(
        &inventory().expect("inventory"),
        &run("Kani PR", "pull_request", 1).expect("run"),
        &jobs,
        &[Artefact {
            record: record(
                "disk_after-install_total_bytes=100\ndisk_after-install_available_bytes=60\n",
            ),
            sccache: None,
        }],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&one).expect("one observation").state,
        RecordState::RecordInvalid
    );
}
