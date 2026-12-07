//! Tests for lane and matrix selection.

use rstest::rstest;

use super::super::*;
use super::support::*;
use crate::ci::ci_telemetry::schema::RecordState;

/// One skipped-lane case: a lane GitHub declined to start.
struct Skipped {
    /// Reported job name.
    name: &'static str,
    /// Requested runner labels.
    labels: &'static [&'static str],
    /// Workflow display name.
    workflow: &'static str,
    /// Event that started the run.
    event: &'static str,
}

#[rstest]
#[case::unexpanded_matrix(Skipped {
    name: "property-tests-pr",
    labels: &[],
    workflow: "Property Tests",
    event: "schedule",
})]
#[case::declined_job(Skipped {
    name: "build-test",
    labels: &["ubuntu-latest"],
    workflow: "CI",
    event: "pull_request",
})]
fn a_skipped_job_needs_no_record(#[case] skipped: Skipped) {
    let jobs = vec![job(skipped.name, "skipped", skipped.labels, false).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run(skipped.workflow, skipped.event, 1).expect("run"),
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
fn an_unrepresentable_matrix_value_is_invalid() {
    let jobs = vec![
        job(
            "property-tests-pr (hnsw,mst)",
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
        &[],
    )
    .expect("join must succeed");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(observation.state, RecordState::RecordInvalid);
    assert!(
        observation
            .problems
            .iter()
            .any(|problem| problem.contains("bounded identifier")),
        "an unrepresentable matrix identity must explain itself: {:?}",
        observation.problems
    );
    assert!(!normalized.health().ok);
}

#[test]
fn a_cancelled_unrepresentable_matrix_value_is_skipped() {
    let jobs = vec![job("property-tests-pr (hnsw,mst)", "cancelled", &[], true).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("Property Tests", "pull_request", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(
        observation.state,
        RecordState::Skipped,
        "cancellation keeps its documented exception"
    );
    assert!(
        normalized.health().ok,
        "cancellation is not a health failure"
    );
}

#[test]
fn a_long_matrix_name_still_matches_its_lane() {
    let matrix = "a".repeat(50);
    let name = format!("property-tests-pr ({matrix})");
    let jobs = vec![job(&name, "success", &["self-hosted"], true).expect("job")];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("Property Tests", "pull_request", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    let observation = first(&normalized).expect("one observation");
    assert_eq!(observation.state, RecordState::CompletedWithoutRecord);
    assert_eq!(observation.matrix_value, matrix);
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
fn a_run_that_has_not_completed_is_rejected() {
    let mut running = run("CI", "pull_request", 1).expect("run");
    running.status = "in_progress".to_owned();
    let error = normalize(&inventory().expect("inventory"), &running, &[], &[])
        .expect_err("an unfinished run must be rejected");
    assert_eq!(error, NormalizeError::NotCompleted);
}

#[test]
fn only_jobs_from_the_run_attempt_are_matched() {
    // A jobs payload spanning attempts must not pair a record with another
    // attempt's timing or identity.
    let mut stale = job("build-test", "success", &["self-hosted"], true).expect("job");
    stale.run_attempt = Some(2);
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &[stale],
        &[],
    )
    .expect("join must succeed");
    assert_eq!(normalized.observations, Vec::new());
    assert!(!normalized.structural_ok);

    let mut current = job("build-test", "success", &["self-hosted"], true).expect("job");
    current.run_attempt = Some(2);
    let matching = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 2).expect("run"),
        &[current],
        &[],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&matching).expect("one observation").state,
        RecordState::CompletedWithoutRecord
    );
}

#[test]
fn a_job_without_an_attempt_is_attributed_to_the_run() {
    let mut unlabelled = job("build-test", "success", &["self-hosted"], true).expect("job");
    unlabelled.run_attempt = None;
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 2).expect("run"),
        &[unlabelled],
        &[],
    )
    .expect("join must succeed");
    assert_eq!(
        first(&normalized).expect("one observation").state,
        RecordState::CompletedWithoutRecord
    );
}

#[test]
fn an_overlong_unrelated_job_name_is_ignored() {
    let mut noisy = job("build-test", "success", &["self-hosted"], true).expect("job");
    noisy.name = "x".repeat(128);
    let jobs = vec![
        job("build-test", "success", &["self-hosted"], true).expect("job"),
        noisy,
    ];
    let normalized = normalize(
        &inventory().expect("inventory"),
        &run("CI", "pull_request", 1).expect("run"),
        &jobs,
        &[],
    )
    .expect("join must succeed");
    assert_eq!(normalized.observations.len(), 1);
    assert!(normalized.structural_ok);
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
