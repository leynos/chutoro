//! Tests for the lane record parser.

use rstest::rstest;

use super::*;

/// A complete record with the given cache block.
fn record(cache: &str) -> String {
    format!(
        "schema_version=1\n\
             workflow=ci.yml\n\
             job=build-test\n\
             matrix_axis=none\n\
             matrix_value=none\n\
             event=pull_request\n\
             event_arm=pull-request\n\
             runner_class=paid\n\
             runner_environment=self-hosted\n\
             run_id=42\n\
             run_attempt=2\n\
             {cache}\n"
    )
}

const NO_CACHE: &str = "cache_kind=none\ncache_restore=not-applicable\n\
                            cache_reset=not-applicable\nsccache_status=not-applicable";

#[test]
fn a_complete_record_parses() {
    let parsed = LaneRecord::parse(&record(NO_CACHE)).expect("record must parse");
    assert_eq!(parsed.run_attempt, 2);
    assert_eq!(parsed.event_arm, EventArm::PullRequest);
    assert!(parsed.disk.is_empty());
}

#[test]
fn a_missing_key_is_rejected() {
    let input = record(NO_CACHE).replace("job=build-test\n", "");
    assert_eq!(
        LaneRecord::parse(&input),
        Err(RecordError::MissingKey("job"))
    );
}

#[test]
fn a_duplicate_key_is_rejected() {
    let input = record(NO_CACHE).replace("job=build-test\n", "job=build-test\njob=build-test\n");
    assert_eq!(
        LaneRecord::parse(&input),
        Err(RecordError::DuplicateKey("job".to_owned()))
    );
}

#[test]
fn an_unknown_key_is_rejected() {
    let input = record(NO_CACHE).replace("run_id=42", "run_id=42\ncache_key=secret");
    assert_eq!(
        LaneRecord::parse(&input),
        Err(RecordError::UnknownKey("cache_key".to_owned()))
    );
}

#[rstest]
#[case::mismatched_arm(
    &[("event_arm=pull-request", "event_arm=scheduled")],
    "event and event_arm disagree"
)]
#[case::mismatched_runner_class(
    &[("runner_class=paid", "runner_class=hosted")],
    "runner_class does not match runner_environment"
)]
#[case::cache_on_a_lane_without_one(
    &[("cache_restore=not-applicable", "cache_restore=miss")],
    "a lane without a cache must report no cache evidence"
)]
#[case::sccache_without_a_reset(
    &[
        ("cache_kind=none", "cache_kind=sccache"),
        ("cache_restore=not-applicable", "cache_restore=prefix-hit"),
        ("cache_reset=not-applicable", "cache_reset=skipped"),
        ("sccache_status=not-applicable", "sccache_status=ok"),
    ],
    "an sccache lane must reset its counters before reporting"
)]
fn an_inconsistent_record_is_rejected(
    #[case] replacements: &[(&str, &str)],
    #[case] reason: &'static str,
) {
    let input = replacements
        .iter()
        .fold(record(NO_CACHE), |text, (from, to)| text.replace(from, to));
    assert_eq!(
        LaneRecord::parse(&input),
        Err(RecordError::Inconsistent(reason))
    );
}

#[test]
fn a_fallback_arm_must_use_github_hosting() {
    let hosted = record(NO_CACHE)
        .replace("event_arm=pull-request", "event_arm=fork-fallback")
        .replace("runner_class=paid", "runner_class=hosted")
        .replace(
            "runner_environment=self-hosted",
            "runner_environment=github-hosted",
        );
    assert!(LaneRecord::parse(&hosted).is_ok());

    let paid = hosted
        .replace("runner_class=hosted", "runner_class=paid")
        .replace(
            "runner_environment=github-hosted",
            "runner_environment=self-hosted",
        );
    assert_eq!(
        LaneRecord::parse(&paid),
        Err(RecordError::Inconsistent(
            "a fallback arm must use GitHub hosting"
        ))
    );
}

#[test]
fn an_sccache_record_parses() {
    let cache = "cache_kind=sccache\ncache_restore=prefix-hit\n\
                     cache_reset=success\nsccache_status=ok";
    let parsed = LaneRecord::parse(&record(cache)).expect("record must parse");
    assert_eq!(parsed.cache_restore, CacheRestore::PrefixHit);
    assert_eq!(parsed.sccache_status, SccacheStatus::Ok);
}

#[test]
fn disk_readings_must_be_complete_and_possible() {
    let with_disk = |suffix: &str| {
        record(NO_CACHE).replace("run_attempt=2\n", &format!("run_attempt=2\n{suffix}"))
    };
    assert_eq!(
        LaneRecord::parse(&with_disk("disk_start_total_bytes=100\n")),
        Err(RecordError::IncompleteDiskReading("start".to_owned()))
    );
    assert_eq!(
        LaneRecord::parse(&with_disk(
            "disk_start_total_bytes=100\ndisk_start_available_bytes=200\n"
        )),
        Err(RecordError::ImpossibleDiskReading("start".to_owned()))
    );
    let parsed = LaneRecord::parse(&with_disk(
        "disk_start_total_bytes=100\ndisk_start_available_bytes=40\n",
    ))
    .expect("record must parse");
    assert_eq!(
        parsed
            .disk
            .get("start")
            .map(|reading| reading.available_bytes),
        Some(40)
    );
}

#[test]
fn a_matrix_value_without_its_axis_is_rejected() {
    let input = record(NO_CACHE).replace("matrix_value=none", "matrix_value=hnsw");
    assert!(matches!(
        LaneRecord::parse(&input),
        Err(RecordError::Inconsistent(_))
    ));
}

#[test]
fn lenient_identity_recovers_an_attribution() {
    let identity = lenient_identity("bogus\nworkflow=ci.yml\njob=build-test\n").expect("identity");
    assert_eq!(identity.workflow, "ci.yml");
    assert_eq!(identity.matrix_axis, "none");
}

#[test]
fn lenient_identity_needs_a_workflow_and_job() {
    assert!(lenient_identity("workflow=ci.yml\n").is_none());
}

#[test]
fn lenient_identity_reads_a_bounded_prefix_of_an_oversized_record() {
    let mut input = String::from("workflow=ci.yml\njob=build-test\n");
    input.push_str(&"x".repeat(MAX_RECORD_BYTES));
    let identity = lenient_identity(&input).expect("the prefix must attribute the record");
    assert_eq!(identity.workflow, "ci.yml");
    assert_eq!(identity.job, "build-test");
}
