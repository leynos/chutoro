//! Property tests for the hostile-input boundary.
//!
//! Every parser that accepts an artefact or a REST payload must return a
//! typed error or an in-bounds value for an arbitrary string. The join is
//! checked separately: an arbitrary record may be rejected, but it must never
//! panic and must never produce an observation with more than the bounded
//! number of problems.

use chutoro_test_support::ci::ci_telemetry::inventory::Inventory;
use chutoro_test_support::ci::ci_telemetry::normalize::{Artefact, normalize};
use chutoro_test_support::ci::ci_telemetry::record::{LaneRecord, lenient_identity};
use chutoro_test_support::ci::ci_telemetry::rest::{RestError, Run, parse_jobs_pages};
use chutoro_test_support::ci::ci_telemetry::sccache::SccacheStats;
use chutoro_test_support::ci::ci_telemetry::schema::{
    MAX_FIELD_CHARS, MAX_LABELS, MAX_PROBLEM_CHARS, MAX_PROBLEMS, SCHEMA_VERSION, is_identifier,
};
use proptest::prelude::*;

/// The repository inventory.
const LANES: &str = include_str!("../../tools/ci-telemetry/lanes.toml");

/// A fixed, valid run for the join.
const RUN: &str = r#"{"id":7,"name":"CI","event":"pull_request","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z","status":"completed","conclusion":"success"}"#;

/// A fixed, valid build-test job.
const JOBS: &str = r#"{"jobs":[{"id":2,"name":"build-test","status":"completed",
"conclusion":"success","run_attempt":1,
"created_at":"2026-12-03T12:00:00Z",
"started_at":"2026-12-03T12:00:10Z",
"completed_at":"2026-12-03T12:01:10Z",
"labels":["self-hosted","ubicloud-standard-4"]}]}"#;

/// A valid no-cache build-test record with the supplied run identity.
fn build_record(run_id: u64, attempt: u32) -> String {
    format!(
        "schema_version=1\nworkflow=ci.yml\njob=build-test\n\
         matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
         event_arm=pull-request\nrunner_class=paid\nrunner_environment=self-hosted\n\
         run_id={run_id}\nrun_attempt={attempt}\ncache_kind=none\n\
         cache_restore=not-applicable\ncache_reset=not-applicable\n\
         sccache_status=not-applicable\n"
    )
}

/// A valid sccache build-test record with the supplied run identity.
fn sccache_record(run_id: u64, attempt: u32) -> String {
    format!(
        "schema_version=1\nworkflow=ci.yml\njob=build-test\n\
         matrix_axis=none\nmatrix_value=none\nevent=pull_request\n\
         event_arm=pull-request\nrunner_class=paid\nrunner_environment=self-hosted\n\
         run_id={run_id}\nrun_attempt={attempt}\ncache_kind=sccache\n\
         cache_restore=exact-hit\ncache_reset=success\nsccache_status=ok\n\
         disk_start_total_bytes=100\ndisk_start_available_bytes=80\n\
         disk_end_total_bytes=100\ndisk_end_available_bytes=40\n"
    )
}

proptest! {
    /// Arbitrary record text is rejected or parsed, never a panic.
    #[test]
    fn arbitrary_record_text_is_safe(record in any::<String>()) {
        if let Ok(parsed) = LaneRecord::parse(&record) {
            prop_assert_eq!(parsed.schema_version, SCHEMA_VERSION);
        }
        if let Some(identity) = lenient_identity(&record) {
            prop_assert!(is_identifier(&identity.workflow));
            prop_assert!(is_identifier(&identity.job));
        }
    }

    /// Arbitrary sccache text is rejected or parsed, never a panic.
    #[test]
    fn arbitrary_sccache_text_is_safe(payload in any::<String>()) {
        if let Ok(stats) = SccacheStats::parse(&payload) {
            let denominator = stats.cache_hits.saturating_add(stats.cache_misses);
            prop_assert_eq!(stats.hit_rate.is_none(), denominator == 0);
        }
    }

    /// A structured record parses, and one broken field rejects it.
    #[test]
    fn a_structured_record_parses_and_a_broken_one_is_rejected(
        run_id in 1u64..1_000_000,
        attempt in 1u32..100,
    ) {
        let record = build_record(run_id, attempt);
        prop_assert!(LaneRecord::parse(&record).is_ok());
        let broken = record.replace("event_arm=pull-request", "event_arm=scheduled");
        prop_assert!(LaneRecord::parse(&broken).is_err());
    }

    /// A structured sccache payload parses and keeps the hit-rate rule.
    #[test]
    fn a_structured_sccache_payload_parses(
        hits in 0u64..1_000_000,
        misses in 0u64..1_000_000,
    ) {
        let payload = format!(
            r#"{{"stats":{{"compile_requests":{hits},"cache_hits":{{"counts":{{"Rust":{hits}}}}},"cache_misses":{{"counts":{{"Rust":{misses}}}}}}}}}"#
        );
        let stats = SccacheStats::parse(&payload).expect("structured payload must parse");
        let denominator = stats.cache_hits.saturating_add(stats.cache_misses);
        prop_assert_eq!(stats.hit_rate.is_none(), denominator == 0);
    }

    /// Arbitrary run text is rejected or parsed with bounded fields.
    #[test]
    fn arbitrary_run_payloads_stay_bounded(payload in any::<String>()) {
        if let Ok(run) = Run::parse(&payload) {
            prop_assert!(run.id > 0);
            prop_assert!(run.run_attempt > 0);
            prop_assert!(run.name.chars().count() <= MAX_FIELD_CHARS);
            prop_assert!(run.event.chars().count() <= MAX_FIELD_CHARS);
            prop_assert!(run.created_at.chars().count() <= MAX_FIELD_CHARS);
        }
    }

    /// Arbitrary jobs text is rejected or parsed with bounded jobs.
    #[test]
    fn arbitrary_jobs_payloads_stay_bounded(payload in any::<String>()) {
        if let Ok(jobs) = parse_jobs_pages(&payload) {
            for job in &jobs {
                prop_assert!(job.id > 0);
                prop_assert!(job.run_attempt.is_none_or(|attempt| attempt > 0));
                prop_assert!(job.name.chars().count() <= MAX_FIELD_CHARS);
                prop_assert!(job.labels.len() <= MAX_LABELS);
                prop_assert!(
                    job.labels
                        .iter()
                        .all(|label| label.chars().count() <= MAX_FIELD_CHARS)
                );
            }
        }
    }

    /// A structured run parses, and an over-long name is rejected.
    #[test]
    fn a_structured_run_parses_and_an_over_long_name_is_rejected(
        run_id in 1u64..1_000_000,
        attempt in 1u32..100,
    ) {
        let valid = format!(
            r#"{{"id":{run_id},"name":"CI","event":"pull_request","run_attempt":{attempt},"created_at":"2026-12-03T12:00:00Z","status":"completed","conclusion":"success"}}"#
        );
        let run = Run::parse(&valid).expect("structured run must parse");
        prop_assert_eq!(run.id, run_id);
        prop_assert_eq!(run.run_attempt, attempt);

        let name = "x".repeat(MAX_FIELD_CHARS + 1);
        let oversized = valid.replace("\"CI\"", &format!("\"{name}\""));
        prop_assert_eq!(
            Run::parse(&oversized),
            Err(RestError::InvalidRun("name"))
        );
    }

    /// A structured jobs page parses, and an over-long name is rejected.
    #[test]
    fn a_structured_jobs_page_parses_and_an_over_long_name_is_rejected(count in 1usize..8) {
        let jobs = (0..count)
            .map(|index| {
                format!(
                    r#"{{"id":{},"name":"build-test","status":"completed","conclusion":"success","run_attempt":1}}"#,
                    index + 1
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let parsed = parse_jobs_pages(&format!(r#"{{"jobs":[{jobs}]}}"#))
            .expect("structured page must parse");
        prop_assert_eq!(parsed.len(), count);
        prop_assert!(
            parsed
                .iter()
                .all(|job| job.name.chars().count() <= MAX_FIELD_CHARS)
        );

        let name = "x".repeat(MAX_FIELD_CHARS + 1);
        let oversized = format!(
            r#"{{"jobs":[{{"id":1,"name":"{name}","status":"completed","run_attempt":1}}]}}"#
        );
        prop_assert_eq!(
            parse_jobs_pages(&oversized),
            Err(RestError::InvalidJob("name"))
        );
    }

    /// Arbitrary artefact content produces bounded observations.
    #[test]
    fn arbitrary_artefacts_stay_bounded(
        record in any::<String>(),
        sccache in proptest::option::of(any::<String>()),
    ) {
        let inventory = Inventory::parse(LANES).expect("inventory must parse");
        let run = Run::parse(RUN).expect("run must parse");
        let jobs = parse_jobs_pages(JOBS).expect("jobs must parse");
        let artefacts = [Artefact { record, sccache }];
        let normalized = normalize(&inventory, &run, &jobs, &artefacts)
            .expect("a fixed valid run must join");
        for observation in &normalized.observations {
            prop_assert!(observation.problems.len() <= MAX_PROBLEMS);
            prop_assert!(
                observation
                    .problems
                    .iter()
                    .all(|problem| problem.chars().count() <= MAX_PROBLEM_CHARS)
            );
        }
    }

    /// A recognised artefact exercises evidence validation without relying on
    /// accidental identity generation: the lane identity is complete and the
    /// inventory-valid, while the sccache payload is arbitrary.
    #[test]
    fn a_recognised_artefact_with_arbitrary_sccache_stays_bounded(
        sccache in any::<String>(),
    ) {
        let inventory = Inventory::parse(LANES).expect("inventory must parse");
        let run = Run::parse(RUN).expect("run must parse");
        let jobs = parse_jobs_pages(JOBS).expect("jobs must parse");
        let artefacts = [Artefact {
            record: sccache_record(7, 1),
            sccache: Some(sccache),
        }];
        let normalized = normalize(&inventory, &run, &jobs, &artefacts)
            .expect("a fixed valid run must join");
        let observation = normalized.observations.first().expect("build-test lane");
        prop_assert_eq!(&observation.job, "build-test");
        prop_assert!(observation.problems.len() <= MAX_PROBLEMS);
    }
}
