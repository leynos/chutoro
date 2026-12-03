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
use chutoro_test_support::ci::ci_telemetry::rest::{Run, parse_jobs_pages};
use chutoro_test_support::ci::ci_telemetry::sccache::SccacheStats;
use chutoro_test_support::ci::ci_telemetry::schema::{
    MAX_PROBLEM_CHARS, MAX_PROBLEMS, SCHEMA_VERSION, is_identifier,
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
}
