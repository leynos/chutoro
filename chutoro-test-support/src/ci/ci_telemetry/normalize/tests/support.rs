//! Tests for joining REST jobs with lane records.

use super::super::*;
use crate::ci::ci_telemetry::inventory::Inventory;
use crate::ci::ci_telemetry::observation::Observation;
use crate::ci::ci_telemetry::rest::{Job, Run, parse_jobs_pages};

/// Return the single observation a one-lane fixture produces.
pub(super) fn first(normalized: &NormalizedRun) -> Option<&Observation> {
    normalized.observations.first()
}

const REPOSITORY_LANES: &str = include_str!("../../../../../../tools/ci-telemetry/lanes.toml");

/// Synthetic lanes appended to the repository inventory.
///
/// The paid inventory no longer contains a matrix lane or a disk-only lane,
/// so the join tests keep their own declarations. They exercise the real
/// matcher and evidence rules without asserting that the repository still
/// carries those shapes.
const SYNTHETIC_LANES: &str = "\n[[workflow]]\nfile = \"property-tests.yml\"\n\
name = \"Property Tests\"\n\n\
[[workflow.lane]]\njob = \"property-tests-pr\"\nmatrix_axis = \"suite\"\n\n\
[[workflow]]\nfile = \"kani-pr.yml\"\nname = \"Kani PR\"\n\n\
[[workflow.lane]]\njob = \"kani\"\ndisk_checkpoints = [\"after-install\", \"after-suite\"]\n";

/// The repository inventory.
pub(super) fn inventory() -> Result<Inventory, String> {
    Inventory::parse(&format!("{REPOSITORY_LANES}{SYNTHETIC_LANES}"))
        .map_err(|error| error.to_string())
}

/// A completed run of `name`.
pub(super) fn run(name: &str, event: &str, attempt: u32) -> Result<Run, String> {
    Run::parse(&format!(
        r#"{{"id":7,"name":"{name}","event":"{event}","run_attempt":{attempt},
            "created_at":"2026-12-03T12:00:00Z","status":"completed",
            "conclusion":"success"}}"#
    ))
    .map_err(|error| error.to_string())
}

/// One completed job starting ten seconds after creation.
pub(super) fn job(
    name: &str,
    conclusion: &str,
    labels: &[&str],
    started: bool,
) -> Result<Job, String> {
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
pub(super) const BUILD_CACHE: &str = "cache_kind=sccache\ncache_restore=exact-hit\n\
                           cache_reset=success\nsccache_status=ok";

/// A record for `ci.yml:build-test`.
pub(super) fn build_record(attempt: u32, cache: &str) -> String {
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
pub(super) const SCCACHE: &str = r#"{"stats":{"compile_requests":10,
    "cache_hits":{"counts":{"Rust":5}},"cache_misses":{"counts":{"Rust":5}}},
    "cache_size":1024,"max_cache_size":2048}"#;

/// Normalize one build-test job with the supplied artefacts.
pub(super) fn normalize_build(artefacts: &[Artefact]) -> Result<NormalizedRun, String> {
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
