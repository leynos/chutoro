//! Summarize whether a run's started lanes reported valid evidence.
//!
//! Health is deliberately stricter than a count of uploaded files: a lane that
//! started and wrote nothing is `missing`, and a lane whose record failed
//! validation is `invalid`. Reconciliation fails on either, so telemetry that
//! stops working becomes visible instead of reading as a quiet run.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use super::observation::Observation;
use super::schema::{CacheRestore, MAX_PROBLEMS, RecordState, SCHEMA_VERSION};

/// One lane's health summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HealthLane {
    /// Workflow file name.
    pub workflow: String,
    /// Job identifier.
    pub job: String,
    /// Matrix axis, or `none`.
    pub matrix_axis: String,
    /// Matrix value, or `none`.
    pub matrix_value: String,
    /// Evidence state.
    pub state: RecordState,
    /// Job conclusion from REST.
    pub conclusion: String,
    /// Queue wait in seconds.
    pub queue_wait_seconds: Option<u64>,
    /// Job duration in seconds.
    pub duration_seconds: Option<u64>,
    /// Cache restore classification.
    pub cache_restore: Option<CacheRestore>,
    /// sccache hit rate.
    pub sccache_hit_rate: Option<f64>,
    /// Free bytes per disk checkpoint.
    pub disk_available_bytes: BTreeMap<String, u64>,
    /// Reasons a record failed validation.
    pub problems: Vec<String>,
}

/// The health of one run attempt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Health {
    /// Schema version of this summary.
    pub schema_version: u32,
    /// Run identifier, or zero when no record carried one.
    pub run_id: u64,
    /// Run attempt, or zero when no record carried one.
    pub run_attempt: u32,
    /// Workflow file name, or empty when no record carried one.
    pub workflow: String,
    /// Workflow display name, or empty when no record carried one.
    pub workflow_name: String,
    /// Whether the jobs payload contained any inventory lane.
    pub structural_ok: bool,
    /// Whether every started lane has a valid record.
    pub ok: bool,
    /// Number of lane instances expected in the run.
    pub expected: usize,
    /// Number of lanes with a valid record.
    pub recorded: usize,
    /// Number of started lanes with no record.
    pub missing: usize,
    /// Number of lanes whose record failed validation.
    pub invalid: usize,
    /// Number of lanes GitHub did not start.
    pub skipped: usize,
    /// Per-lane summaries, ordered by identity.
    pub lanes: Vec<HealthLane>,
}

impl Health {
    /// Build health from normalized observations.
    ///
    /// `run` supplies the identity when there are no observations; otherwise
    /// the first observation supplies it. Pass `None` when reading published
    /// records and an empty file is the whole input.
    #[must_use]
    pub fn from_observations(
        run: Option<(&str, &str, u64, u32)>,
        observations: &[Observation],
    ) -> Self {
        let (workflow, workflow_name, run_id, run_attempt) = observations
            .first()
            .map(|observation| {
                (
                    observation.workflow.clone(),
                    observation.workflow_name.clone(),
                    observation.run_id,
                    observation.run_attempt,
                )
            })
            .or_else(|| {
                run.map(|(file, name, id, attempt)| (file.to_owned(), name.to_owned(), id, attempt))
            })
            .unwrap_or_default();
        let lanes: Vec<_> = observations.iter().map(HealthLane::from).collect();
        let recorded = count_state(&lanes, RecordState::CompletedWithRecord);
        let missing = count_state(&lanes, RecordState::CompletedWithoutRecord);
        let invalid = count_state(&lanes, RecordState::RecordInvalid);
        let skipped = count_state(&lanes, RecordState::Skipped);
        let structural_ok = !lanes.is_empty();
        Self {
            schema_version: SCHEMA_VERSION,
            run_id,
            run_attempt,
            workflow,
            workflow_name,
            structural_ok,
            ok: structural_ok && missing == 0 && invalid == 0,
            expected: lanes.len(),
            recorded,
            missing,
            invalid,
            skipped,
            lanes,
        }
    }

    /// Render a Markdown summary for a workflow job summary.
    #[must_use]
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("### CI telemetry health\n\n");
        write!(
            out,
            "Run {}/{} attempt {}: {} of {} lane instances recorded, {} missing, {} invalid, {} skipped.\n\n",
            markdown_cell(&self.workflow_name),
            self.run_id,
            self.run_attempt,
            self.recorded,
            self.expected,
            self.missing,
            self.invalid,
            self.skipped
        )
        .unwrap_or(());
        out.push_str(
            "| Lane | Matrix | State | Conclusion | Queue s | Duration s | Cache | sccache hit rate | Disk free |\n",
        );
        out.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
        for lane in &self.lanes {
            writeln!(
                out,
                "| `{}` | `{}` | `{}` | `{}` | {} | {} | {} | {} | {} |",
                markdown_cell(&lane.job),
                markdown_cell(&lane.matrix_value),
                lane.state.as_str(),
                markdown_cell(&lane.conclusion),
                option_text(lane.queue_wait_seconds),
                option_text(lane.duration_seconds),
                lane.cache_restore.map_or("-", CacheRestore::as_str),
                lane.sccache_hit_rate
                    .map_or_else(|| "-".to_owned(), |rate| format!("{rate:.3}")),
                disk_text(&lane.disk_available_bytes)
            )
            .unwrap_or(());
        }
        out
    }
}

impl From<&Observation> for HealthLane {
    fn from(observation: &Observation) -> Self {
        Self {
            workflow: observation.workflow.clone(),
            job: observation.job.clone(),
            matrix_axis: observation.matrix_axis.clone(),
            matrix_value: observation.matrix_value.clone(),
            state: observation.state,
            conclusion: observation.conclusion.clone(),
            queue_wait_seconds: observation.queue_wait_seconds,
            duration_seconds: observation.duration_seconds,
            cache_restore: observation.cache.as_ref().map(|cache| cache.restore),
            sccache_hit_rate: observation
                .cache
                .as_ref()
                .and_then(|cache| cache.sccache.as_ref())
                .and_then(|stats| stats.hit_rate),
            disk_available_bytes: observation
                .disk
                .iter()
                .map(|(label, reading)| (label.clone(), reading.available_bytes))
                .collect(),
            problems: observation
                .problems
                .iter()
                .take(MAX_PROBLEMS)
                .cloned()
                .collect(),
        }
    }
}

/// Count lanes in one state.
fn count_state(lanes: &[HealthLane], state: RecordState) -> usize {
    lanes.iter().filter(|lane| lane.state == state).count()
}

/// Render an optional number for a table cell.
fn option_text(value: Option<u64>) -> String {
    value.map_or_else(|| "-".to_owned(), |number| number.to_string())
}

/// Escape one Markdown table cell, so a published value cannot add a column
/// or a row.
fn markdown_cell(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '|' => escaped.push_str("\\|"),
            '`' => escaped.push('\''),
            '\n' | '\r' | '\t' => escaped.push(' '),
            other => escaped.push(other),
        }
    }
    escaped
}

/// Render the disk checkpoints as one table cell.
fn disk_text(disk: &BTreeMap<String, u64>) -> String {
    if disk.is_empty() {
        return "-".to_owned();
    }
    disk.iter()
        .map(|(label, available)| format!("{}:{available}", markdown_cell(label)))
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    //! Tests for the health summary.

    use super::*;
    use crate::ci::ci_telemetry::observation::LaneIdentity;
    use crate::ci::ci_telemetry::record::DiskReading;
    use crate::ci::ci_telemetry::rest::Run;

    fn run() -> Run {
        Run {
            id: 9,
            name: "CI".to_owned(),
            event: "pull_request".to_owned(),
            run_attempt: 1,
            created_at: "2026-12-03T12:00:00Z".to_owned(),
            status: "completed".to_owned(),
            conclusion: Some("success".to_owned()),
        }
    }

    fn observation(state: RecordState) -> Observation {
        let run = run();
        let mut observation = Observation::empty(
            LaneIdentity {
                workflow: "ci.yml",
                workflow_name: "CI",
                job: "build-test",
                matrix_axis: "none",
                matrix_value: "none",
            },
            &run,
            super::super::schema::Event::PullRequest,
        );
        observation.state = state;
        observation.conclusion = "success".to_owned();
        observation
    }

    #[test]
    fn a_missing_record_makes_health_fail() {
        let health = Health::from_observations(
            Some(("ci.yml", "CI", 9, 1)),
            &[observation(RecordState::CompletedWithoutRecord)],
        );
        assert!(!health.ok);
        assert_eq!(health.missing, 1);
    }

    #[test]
    fn a_valid_record_makes_health_pass() {
        let health = Health::from_observations(
            Some(("ci.yml", "CI", 9, 1)),
            &[observation(RecordState::CompletedWithRecord)],
        );
        assert!(health.ok);
        assert_eq!(health.recorded, 1);
    }

    #[test]
    fn health_prefers_the_observation_identity() {
        let health = Health::from_observations(
            Some(("other.yml", "Other", 1, 2)),
            &[observation(RecordState::CompletedWithRecord)],
        );
        assert_eq!(health.run_id, 9);
        assert_eq!(health.workflow, "ci.yml");
        assert_eq!(health.run_attempt, 1);
    }

    #[test]
    fn health_derives_identity_from_the_first_observation() {
        let health =
            Health::from_observations(None, &[observation(RecordState::CompletedWithRecord)]);
        assert_eq!(health.run_id, 9);
        assert_eq!(health.run_attempt, 1);
        assert_eq!(health.workflow, "ci.yml");
    }

    #[test]
    fn health_uses_the_supplied_identity_without_observations() {
        let health = Health::from_observations(Some(("ci.yml", "CI", 9, 1)), &[]);
        assert_eq!(health.run_id, 9);
        assert_eq!(health.workflow, "ci.yml");
    }

    #[test]
    fn an_empty_run_is_not_healthy() {
        let health = Health::from_observations(Some(("ci.yml", "CI", 9, 1)), &[]);
        assert!(!health.ok);
        assert_eq!(health.expected, 0);
    }

    #[test]
    fn the_markdown_escapes_table_delimiters() {
        let mut hostile = observation(RecordState::CompletedWithRecord);
        hostile.matrix_value = "linux|extra".to_owned();
        hostile.conclusion = "success\n| forged".to_owned();
        hostile.disk.insert(
            "lab|el".to_owned(),
            DiskReading {
                total_bytes: 10,
                available_bytes: 7,
            },
        );
        let markdown = Health::from_observations(None, &[hostile]).markdown();
        assert!(markdown.contains("linux\\|extra"));
        assert!(markdown.contains("success \\| forged"));
        assert!(markdown.contains("lab\\|el:7"));
    }

    #[test]
    fn the_markdown_names_every_lane() {
        let health = Health::from_observations(
            Some(("ci.yml", "CI", 9, 1)),
            &[observation(RecordState::RecordInvalid)],
        );
        let markdown = health.markdown();
        assert!(markdown.contains("`build-test`"));
        assert!(markdown.contains("record-invalid"));
    }
}
