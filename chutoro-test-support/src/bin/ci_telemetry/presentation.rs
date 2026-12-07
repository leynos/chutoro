//! Render the collector's stable human- and machine-readable outputs.
//!
//! The series TSV and the health Markdown table are presentation, not
//! telemetry logic: they fix the column order downstream readers depend on
//! and escape hostile published values so one value cannot forge a column or
//! a row. Both renderers live here so the format has one owner.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use chutoro_test_support::ci::ci_telemetry::health::Health;
use chutoro_test_support::ci::ci_telemetry::observation::Observation;
use chutoro_test_support::ci::ci_telemetry::schema::{CacheRestore, RecordState};
use chutoro_test_support::ci::ci_telemetry::shape::requested_shape;

/// The series table header, kept stable for downstream readers.
pub const SERIES_HEADER: &str = "workflow\tjob\tmatrix\trun_id\tattempt\tstate\tevent\t\
event_arm\trunner_class\trequested_shape\tqueue_wait_seconds\tduration_seconds\t\
conclusion\tcache_restore\tsccache_compile_requests\tsccache_cache_hits\t\
sccache_cache_misses\tsccache_hit_rate\tdisk";

/// Render the selected observations as TSV.
pub fn series_text(observations: &[&Observation]) -> String {
    let mut text = String::new();
    text.push_str(SERIES_HEADER);
    text.push('\n');
    for observation in observations {
        let cache_evidence = observation.cache.as_ref();
        let counters = cache_evidence.and_then(|evidence| evidence.sccache.as_ref());
        writeln!(
            text,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            cell(&observation.workflow),
            cell(&observation.job),
            cell(&observation.matrix_value),
            observation.run_id,
            observation.run_attempt,
            observation.state.as_str(),
            observation.event.as_str(),
            observation.event_arm.map_or("-", |arm| arm.as_str()),
            observation.runner_class.map_or("-", |class| class.as_str()),
            cell(requested_shape(&observation.requested_labels)),
            option_text(observation.queue_wait_seconds),
            option_text(observation.duration_seconds),
            cell(&observation.conclusion),
            cache_evidence.map_or("-", |evidence| evidence.restore.as_str()),
            option_text(counters.map(|entry| entry.compile_requests)),
            option_text(counters.map(|entry| entry.cache_hits)),
            option_text(counters.map(|entry| entry.cache_misses)),
            counters
                .and_then(|entry| entry.hit_rate)
                .map_or_else(|| "-".to_owned(), |rate| format!("{rate:.3}")),
            disk_text(observation),
        )
        .unwrap_or(());
    }
    text
}

/// Render a health summary for a workflow job summary.
pub fn health_markdown(health: &Health) -> String {
    let mut out = String::new();
    out.push_str("### CI telemetry health\n\n");
    write!(
        out,
        "Run {}/{} attempt {}: {} of {} lane instances recorded, {} missing, {} invalid, {} skipped.\n\n",
        markdown_cell(&health.workflow_name),
        health.run_id,
        health.run_attempt,
        health.recorded,
        health.expected,
        health.missing,
        health.invalid,
        health.skipped
    )
    .unwrap_or(());
    out.push_str(
        "| Lane | Matrix | State | Conclusion | Queue s | Duration s | Cache | sccache hit rate | Disk free |\n",
    );
    out.push_str("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for lane in &health.lanes {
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
            health_disk_text(&lane.disk_available_bytes)
        )
        .unwrap_or(());
    }
    out
}

/// Render the started lanes without a valid record as TSV rows.
pub fn missing_text(observations: &[Observation]) -> String {
    let mut text = String::new();
    for observation in observations {
        if matches!(
            observation.state,
            RecordState::CompletedWithoutRecord | RecordState::RecordInvalid
        ) {
            writeln!(
                text,
                "{}\t{}\t{}\t{}",
                cell(&observation.workflow),
                cell(&observation.job),
                cell(&observation.matrix_value),
                observation.state.as_str()
            )
            .unwrap_or(());
        }
    }
    text
}

/// Render one TSV cell, replacing delimiters so a hostile published value
/// cannot forge another column or row.
fn cell(value: &str) -> String {
    value.replace(['\t', '\n', '\r'], " ")
}

/// Render an optional whole number.
fn option_text(value: Option<u64>) -> String {
    value.map_or_else(|| "-".to_owned(), |number| number.to_string())
}

/// Render the disk checkpoints as one TSV field.
fn disk_text(observation: &Observation) -> String {
    if observation.disk.is_empty() {
        return "-".to_owned();
    }
    observation
        .disk
        .iter()
        .map(|(label, reading)| {
            format!(
                "{}:{}/{}",
                cell(label),
                reading.available_bytes,
                reading.total_bytes
            )
        })
        .collect::<Vec<_>>()
        .join(";")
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

/// Render the health disk readings as one Markdown cell.
fn health_disk_text(disk: &BTreeMap<String, u64>) -> String {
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
    //! Tests for the stable renderers.

    use super::*;
    use chutoro_test_support::ci::ci_telemetry::observation::LaneIdentity;
    use chutoro_test_support::ci::ci_telemetry::record::DiskReading;
    use chutoro_test_support::ci::ci_telemetry::rest::Run;
    use chutoro_test_support::ci::ci_telemetry::schema::{Event, RecordState};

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
            Event::PullRequest,
        );
        observation.state = state;
        observation.conclusion = "success".to_owned();
        observation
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
        let markdown = health_markdown(&Health::from_observations(None, &[hostile]));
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
        let markdown = health_markdown(&health);
        assert!(markdown.contains("`build-test`"));
        assert!(markdown.contains("record-invalid"));
    }

    #[test]
    fn the_series_header_names_every_column() {
        let header = SERIES_HEADER.split('\t').collect::<Vec<_>>();
        assert_eq!(header.len(), 19);
        assert_eq!(header.get(9), Some(&"requested_shape"));
    }
}
