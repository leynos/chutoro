//! Read the authoritative run and job data GitHub's REST API returns.
//!
//! Queue wait, duration, conclusion, and requested labels come from here
//! rather than from the lane, because the API is authoritative for them and a
//! lane record cannot be trusted to describe its own billing. The payloads
//! are reduced to bounded fields immediately; unknown REST fields are ignored
//! so a routine API addition does not break collection.

use serde::Deserialize;
use thiserror::Error;

use super::schema::{
    Event, MAX_FIELD_CHARS, MAX_LABELS, is_display_name, is_identifier, is_runner_label,
};

/// The run fields the collector needs.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Run {
    /// Run identifier.
    pub id: u64,
    /// Workflow display name, which is what `workflow_run` matches.
    pub name: String,
    /// Event that started the run.
    pub event: String,
    /// Attempt number of this run.
    pub run_attempt: u32,
    /// Creation timestamp.
    pub created_at: String,
    /// Status such as `completed`.
    pub status: String,
    /// Conclusion once the run has finished.
    #[serde(default)]
    pub conclusion: Option<String>,
}

/// One job from a jobs page.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Job {
    /// Job identifier.
    pub id: u64,
    /// Reported job name, which includes the matrix value when expanded.
    pub name: String,
    /// Status such as `completed`.
    pub status: String,
    /// Conclusion once the job has finished.
    #[serde(default)]
    pub conclusion: Option<String>,
    /// Creation timestamp, which starts the queue wait.
    #[serde(default)]
    pub created_at: Option<String>,
    /// Start timestamp, which ends the queue wait.
    #[serde(default)]
    pub started_at: Option<String>,
    /// Completion timestamp, which ends the duration.
    #[serde(default)]
    pub completed_at: Option<String>,
    /// Attempt this job belongs to.
    #[serde(default = "default_attempt")]
    pub run_attempt: u32,
    /// Requested runner labels.
    #[serde(default)]
    pub labels: Vec<String>,
}

/// One page of the jobs endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct JobsPage {
    /// Jobs on this page.
    #[serde(default)]
    pub jobs: Vec<Job>,
}

/// A problem with a REST payload.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RestError {
    /// The payload is not JSON in the expected shape.
    #[error("the REST payload is not valid JSON for its endpoint")]
    NotJson,
    /// The payload is larger than the collector allows.
    #[error("the REST payload exceeds its page bound")]
    TooManyPages,
    /// A run field is outside its bound.
    #[error("the REST run has an invalid {0} field")]
    InvalidRun(&'static str),
    /// A job field is outside its bound.
    #[error("the REST job has an invalid {0} field")]
    InvalidJob(&'static str),
    /// The run's event is not one the inventory describes.
    #[error("the REST run has an unsupported event {0:?}")]
    UnsupportedEvent(String),
}

/// The largest number of pages the collector accepts from `gh api --paginate`.
const MAX_PAGES: usize = 50;

/// The largest number of jobs one page set may carry.
const MAX_JOBS: usize = 2_000;

/// The default attempt number when GitHub omits it.
const fn default_attempt() -> u32 {
    1
}

impl Run {
    /// Parse and validate one run payload.
    ///
    /// # Errors
    ///
    /// Returns [`RestError`] when the payload is not JSON, a field exceeds
    /// its bound, or the event is not part of the closed vocabulary.
    pub fn parse(input: &str) -> Result<Self, RestError> {
        let run: Self = serde_json::from_str(input).map_err(|_| RestError::NotJson)?;
        run.validate()?;
        Ok(run)
    }

    /// Validate the run's bounded fields.
    fn validate(&self) -> Result<(), RestError> {
        validate_run_identity(self)?;
        validate_run_event(self)?;
        validate_run_status(self)?;
        validate_run_timestamp(self)
    }

    /// Return the run's event in the closed vocabulary.
    ///
    /// # Errors
    ///
    /// Returns [`RestError::UnsupportedEvent`] if the event is unknown.
    pub fn event(&self) -> Result<Event, RestError> {
        Event::parse(&self.event).ok_or_else(|| RestError::UnsupportedEvent(self.event.clone()))
    }
}

impl Job {
    /// Validate the job's bounded fields.
    fn validate(&self) -> Result<(), RestError> {
        validate_job_identity(self)?;
        validate_job_name(self)?;
        validate_job_status(self)?;
        validate_job_labels(self)?;
        validate_job_timestamps(self)
    }
}

/// Validate the run's identifiers and display name.
fn validate_run_identity(run: &Run) -> Result<(), RestError> {
    if run.id == 0 {
        return Err(RestError::InvalidRun("id"));
    }
    if run.run_attempt == 0 {
        return Err(RestError::InvalidRun("run_attempt"));
    }
    if is_display_name(&run.name) {
        return Ok(());
    }
    Err(RestError::InvalidRun("name"))
}

/// Validate the run's event against the closed vocabulary.
fn validate_run_event(run: &Run) -> Result<(), RestError> {
    if run.event.chars().count() > MAX_FIELD_CHARS {
        return Err(RestError::InvalidRun("event"));
    }
    if Event::parse(&run.event).is_none() {
        return Err(RestError::UnsupportedEvent(run.event.clone()));
    }
    Ok(())
}

/// Validate the run's status and conclusion.
fn validate_run_status(run: &Run) -> Result<(), RestError> {
    if !is_status(&run.status) {
        return Err(RestError::InvalidRun("status"));
    }
    let Some(conclusion) = &run.conclusion else {
        return Ok(());
    };
    if is_conclusion(conclusion) {
        return Ok(());
    }
    Err(RestError::InvalidRun("conclusion"))
}

/// Validate the run's creation timestamp.
fn validate_run_timestamp(run: &Run) -> Result<(), RestError> {
    if run.created_at.is_empty() {
        return Err(RestError::InvalidRun("created_at"));
    }
    if run.created_at.chars().count() > MAX_FIELD_CHARS {
        return Err(RestError::InvalidRun("created_at"));
    }
    Ok(())
}

/// Validate the job's identifiers.
const fn validate_job_identity(job: &Job) -> Result<(), RestError> {
    if job.id == 0 {
        return Err(RestError::InvalidJob("id"));
    }
    if job.run_attempt == 0 {
        return Err(RestError::InvalidJob("run_attempt"));
    }
    Ok(())
}

/// Validate the job's reported name, plain or matrix-expanded.
fn validate_job_name(job: &Job) -> Result<(), RestError> {
    if is_identifier(&job.name) {
        return Ok(());
    }
    if is_matrix_name(&job.name) {
        return Ok(());
    }
    Err(RestError::InvalidJob("name"))
}

/// Validate the job's status and conclusion.
fn validate_job_status(job: &Job) -> Result<(), RestError> {
    if !is_status(&job.status) {
        return Err(RestError::InvalidJob("status"));
    }
    let Some(conclusion) = &job.conclusion else {
        return Ok(());
    };
    if is_conclusion(conclusion) {
        return Ok(());
    }
    Err(RestError::InvalidJob("conclusion"))
}

/// Validate the job's requested runner labels.
fn validate_job_labels(job: &Job) -> Result<(), RestError> {
    if job.labels.len() > MAX_LABELS {
        return Err(RestError::InvalidJob("labels"));
    }
    for label in &job.labels {
        if !is_runner_label(label) {
            return Err(RestError::InvalidJob("labels"));
        }
    }
    Ok(())
}

/// Validate the job's optional timestamps.
fn validate_job_timestamps(job: &Job) -> Result<(), RestError> {
    for timestamp in [&job.created_at, &job.started_at, &job.completed_at]
        .into_iter()
        .flatten()
    {
        if timestamp.chars().count() > MAX_FIELD_CHARS {
            return Err(RestError::InvalidJob("timestamp"));
        }
    }
    Ok(())
}

/// Parse one or more concatenated jobs pages, as `gh api --paginate` emits.
///
/// # Errors
///
/// Returns [`RestError`] when a page is not JSON, more pages than the
/// internal bound appear, the total job count exceeds its bound, or a job
/// field is outside its bound.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::rest::parse_jobs_pages;
///
/// let page = r#"{"jobs":[{"id":1,"name":"build-test","status":"completed",
///   "conclusion":"success","run_attempt":1}]}"#;
/// let jobs = parse_jobs_pages(page).expect("jobs must parse");
/// assert_eq!(jobs[0].name, "build-test");
/// ```
pub fn parse_jobs_pages(input: &str) -> Result<Vec<Job>, RestError> {
    let stream = serde_json::Deserializer::from_str(input).into_iter::<JobsPage>();
    let mut jobs = Vec::new();
    for (index, parsed_page) in stream.enumerate() {
        if index >= MAX_PAGES {
            return Err(RestError::TooManyPages);
        }
        let page = parsed_page.map_err(|_| RestError::NotJson)?;
        extend_jobs(&mut jobs, page.jobs)?;
    }
    Ok(jobs)
}

/// Validate and append one page's jobs, enforcing the total bound.
fn extend_jobs(jobs: &mut Vec<Job>, page: Vec<Job>) -> Result<(), RestError> {
    for job in page {
        job.validate()?;
        jobs.push(job);
        if jobs.len() > MAX_JOBS {
            return Err(RestError::TooManyPages);
        }
    }
    Ok(())
}

/// Report whether `value` is a bounded GitHub status token.
fn is_status(value: &str) -> bool {
    is_token(value)
}

/// Report whether `value` is a bounded GitHub conclusion token.
fn is_conclusion(value: &str) -> bool {
    is_token(value)
}

/// Report whether `value` is a lowercase underscore-separated token.
fn is_token(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= 32
        && value.chars().all(|ch| ch.is_ascii_lowercase() || ch == '_')
}

/// Report whether `value` is a job name with an expanded matrix value.
fn is_matrix_name(value: &str) -> bool {
    let Some((job, rest)) = value.split_once(" (") else {
        return false;
    };
    let Some(matrix) = rest.strip_suffix(')') else {
        return false;
    };
    if !is_identifier(job) {
        return false;
    }
    matrix.split(", ").all(is_identifier)
}

#[cfg(test)]
mod tests {
    //! Tests for the REST payload readers.

    use super::*;

    fn run(event: &str) -> String {
        format!(
            r#"{{"id":7,"name":"CI","event":"{event}","run_attempt":1,
                "created_at":"2026-12-03T12:00:00Z","status":"completed",
                "conclusion":"success"}}"#
        )
    }

    #[test]
    fn a_run_parses() {
        let parsed = Run::parse(&run("pull_request")).expect("run must parse");
        assert_eq!(parsed.event().expect("event"), Event::PullRequest);
    }

    #[test]
    fn an_unsupported_event_is_rejected() {
        assert_eq!(
            Run::parse(&run("repository_dispatch")),
            Err(RestError::UnsupportedEvent(
                "repository_dispatch".to_owned()
            ))
        );
    }

    #[test]
    fn concatenated_job_pages_are_read() {
        let page = r#"{"jobs":[{"id":1,"name":"build-test","status":"completed","conclusion":"success","run_attempt":1}]}"#;
        let jobs = parse_jobs_pages(&format!("{page}\n{page}")).expect("jobs must parse");
        assert_eq!(jobs.len(), 2);
    }

    #[test]
    fn a_matrix_job_name_is_accepted() {
        let page = r#"{"jobs":[{"id":1,"name":"property-tests-pr (hnsw)","status":"completed","conclusion":"success","run_attempt":1}]}"#;
        let jobs = parse_jobs_pages(page).expect("jobs must parse");
        assert_eq!(
            jobs.first().map(|job| job.name.as_str()),
            Some("property-tests-pr (hnsw)")
        );
    }

    #[test]
    fn a_multi_axis_matrix_job_name_is_accepted() {
        let page = r#"{"jobs":[{"id":1,"name":"property-tests-weekly (hnsw, ci)","status":"completed","conclusion":"success","run_attempt":1}]}"#;
        let jobs = parse_jobs_pages(page).expect("jobs must parse");
        assert_eq!(jobs.len(), 1);
    }

    #[test]
    fn an_oversized_label_list_is_rejected() {
        let labels = (0..17)
            .map(|n| format!("\"l{n}\""))
            .collect::<Vec<_>>()
            .join(",");
        let page = format!(
            r#"{{"jobs":[{{"id":1,"name":"kani","status":"completed","run_attempt":1,"labels":[{labels}]}}]}}"#
        );
        assert_eq!(
            parse_jobs_pages(&page),
            Err(RestError::InvalidJob("labels"))
        );
    }

    #[test]
    fn a_malformed_page_is_rejected() {
        assert_eq!(parse_jobs_pages("{"), Err(RestError::NotJson));
    }
}
