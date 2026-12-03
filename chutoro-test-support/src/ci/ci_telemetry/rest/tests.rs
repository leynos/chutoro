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
fn a_job_without_an_attempt_is_left_unknown() {
    let page =
        r#"{"jobs":[{"id":1,"name":"build-test","status":"completed","conclusion":"success"}]}"#;
    let jobs = parse_jobs_pages(page).expect("jobs must parse");
    assert_eq!(jobs.first().and_then(|job| job.run_attempt), None);
}

#[test]
fn a_reusable_workflow_job_name_is_accepted() {
    let page = r#"{"jobs":[{"id":1,"name":"automerge / build","status":"completed","conclusion":"success","run_attempt":1}]}"#;
    let jobs = parse_jobs_pages(page).expect("an unmapped job must not reject the page");
    assert_eq!(
        jobs.first().map(|job| job.name.as_str()),
        Some("automerge / build")
    );
}

#[test]
fn an_overlong_job_name_is_accepted_at_the_boundary() {
    let matrix = vec!["a"; 100].join(", ");
    let name = format!("property-tests-pr ({matrix})");
    let page =
        format!(r#"{{"jobs":[{{"id":1,"name":"{name}","status":"completed","run_attempt":1}}]}}"#);
    let jobs = parse_jobs_pages(&page).expect("an unrelated name must not reject the page");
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
fn a_page_without_the_jobs_member_is_rejected() {
    assert_eq!(parse_jobs_pages("{}"), Err(RestError::NotJson));
    assert_eq!(parse_jobs_pages(r#"{"jobs":[]}"#), Ok(Vec::new()));
}

#[test]
fn input_with_no_page_is_rejected() {
    assert_eq!(parse_jobs_pages(""), Err(RestError::NotJson));
    assert_eq!(parse_jobs_pages("   \n"), Err(RestError::NotJson));
}

#[test]
fn a_malformed_page_is_rejected() {
    assert_eq!(parse_jobs_pages("{"), Err(RestError::NotJson));
}
