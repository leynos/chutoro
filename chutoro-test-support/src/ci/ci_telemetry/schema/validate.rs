//! Bounds checks for the identifiers and labels that cross the pipeline.

use super::{MAX_FIELD_CHARS, MAX_PROBLEM_CHARS};

/// Report whether `value` is a bounded identifier or matrix value.
///
/// Examples
/// ```
/// use chutoro_test_support::ci::ci_telemetry::schema::is_identifier;
///
/// assert!(is_identifier("build-test"));
/// assert!(is_identifier("hnsw_ef_sweep"));
/// assert!(!is_identifier("two words"));
/// assert!(!is_identifier(""));
/// ```
#[must_use]
pub fn is_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_FIELD_CHARS
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

/// Report whether `value` is a bounded workflow file name.
#[must_use]
pub fn is_workflow_file(value: &str) -> bool {
    is_identifier(value)
        && !value.starts_with('.')
        && std::path::Path::new(value)
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("yml") || extension.eq_ignore_ascii_case("yaml")
            })
}

/// Report whether `value` is a bounded human display name.
///
/// The collector receives a workflow's display name, which may contain
/// spaces and parentheses (`Coverage (main)`), so it is bounded but not
/// restricted to identifier characters. Control characters are refused.
#[must_use]
pub fn is_display_name(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_FIELD_CHARS
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, ' ' | '(' | ')' | '.' | '_' | '-'))
}

/// Report whether `value` is a bounded human-readable problem note.
#[must_use]
pub fn is_problem_note(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_PROBLEM_CHARS
        && value.chars().all(|ch| {
            ch.is_ascii_alphanumeric()
                || matches!(ch, ' ' | '(' | ')' | '.' | '_' | '-' | ',' | ':')
        })
}

/// Report whether `value` is a bounded runner label.
///
/// Runner labels are matched case-insensitively by GitHub and a self-hosted
/// runner may carry an estate label such as `Linux` or `X64` beside its
/// custom one, so this accepts mixed case. The purpose here is bounding, not
/// normalising.
#[must_use]
pub fn is_runner_label(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_FIELD_CHARS
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, ' ' | '.' | '_' | '-'))
}

#[cfg(test)]
mod tests {
    //! Tests for the bounded-value checks.

    use super::{is_identifier, is_workflow_file};
    use crate::ci::ci_telemetry::schema::MAX_FIELD_CHARS;

    #[test]
    fn identifiers_are_bounded_and_restricted() {
        assert!(is_identifier("build-test"));
        assert!(!is_identifier("build test"));
        assert!(!is_identifier(&"a".repeat(MAX_FIELD_CHARS + 1)));
    }

    #[test]
    fn workflow_files_need_a_yaml_suffix() {
        assert!(is_workflow_file("ci.yml"));
        assert!(is_workflow_file("kani-pr.yaml"));
        assert!(!is_workflow_file("ci"));
        assert!(!is_workflow_file(".github/workflows/ci.yml"));
    }

    #[test]
    fn extensions_are_compared_without_case() {
        assert!(is_workflow_file("ci.YML"));
        assert!(is_workflow_file("ci.Yaml"));
    }
}
