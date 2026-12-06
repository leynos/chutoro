//! The bounded runner-shape vocabulary shared by the join and the series.
//!
//! GitHub reports the labels a job requested, not a placement decision. The
//! join uses the same labels to decide whether a record's runner class agrees
//! with REST, and the series prints the shape a reviewer reads, so one list
//! owns the mapping in both places.

/// The paid runner shapes this repository requests.
pub const PAID_SHAPES: [&str; 2] = ["ubicloud-standard-2", "ubicloud-standard-4"];

/// The labels GitHub attaches to its own hosted runners.
pub const GITHUB_SHAPES: [&str; 5] = [
    "ubuntu-latest",
    "ubuntu-24.04",
    "ubuntu-22.04",
    "windows-latest",
    "macos-latest",
];

/// The label GitHub adds to a runner a repository hosts itself.
pub const SELF_HOSTED_LABEL: &str = "self-hosted";

/// Return the bounded runner shape the REST labels requested.
///
/// A Ubicloud run may report only its shape label, so the paid shapes are
/// checked before the generic markers. An unrecognised estate label is
/// `unknown` rather than a guess.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::shape::requested_shape;
///
/// let paid = vec!["self-hosted".to_owned(), "ubicloud-standard-2".to_owned()];
/// assert_eq!(requested_shape(&paid), "ubicloud-standard-2");
/// assert_eq!(requested_shape(&["ubuntu-latest".to_owned()]), "github-hosted");
/// assert_eq!(requested_shape(&["custom-pool".to_owned()]), "unknown");
/// ```
#[must_use]
pub fn requested_shape(labels: &[String]) -> &str {
    if let Some(shape) = labels
        .iter()
        .find(|label| PAID_SHAPES.contains(&label.as_str()))
    {
        return shape;
    }
    if labels.iter().any(|label| label == SELF_HOSTED_LABEL) {
        return SELF_HOSTED_LABEL;
    }
    if labels
        .iter()
        .any(|label| GITHUB_SHAPES.contains(&label.as_str()))
    {
        return "github-hosted";
    }
    "unknown"
}
