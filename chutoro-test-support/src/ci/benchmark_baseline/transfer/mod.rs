//! Transfer reference baselines into the current Criterion tree.
//!
//! Criterion loads a baseline from the directory named by `--load-baseline`
//! and compares against the directory named by `--baseline`, both beneath the
//! current output root. Reference measurements therefore have to be copied
//! into the current tree before the comparison runs. Each identifier is copied
//! through a temporary sibling directory and renamed into place only after its
//! required files validate, so an interrupted copy cannot destroy the previous
//! destination.

use std::path::{Path, PathBuf};

use super::error::BaselineError;
use super::preflight::ComparableCase;
use super::{is_portable_baseline_name, is_reserved_baseline_name};

/// Files Criterion needs to compare one identifier.
/// Inputs to the staging transfer.
#[derive(Clone, Copy, Debug)]
pub struct StageRequest<'a> {
    /// Resolved reference output root.
    pub reference_root: &'a Path,
    /// Resolved current output root.
    pub current_root: &'a Path,
    /// Reference baseline directory name.
    pub reference_baseline: &'a str,
    /// Identifiers present on both sides.
    pub comparable: &'a [ComparableCase],
}

/// One identifier whose reference data was staged.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StagedCase {
    /// Criterion's full benchmark identifier.
    pub full_id: String,
    /// Destination baseline directory.
    pub destination: PathBuf,
}

/// Result of a successful staging transfer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageOutcome {
    /// Identifiers whose reference data is now in the current tree.
    pub staged: Vec<StagedCase>,
    /// Anchored, escaped filter selecting exactly those identifiers.
    pub filter: String,
}

/// Copy every comparable reference baseline into the current tree.
///
/// # Errors
///
/// Returns an error when a required source or copied file is missing, a copy
/// or rename fails, or stale change estimates cannot be removed. Existing
/// destinations are preserved when a copy fails.
///
/// # Examples
///
/// ```no_run
/// use std::path::Path;
/// use chutoro_test_support::ci::benchmark_baseline::preflight::ComparableCase;
/// use chutoro_test_support::ci::benchmark_baseline::transfer::{
///     StageRequest, stage,
/// };
///
/// let comparable = [ComparableCase {
///     full_id: "fixture/alpha".to_owned(),
///     reference_directory: "fixture/alpha".into(),
///     current_directory: "fixture/alpha".into(),
/// }];
/// let outcome = stage(&StageRequest {
///     reference_root: Path::new("/reference/target/criterion"),
///     current_root: Path::new("/current/target/criterion"),
///     reference_baseline: "ci-reference",
///     comparable: &comparable,
/// })
/// .expect("reference data must stage");
/// assert!(!outcome.filter.is_empty());
/// ```
pub fn stage(request: &StageRequest<'_>) -> Result<StageOutcome, BaselineError> {
    stage_inner(request, &|_| None)
}

/// Return a diagnostic message when the copy at `index` must fail.
///
/// Production always passes a no-op injector; tests use it to prove that an
/// interrupted copy preserves the existing destination.
type FaultInjector<'a> = &'a dyn Fn(usize) -> Option<&'static str>;

mod transaction;

/// Shared staging implementation with a fault injection point.
fn stage_inner(
    request: &StageRequest<'_>,
    inject: FaultInjector<'_>,
) -> Result<StageOutcome, BaselineError> {
    validate_reference_baseline(request.reference_baseline)?;
    ensure_distinct_output_roots(request.reference_root, request.current_root)?;
    let staged = transaction::run(request, inject)?;
    let ids: Vec<String> = request
        .comparable
        .iter()
        .map(|case| case.full_id.clone())
        .collect();
    Ok(StageOutcome {
        staged,
        filter: build_filter(&ids),
    })
}

/// Reject a baseline name that is reserved, aliased, or non-portable.
fn validate_reference_baseline(name: &str) -> Result<(), BaselineError> {
    let incompatible = |remedy: &'static str| BaselineError::Incompatible {
        field: "baseline name",
        reference: name.to_owned(),
        current: name.to_owned(),
        remedy,
    };
    if is_reserved_baseline_name(name) {
        return Err(incompatible(
            "choose a baseline name other than `change` or `new`",
        ));
    }
    if !is_portable_baseline_name(name) {
        return Err(incompatible(
            "use a single ASCII baseline name of letters, digits, hyphens, or underscores",
        ));
    }

    Ok(())
}

/// Reject output roots that are equal, symlink-aliased, or nested.
///
/// Staging copies into the current root and removes stale `change`
/// directories there, so the reference root must be disjoint from it. Every
/// exposed staging path calls this before touching the filesystem.
pub(crate) fn ensure_distinct_output_roots(
    reference: &Path,
    current: &Path,
) -> Result<(), BaselineError> {
    let reference_root =
        std::fs::canonicalize(reference).map_err(|source| BaselineError::OutputRoot {
            reason: format!(
                "cannot resolve the reference output root {}: {source}",
                reference.display()
            ),
            remedy: "measure the reference revision into an existing output root",
        })?;
    let current_root =
        std::fs::canonicalize(current).map_err(|source| BaselineError::OutputRoot {
            reason: format!(
                "cannot resolve the current output root {}: {source}",
                current.display()
            ),
            remedy: "measure the current revision into an existing output root",
        })?;
    if roots_overlap(&reference_root, &current_root) {
        return Err(BaselineError::Incompatible {
            field: "output roots",
            reference: reference.display().to_string(),
            current: current.display().to_string(),
            remedy: "measure the reference and current revisions into separate output roots",
        });
    }

    Ok(())
}

/// Return whether two canonical roots are equal or nested.
fn roots_overlap(reference: &Path, current: &Path) -> bool {
    reference == current || reference.starts_with(current) || current.starts_with(reference)
}

/// Build an anchored, escaped regular expression selecting exactly `ids`.
///
/// Criterion matches its positional filter as a regular expression. Anchoring
/// and escaping is what keeps a current-only identifier from being selected,
/// which would make strict baseline comparison panic on a missing baseline.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::transfer::build_filter;
///
/// let filter = build_filter(&["fixture/alpha/n=1".to_owned(), "fixture/beta".to_owned()]);
/// assert_eq!(filter, "^(fixture/alpha/n=1|fixture/beta)$");
/// ```
#[must_use]
pub fn build_filter(ids: &[String]) -> String {
    let escaped: Vec<String> = ids.iter().map(|id| escape_regex(id)).collect();
    format!("^({})$", escaped.join("|"))
}

/// Escape the characters Criterion's regular expression treats specially.
fn escape_regex(id: &str) -> String {
    const SPECIAL: &str = r"\.^$*+?()[]{}|";
    let mut escaped = String::with_capacity(id.len());
    for character in id.chars() {
        if SPECIAL.contains(character) {
            escaped.push('\\');
        }
        escaped.push(character);
    }

    escaped
}

/// A copy fault used by unit tests to prove destination preservation.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StageFault {
    /// Fail after the first file of the first identifier is copied.
    AfterFirstCopy,
}

/// Stage with a test-only fault injection point.
#[cfg(test)]
fn stage_with_fault(
    request: &StageRequest<'_>,
    fault: StageFault,
) -> Result<StageOutcome, BaselineError> {
    stage_inner(request, &move |index| {
        if fault == StageFault::AfterFirstCopy && index == 0 {
            Some("injected copy failure")
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests;
