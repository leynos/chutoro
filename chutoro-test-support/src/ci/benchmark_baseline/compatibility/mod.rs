//! Decide whether two baseline trees can be compared.
//!
//! Compatibility is a pure check over two manifests. It rejects different
//! schemas, Criterion versions, Rust toolchains, benchmark targets,
//! measurement arguments, and benchmark environment values, because a
//! comparison across any of those measures the configuration rather than the
//! code. Identifiers present on only one side are reported but do not fail:
//! they cannot be compared, and hiding them would make a shrinking benchmark
//! set look healthy.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};

mod fields;

use fields::{
    check_baseline_names, check_reserved_baseline_names, check_schemas, check_target,
    check_tool_versions,
};

use super::BaselineError;
use super::error::DirectoryOverlap;
use super::manifest::{BaselineCase, BaselineManifest};
use super::preflight::ComparableCase;

/// Result of a successful compatibility check.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Compatibility {
    /// Identifiers present on both sides, sorted by identifier.
    pub comparable: Vec<ComparableCase>,
    /// Identifiers present only on the current side, sorted.
    pub new_unverified: Vec<String>,
    /// Identifiers present only on the reference side, sorted.
    pub removed: Vec<String>,
}

/// Check that a reference manifest and a current manifest can be compared.
///
/// # Errors
///
/// Returns [`BaselineError`] naming the incompatible field, the duplicate identifier, the empty comparable set, or the missing required file.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::benchmark_baseline::compatibility::check;
/// use chutoro_test_support::ci::benchmark_baseline::{
///     BaselineCase, BaselineManifest, RequiredFiles, ToolVersions,
/// };
/// use std::collections::BTreeMap;
/// use std::path::Path;
///
/// fn manifest(baseline: &str, full_id: &str) -> BaselineManifest {
///     BaselineManifest {
///         schema_version: 1,
///         revision: "abc".to_owned(),
///         bench: "hnsw".to_owned(),
///         baseline: baseline.to_owned(),
///         output_root: Path::new("/work/target/criterion").to_path_buf(),
///         tool_versions: ToolVersions {
///             criterion: "0.5.1".to_owned(),
///             cargo: "cargo 1.99.1".to_owned(),
///             rustc: "rustc 1.99.1".to_owned(),
///         },
///         bench_arguments: vec!["--noplot".to_owned()],
///         environment: BTreeMap::new(),
///         cases: vec![BaselineCase {
///             full_id: full_id.to_owned(),
///             directory_name: full_id.to_owned(),
///             relative_directory: full_id.into(),
///             required_files: RequiredFiles {
///                 benchmark: true,
///                 estimates: true,
///                 sample: true,
///             },
///         }],
///     }
/// }
///
/// let reference = manifest("ci-reference", "fixture/alpha");
/// let current = manifest("ci-current", "fixture/alpha");
/// let compatibility = check(&reference, &current).expect("manifests are compatible");
/// assert_eq!(compatibility.comparable.len(), 1);
/// ```
pub fn check(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<Compatibility, BaselineError> {
    check_schemas(reference, current)?;
    check_tool_versions(reference, current)?;
    check_target(reference, current)?;
    check_baseline_names(reference, current)?;
    check_reserved_baseline_names(reference, current)?;

    let mut reference_cases = case_map(reference)?;
    let current_cases = case_map(current)?;
    let mut comparable = Vec::new();
    let mut new_unverified = Vec::new();
    let mut removed = Vec::new();

    for (full_id, current_case) in &current_cases {
        match reference_cases.remove(full_id) {
            Some(reference_case) => comparable.push(ComparableCase {
                full_id: full_id.clone(),
                reference_directory: reference_case.relative_directory.clone(),
                current_directory: current_case.relative_directory.clone(),
            }),
            None => new_unverified.push(full_id.clone()),
        }
    }
    removed.extend(reference_cases.into_keys());
    comparable.sort_by(|left, right| left.full_id.cmp(&right.full_id));
    new_unverified.sort();
    removed.sort();

    if comparable.is_empty() {
        return Err(BaselineError::EmptyComparable {
            bench: reference.bench.clone(),
            reference_baseline: reference.baseline.clone(),
            current_baseline: current.baseline.clone(),
            remedy: "confirm that both measurements ran the same benchmark target and filter",
        });
    }

    check_required_files(reference, current, &comparable)?;
    check_directory_overlaps(reference, current, &comparable)?;

    Ok(Compatibility {
        comparable,
        new_unverified,
        removed,
    })
}

/// Reject identifier directories that staging or cleanup would touch.
///
/// Criterion nests identifier directories as `<group>/<function>/<value>`.
/// One identifier's directory can therefore equal or sit beneath another
/// identifier's staged reference baseline (`<directory>/<baseline>`) or its
/// stale `change` directory, which staging overwrites or removes. Both would
/// corrupt the tree before the comparison. Identifiers that are merely nested
/// without occupying one of those paths remain comparable.
fn check_directory_overlaps(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    comparable: &[ComparableCase],
) -> Result<(), BaselineError> {
    check_current_directory_overlaps(current, &reference.baseline, comparable)?;
    check_reference_source_overlaps(reference, current, comparable)
}

/// Reject write paths that would touch another identifier's directory.
fn check_current_directory_overlaps(
    current: &BaselineManifest,
    reference_baseline: &str,
    comparable: &[ComparableCase],
) -> Result<(), BaselineError> {
    for case in comparable {
        let operations = [
            ("staging", case.current_directory.join(reference_baseline)),
            (
                "stale-change removal",
                case.current_directory.join("change"),
            ),
        ];
        for other in &current.cases {
            let overlap = operations.iter().find(|(_, path)| {
                other.relative_directory == *path || other.relative_directory.starts_with(path)
            });
            if let Some((kind, path)) = overlap {
                return Err(BaselineError::OverlappingPaths(Box::new(
                    DirectoryOverlap {
                        id: other.full_id.clone(),
                        directory: other.relative_directory.clone(),
                        other_id: case.full_id.clone(),
                        kind,
                        path: path.clone(),
                        remedy: "rename the benchmark group, function, or parameter so no \
                                 identifier directory equals or sits beneath another \
                                 identifier's baseline or change directory",
                    },
                )));
            }
        }
    }

    Ok(())
}

/// Reject a staging write that would replace another identifier's source.
///
/// When both manifests share an output root, or one root contains the other,
/// a staging destination or `change` cleanup can equal or cover another
/// comparable identifier's reference baseline. Staging would then copy the
/// wrong measurements for the second identifier.
fn check_reference_source_overlaps(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    comparable: &[ComparableCase],
) -> Result<(), BaselineError> {
    for case in comparable {
        let writes = [
            (
                "staging",
                current
                    .output_root
                    .join(&case.current_directory)
                    .join(&reference.baseline),
            ),
            (
                "stale-change removal",
                current
                    .output_root
                    .join(&case.current_directory)
                    .join("change"),
            ),
        ];
        for other in comparable {
            let source = reference
                .output_root
                .join(&other.reference_directory)
                .join(&reference.baseline);
            // A case may copy its own reference data onto an identical
            // destination. Any other overlap, including strict containment,
            // would replace or delete the source mid-transfer.
            if other.full_id == case.full_id && writes[0].1 == source {
                continue;
            }
            if writes.iter().any(|(_, path)| paths_overlap(path, &source)) {
                return Err(BaselineError::OverlappingPaths(Box::new(
                    DirectoryOverlap {
                        id: other.full_id.clone(),
                        directory: other.reference_directory.clone(),
                        other_id: case.full_id.clone(),
                        kind: "reference source",
                        path: other.reference_directory.join(&reference.baseline),
                        remedy: "stage the two revisions into separate output roots, or \
                                 rename the benchmark group, function, or parameter so \
                                 the paths do not overlap",
                    },
                )));
            }
        }
    }

    Ok(())
}

/// Return `true` when one path is the other or contains it.
fn paths_overlap(left: &Path, right: &Path) -> bool {
    left == right || left.starts_with(right) || right.starts_with(left)
}

/// Build a map from identifier to case, rejecting duplicates.
fn case_map(manifest: &BaselineManifest) -> Result<HashMap<String, &BaselineCase>, BaselineError> {
    let mut cases: HashMap<String, &BaselineCase> = HashMap::new();
    for case in &manifest.cases {
        match cases.entry(case.full_id.clone()) {
            Entry::Occupied(existing) => {
                return Err(BaselineError::DuplicateId {
                    id: case.full_id.clone(),
                    first: case_path(manifest, existing.get()),
                    second: case_path(manifest, case),
                    remedy: "delete the stale baseline tree and rerun the save step",
                });
            }
            Entry::Vacant(slot) => {
                slot.insert(case);
            }
        }
    }

    Ok(cases)
}

/// Return the `benchmark.json` path for one case.
fn case_path(manifest: &BaselineManifest, case: &BaselineCase) -> PathBuf {
    manifest
        .output_root
        .join(&case.relative_directory)
        .join(&manifest.baseline)
        .join("benchmark.json")
}

/// Reject comparable identifiers that lack files Criterion needs.
fn check_required_files(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    comparable: &[ComparableCase],
) -> Result<(), BaselineError> {
    let reference_cases = case_lookup(reference);
    let current_cases = case_lookup(current);
    for comparable_case in comparable {
        check_one_side(
            reference,
            reference_cases
                .get(comparable_case.full_id.as_str())
                .copied(),
            &comparable_case.full_id,
        )?;
        check_one_side(
            current,
            current_cases.get(comparable_case.full_id.as_str()).copied(),
            &comparable_case.full_id,
        )?;
    }

    Ok(())
}

/// Index a manifest's cases by identifier.
fn case_lookup(manifest: &BaselineManifest) -> HashMap<&str, &BaselineCase> {
    manifest
        .cases
        .iter()
        .map(|case| (case.full_id.as_str(), case))
        .collect()
}

/// Reject one side of a comparable identifier when a file is absent.
fn check_one_side(
    manifest: &BaselineManifest,
    case: Option<&BaselineCase>,
    full_id: &str,
) -> Result<(), BaselineError> {
    let Some(recorded) = case else {
        return Err(BaselineError::MissingRequiredFile {
            id: full_id.to_owned(),
            path: manifest.output_root.join(&manifest.baseline),
            remedy: "rerun inventory and staging against the same manifests",
        });
    };
    let required = recorded.required_files;
    let baseline_directory = manifest
        .output_root
        .join(&recorded.relative_directory)
        .join(&manifest.baseline);
    for (present, file) in [
        (required.benchmark, "benchmark.json"),
        (required.estimates, "estimates.json"),
        (required.sample, "sample.json"),
    ] {
        if !present {
            return Err(BaselineError::MissingRequiredFile {
                id: recorded.full_id.clone(),
                path: baseline_directory.join(file),
                remedy: "delete the partial baseline and rerun the save step",
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests;
