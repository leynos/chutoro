//! Compatibility checks over the scalar fields of two manifests.

use std::collections::BTreeMap;

use super::super::manifest::BaselineManifest;
use super::super::{BaselineError, SCHEMA_VERSION, SUPPORTED_CRITERION_VERSION};

/// Check that both manifests use the schema this helper understands.
pub(super) fn check_schemas(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    // A path is deliberately not constructed here: the caller-supplied
    // manifest path is only known at the file-read boundary, which validates
    // the schema against the real path. An in-memory caller gets the side.
    for (side, manifest) in [("reference", reference), ("current", current)] {
        if manifest.schema_version != SCHEMA_VERSION {
            return Err(BaselineError::Schema {
                location: format!("the {side} manifest for {}", manifest.bench),
                found: manifest.schema_version,
                expected: SCHEMA_VERSION,
                remedy: "regenerate both manifests with this helper version",
            });
        }
    }

    Ok(())
}

/// Check Criterion, Rust, target, arguments, and environment compatibility.
pub(super) fn check_tool_versions(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    if reference.tool_versions.criterion != SUPPORTED_CRITERION_VERSION
        || current.tool_versions.criterion != SUPPORTED_CRITERION_VERSION
    {
        return Err(BaselineError::Incompatible {
            field: "criterion version support",
            reference: reference.tool_versions.criterion.clone(),
            current: current.tool_versions.criterion.clone(),
            remedy: "validate the pinned Criterion layout before changing this helper",
        });
    }
    require_equal(
        "criterion version",
        &reference.tool_versions.criterion,
        &current.tool_versions.criterion,
    )?;
    require_equal(
        "rustc -Vv",
        &reference.tool_versions.rustc,
        &current.tool_versions.rustc,
    )?;

    Ok(())
}

/// Check the benchmark target, arguments, environment, and baseline names.
pub(super) fn check_target(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    require_equal("benchmark target", &reference.bench, &current.bench)?;
    // Compare the token vectors, not their space-joined text: `["a b", "c"]`
    // and `["a", "b", "c"]` join identically but give Criterion a different
    // filter and different options.
    if reference.bench_arguments != current.bench_arguments {
        return Err(BaselineError::Incompatible {
            field: "benchmark arguments",
            reference: quoted_arguments(&reference.bench_arguments),
            current: quoted_arguments(&current.bench_arguments),
            remedy: "measure both revisions with the same tokenised arguments",
        });
    }
    let (reference_environment, current_environment) =
        differing_environment(&reference.environment, &current.environment);
    if !reference_environment.is_empty() || !current_environment.is_empty() {
        return Err(BaselineError::Incompatible {
            field: "CHUTORO_BENCH_* environment",
            reference: reference_environment,
            current: current_environment,
            remedy: "set the same benchmark environment values for both measurements",
        });
    }

    Ok(())
}

/// Render argument vectors with each token quoted.
///
/// Joining with spaces would render `["a b", "c"]` and `["a", "b", "c"]`
/// identically even though Criterion receives different arguments.
pub(super) fn quoted_arguments(arguments: &[String]) -> String {
    let quoted: Vec<String> = arguments
        .iter()
        .map(|argument| format!("{argument:?}"))
        .collect();
    format!("[{}]", quoted.join(", "))
}

/// Reject Criterion's reserved baseline subdirectory names.
///
/// Criterion writes comparison output to `<identifier>/change` and the
/// in-progress measurement to `<identifier>/new`. A baseline named either
/// would be deleted or overwritten by the comparison itself.
pub(super) fn check_reserved_baseline_names(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    for manifest in [reference, current] {
        if super::super::is_reserved_baseline_name(&manifest.baseline) {
            return Err(BaselineError::Incompatible {
                field: "baseline name",
                reference: reference.baseline.clone(),
                current: current.baseline.clone(),
                remedy: "choose a baseline name other than `change` or `new`",
            });
        }
    }

    Ok(())
}

/// Reject staged data that would overwrite the current measurement.
pub(super) fn check_baseline_names(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    reject_non_plain_names(reference, current)?;
    reject_non_portable_names(reference, current)?;
    reject_case_aliases(reference, current)
}

/// Reject names that are not one plain directory component.
fn reject_non_plain_names(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    for manifest in [reference, current] {
        if !super::super::is_plain_baseline_name(&manifest.baseline) {
            return Err(BaselineError::Incompatible {
                field: "baseline name",
                reference: reference.baseline.clone(),
                current: current.baseline.clone(),
                remedy: "use a single plain baseline name without separators, `.`, or `..`",
            });
        }
    }

    Ok(())
}

/// Reject names that a case-insensitive filesystem may alias.
fn reject_non_portable_names(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    for manifest in [reference, current] {
        if !super::super::is_portable_baseline_name(&manifest.baseline) {
            return Err(BaselineError::Incompatible {
                field: "baseline name",
                reference: reference.baseline.clone(),
                current: current.baseline.clone(),
                remedy: "use ASCII letters, digits, hyphens, or underscores",
            });
        }
    }

    Ok(())
}

/// Reject two names that differ only by ASCII case.
fn reject_case_aliases(
    reference: &BaselineManifest,
    current: &BaselineManifest,
) -> Result<(), BaselineError> {
    if reference.baseline.eq_ignore_ascii_case(&current.baseline) {
        return Err(BaselineError::Incompatible {
            field: "baseline names",
            reference: reference.baseline.clone(),
            current: current.baseline.clone(),
            remedy: "save the reference and current measurements under distinct baseline names",
        });
    }

    Ok(())
}

/// Return an error when two values differ./// Return an error when two values differ.
pub(super) fn require_equal(
    field: &'static str,
    reference: &str,
    current: &str,
) -> Result<(), BaselineError> {
    if reference == current {
        return Ok(());
    }

    Err(BaselineError::Incompatible {
        field,
        reference: reference.to_owned(),
        current: current.to_owned(),
        remedy: "measure both revisions with the same toolchain, target, and arguments",
    })
}

/// Render only the environment keys whose values differ.
pub(super) fn differing_environment(
    reference: &BTreeMap<String, String>,
    current: &BTreeMap<String, String>,
) -> (String, String) {
    let mut keys: Vec<&String> = reference.keys().chain(current.keys()).collect();
    keys.sort();
    keys.dedup();

    let mut reference_parts = Vec::new();
    let mut current_parts = Vec::new();
    for key in keys {
        let reference_value = reference.get(key);
        let current_value = current.get(key);
        if reference_value == current_value {
            continue;
        }
        reference_parts.push(format!(
            "{key}={}",
            reference_value.map_or("<unset>", String::as_str)
        ));
        current_parts.push(format!(
            "{key}={}",
            current_value.map_or("<unset>", String::as_str)
        ));
    }

    (reference_parts.join("; "), current_parts.join("; "))
}
