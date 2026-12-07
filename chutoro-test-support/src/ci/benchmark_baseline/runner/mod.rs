//! Orchestrate the helper's three stages behind a thin binary.
//!
//! The binary in `src/bin/benchmark_baseline.rs` only parses arguments, calls
//! one of these functions, and maps the result to an exit code and GitHub
//! output. Keeping the orchestration here is what lets the lane's behaviour be
//! tested without spawning a process, and what keeps the binary free of
//! policy.

use std::collections::BTreeMap;
use std::path::Path;

use mockable::{DefaultEnv, Env};

use super::BaselineError;
use super::args::{InventoryArgs, StageArgs};
use super::compatibility::{Compatibility, check};
use super::manifest::{
    BaselineManifest, collect_bench_environment, inventory_with_runner, read_manifest,
    write_manifest,
};
use super::output_root::{CommandRunner, SystemRunner, resolve_workspace_output_root_with};
use super::preflight::{ManifestSummary, PreflightReport};
use super::transfer::{StageOutcome, StageRequest, stage};
use artifacts::{record_stage_failure, record_success, write_stage_filter};

/// Name of the inventory manifest written into the evidence directory.
pub const REFERENCE_MANIFEST_FILE: &str = "reference-manifest.json";

/// Name of the current inventory manifest written into the evidence directory.
pub const CURRENT_MANIFEST_FILE: &str = "current-manifest.json";

/// Name of the preflight report written by `stage`.
pub const PREFLIGHT_FILE: &str = "preflight.json";

mod artifacts;
mod classify;
mod output;

pub use classify::{run_classify, run_classify_with_env};
pub use output::{emit_github_output, emit_github_output_with_env};

/// Run `inventory` and write the manifest.
///
/// # Errors
///
/// Returns an error when the output root cannot be resolved, tool versions
/// cannot be recorded, or the manifest cannot be written.
///
/// # Examples
///
/// ```no_run
/// use chutoro_test_support::ci::benchmark_baseline::args::InventoryArgs;
/// use chutoro_test_support::ci::benchmark_baseline::runner::run_inventory;
///
/// let manifest = run_inventory(&InventoryArgs {
///     workspace: ".".into(),
///     bench: "hnsw".to_owned(),
///     baseline: "ci-reference".to_owned(),
///     revision: "abc".to_owned(),
///     output: "/evidence/reference-manifest.json".into(),
///     fresh_since: None,
///     bench_arguments: vec!["--noplot".to_owned()],
/// })
/// .expect("inventory must succeed");
/// assert_eq!(manifest.bench, "hnsw");
/// ```
pub fn run_inventory(args: &InventoryArgs) -> Result<BaselineManifest, BaselineError> {
    run_inventory_with_env(args, &DefaultEnv)
}

/// Run `inventory` against an explicit environment and write the manifest.
///
/// # Errors
///
/// Returns an error when the output root cannot be resolved, tool versions
/// cannot be recorded, or the manifest cannot be written.
pub fn run_inventory_with_env(
    args: &InventoryArgs,
    env: &dyn Env,
) -> Result<BaselineManifest, BaselineError> {
    run_inventory_with(args, env, &SystemRunner)
}

/// Run `inventory` against explicit environment and command runner seams.
///
/// The runner executes `cargo metadata`, `cargo --version`, and `rustc -Vv`.
/// A fake runner lets a test prove the exact command set and that inventory
/// writes only its requested manifest.
///
/// # Errors
///
/// Returns an error when the output root cannot be resolved, tool versions
/// cannot be recorded, or the manifest cannot be written.
pub fn run_inventory_with(
    args: &InventoryArgs,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<BaselineManifest, BaselineError> {
    let output_root =
        resolve_workspace_output_root_with(&args.workspace, &args.bench, env, runner)?;
    let environment: BTreeMap<String, String> = collect_bench_environment(env);
    let manifest = inventory_with_runner(
        &super::manifest::InventoryRequest {
            workspace: &args.workspace,
            bench: &args.bench,
            baseline: &args.baseline,
            revision: &args.revision,
            output_root: &output_root,
            fresh_since: args.fresh_since.as_deref(),
            bench_arguments: &args.bench_arguments,
            environment: &environment,
        },
        env,
        runner,
    )?;
    write_manifest(&args.output, &manifest)?;

    Ok(manifest)
}

/// Run `stage`, writing the preflight report and the comparison filter.
///
/// # Errors
///
/// Returns an error when either manifest cannot be read, the two sides are not
/// comparable, or the transfer fails. A preflight report is written before the
/// error is returned, so the workflow always has the diagnosis.
///
/// # Examples
///
/// ```no_run
/// use chutoro_test_support::ci::benchmark_baseline::args::StageArgs;
/// use chutoro_test_support::ci::benchmark_baseline::runner::run_stage;
///
/// let report = run_stage(&StageArgs {
///     bench: "hnsw".to_owned(),
///     reference_manifest: "/evidence/reference-manifest.json".into(),
///     current_manifest: "/evidence/current-manifest.json".into(),
///     evidence: "/evidence".into(),
///     filter_output: Some("/evidence/filter.txt".into()),
/// })
/// .expect("staging must succeed");
/// assert!(!report.comparable.is_empty());
/// ```
pub fn run_stage(args: &StageArgs) -> Result<PreflightReport, BaselineError> {
    let report_path = args.evidence.join(PREFLIGHT_FILE);
    // The report is published before either manifest is read, so a missing or
    // malformed manifest still leaves a diagnosis rather than none.
    let mut report = PreflightReport::new("stage", &args.bench);
    report.write(&report_path)?;

    let reference = read_stage_manifest(
        &args.reference_manifest,
        "reference",
        &mut report,
        &report_path,
    )?;
    // Publish the readable reference summary before reading the current
    // manifest, so a missing current manifest still leaves it in the report.
    report.reference = Some(ManifestSummary::from_manifest(&reference));
    let current =
        read_stage_manifest(&args.current_manifest, "current", &mut report, &report_path)?;
    report.current = Some(ManifestSummary::from_manifest(&current));

    match stage_comparison(args, &reference, &current, &mut report) {
        Ok(staged) => {
            record_success(&mut report, &staged.compatibility, &staged.outcome);
            report.write(&report_path)?;
            Ok(report)
        }
        Err((stage, error)) => Err(record_stage_failure(
            &mut report,
            &report_path,
            stage,
            *error,
        )),
    }
}

/// A comparison that passed compatibility, transfer, and filter writing.
struct StagedStage {
    /// Compatibility findings, retained for the preflight report.
    compatibility: Compatibility,
    /// Staged identifiers and the filter selecting them.
    outcome: StageOutcome,
}

/// Run the compatibility, transfer, and filter steps in order.
///
/// Compatibility findings are published as soon as compatibility succeeds, so
/// a later failure still records the comparable, new, and removed identifiers.
/// `outcome` stays incomplete until the transfer and filter succeed.
fn stage_comparison(
    args: &StageArgs,
    reference: &BaselineManifest,
    current: &BaselineManifest,
    report: &mut PreflightReport,
) -> Result<StagedStage, (&'static str, Box<BaselineError>)> {
    let compatibility = stage_compatibility(reference, current, &args.bench)
        .map_err(|error| ("compatibility", Box::new(error)))?;
    report.comparable.clone_from(&compatibility.comparable);
    report
        .new_unverified
        .clone_from(&compatibility.new_unverified);
    report.removed.clone_from(&compatibility.removed);

    let outcome = stage_transfer(reference, current, &compatibility)
        .map_err(|error| ("stage", Box::new(error)))?;
    // Write the filter before publishing a passing report: classification
    // treats `Pass` as permission to use the comparison, so a filter that
    // could not be written must not leave that permission behind.
    write_stage_filter(args.filter_output.as_deref(), &outcome.filter)
        .map_err(|error| ("stage", Box::new(error)))?;

    Ok(StagedStage {
        compatibility,
        outcome,
    })
}

/// Check the requested target and the two manifests' compatibility.
fn stage_compatibility(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    bench: &str,
) -> Result<Compatibility, BaselineError> {
    ensure_distinct_output_roots(&reference.output_root, &current.output_root)?;
    check_requested_bench(reference, current, bench)?;
    check(reference, current)
}

/// Reject two manifests measured into overlapping physical output roots.
///
/// The comparison model stages reference data into the current tree, so both
/// sides must have their own roots. Canonicalising resolves symlinked
/// spellings of one directory, and nesting is rejected because a reference
/// source one level above the current root could name a staging destination.
fn ensure_distinct_output_roots(reference: &Path, current: &Path) -> Result<(), BaselineError> {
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

/// Transfer the comparable reference baselines into the current tree.
fn stage_transfer(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    compatibility: &Compatibility,
) -> Result<StageOutcome, BaselineError> {
    stage(&StageRequest {
        reference_root: &reference.output_root,
        current_root: &current.output_root,
        reference_baseline: &reference.baseline,
        comparable: &compatibility.comparable,
    })
}

/// Reject manifests recorded for a different benchmark target.
fn check_requested_bench(
    reference: &BaselineManifest,
    current: &BaselineManifest,
    requested: &str,
) -> Result<(), BaselineError> {
    for manifest in [reference, current] {
        if manifest.bench != requested {
            return Err(BaselineError::Incompatible {
                field: "requested benchmark target",
                reference: manifest.bench.clone(),
                current: requested.to_owned(),
                remedy: "pass the --bench the manifests were recorded for",
            });
        }
    }

    Ok(())
}

/// Read one side's manifest, recording a failure in the preflight report.
fn read_stage_manifest(
    path: &Path,
    side: &str,
    report: &mut PreflightReport,
    report_path: &Path,
) -> Result<BaselineManifest, BaselineError> {
    read_manifest(path).map_err(|error| record_stage_failure(report, report_path, side, error))
}

/// Resolve the output root for a workspace using the process environment.
///
/// # Errors
///
/// Returns an error when the root cannot be resolved.
///
/// # Examples
///
/// ```no_run
/// use chutoro_test_support::ci::benchmark_baseline::runner::workspace_output_root;
///
/// let root = workspace_output_root(std::path::Path::new("."), "hnsw")
///     .expect("root resolves");
/// assert!(root.ends_with("criterion"));
/// ```
pub fn workspace_output_root(
    workspace: &Path,
    bench: &str,
) -> Result<std::path::PathBuf, BaselineError> {
    workspace_output_root_with_env(workspace, bench, &DefaultEnv)
}

/// Resolve the output root for a workspace using an explicit environment.
///
/// # Errors
///
/// Returns an error when the root cannot be resolved.
pub fn workspace_output_root_with_env(
    workspace: &Path,
    bench: &str,
    env: &dyn Env,
) -> Result<std::path::PathBuf, BaselineError> {
    workspace_output_root_with_runner(workspace, bench, env, &SystemRunner)
}

/// Resolve the output root with an explicit command runner.
///
/// The runner executes `cargo metadata`; a fake runner proves the query's
/// command set and read-only behaviour.
///
/// # Errors
///
/// Returns an error when the root cannot be resolved.
pub fn workspace_output_root_with_runner(
    workspace: &Path,
    bench: &str,
    env: &dyn Env,
    runner: &dyn CommandRunner,
) -> Result<std::path::PathBuf, BaselineError> {
    resolve_workspace_output_root_with(workspace, bench, env, runner)
}

#[cfg(test)]
mod tests;
