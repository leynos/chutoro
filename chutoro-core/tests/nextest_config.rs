//! Regression checks for the repository's nextest profile configuration.

use std::path::Path;
use std::process::Command;

use rstest::rstest;

const NEXTEST_CONFIG: &str = include_str!("../../.config/nextest.toml");

const PROPERTY_TESTS_WORKFLOW: &str = include_str!("../../.github/workflows/property-tests.yml");

const BENCHMARK_REGRESSIONS_WORKFLOW: &str =
    include_str!("../../.github/workflows/benchmark-regressions.yml");

const BENCH_SLOW_TIMEOUT: &str =
    "slow-timeout = { period = \"600s\", terminate-after = 1, grace-period = \"5s\" }";

const LONG_BENCH_SLOW_TIMEOUT: &str =
    "slow-timeout = { period = \"900s\", terminate-after = 1, grace-period = \"5s\" }";

const NESTED_CARGO_SLOW_TIMEOUT: &str =
    "slow-timeout = { period = \"1800s\", terminate-after = 1, grace-period = \"5s\" }";

const NESTED_BENCH_SMOKE_TIMEOUT: &str =
    "slow-timeout = { period = \"1800s\", terminate-after = 1, grace-period = \"5s\" }";

/// Returns the raw override blocks declared for one Nextest profile.
fn override_blocks(profile_name: &str) -> Vec<&'static str> {
    NEXTEST_CONFIG
        .split(&format!("[[profile.{profile_name}.overrides]]"))
        .skip(1)
        .map(|block| block.split("\n[").next().unwrap_or(block).trim())
        .collect()
}

/// Reports whether `profile_name` declares an override block containing every
/// fragment in `fragments`.
fn has_override_with_fragments(profile_name: &str, fragments: &[&str]) -> bool {
    override_blocks(profile_name)
        .into_iter()
        .any(|block| fragments.iter().all(|fragment| block.contains(fragment)))
}

/// Asserts that a profile declares an override block matching every fragment.
///
/// A macro so a failure reports the calling test's line rather than a shared
/// helper's line.
macro_rules! assert_override_present {
    ($profile:expr, [$($fragment:expr),+ $(,)?] $(,)?) => {
        assert!(
            has_override_with_fragments($profile, &[$($fragment),+]),
            "profile '{}' should declare an override containing {:?}",
            $profile,
            [$($fragment),+],
        );
    };
}

/// Extracts a named configuration block through its next peer or terminator.
fn extract_block(
    haystack: &'static str,
    header: &str,
    terminator: &str,
    label: &str,
) -> Result<&'static str, String> {
    let (_, rest) = haystack
        .split_once(header)
        .ok_or_else(|| format!("{label} not found"))?;
    let block = match rest.split_once(terminator) {
        Some((block, _)) => block,
        None => rest,
    };

    Ok(block)
}

/// Extracts one property-test workflow job for contract assertions.
fn workflow_job_block(job: &str) -> Result<&'static str, String> {
    extract_block(
        PROPERTY_TESTS_WORKFLOW,
        &format!("  {job}:"),
        "\n\n  ",
        &format!("workflow job '{job}'"),
    )
}

/// Extracts one benchmark-regression workflow job for contract assertions.
fn benchmark_workflow_job_block(job: &str) -> Result<&'static str, String> {
    extract_block(
        BENCHMARK_REGRESSIONS_WORKFLOW,
        &format!("  {job}:"),
        "\n\n  ",
        &format!("benchmark workflow job '{job}'"),
    )
}

#[test]

/// Verifies the default profile keeps the repository-wide timeout ceiling.
fn nextest_default_profile_keeps_global_timeout_guard() {
    assert!(NEXTEST_CONFIG.contains("global-timeout = \"80m\""));
}

#[rstest]
#[case(
    "filter = \"package(chutoro-benches) & kind(bench)\"",
    LONG_BENCH_SLOW_TIMEOUT
)]
#[case(
    "filter = \"package(chutoro-benches) & test(/extract_labels\\\\//)\"",
    BENCH_SLOW_TIMEOUT
)]
#[case(
    "filter = \"package(chutoro-benches) & test(/edge_harvest_construction\\\\//)\"",
    BENCH_SLOW_TIMEOUT
)]
/// Verifies benchmark profiles retain their dedicated long-running allowances.
fn nextest_default_profile_keeps_benchmark_timeout_guards(
    #[case] filter_value: &str,
    #[case] expected_timeout: &str,
) {
    assert_override_present!(
        "default",
        [filter_value, "threads-required = 8", expected_timeout]
    );
}

#[test]
/// Verifies the property-test workflow grants the idempotency case its budget.
fn property_tests_pr_timeout_covers_hnsw_idempotency_budget() {
    let all_test_threads = "threads-required = \"num-test-threads\"";
    assert_override_present!(
        "ci",
        [
            "filter = \"test(/hnsw_idempotency_preserved_proptest/)\"",
            all_test_threads,
            BENCH_SLOW_TIMEOUT,
        ]
    );

    assert_override_present!(
        "default",
        [
            "filter = \"test(/hnsw_idempotency_preserved_proptest/)\"",
            all_test_threads,
            BENCH_SLOW_TIMEOUT,
        ]
    );

    let pr_job = workflow_job_block("property-tests-pr").expect("property-tests-pr job must exist");
    assert!(pr_job.contains("timeout-minutes: 20"));
}

#[test]
/// Verifies overrides do not absorb settings from the next profile table.
fn nextest_override_blocks_stop_at_the_next_table() {
    for block in override_blocks("default") {
        assert!(
            !block.contains("[profile.ci]"),
            "default override absorbed the [profile.ci] header: {block}"
        );
        assert!(
            !block.contains("[[profile.ci.overrides]]"),
            "default override absorbed a [[profile.ci.overrides]] header: {block}"
        );
    }
}

#[test]
/// Verifies the default profile covers the fourth idempotency rstest case.
fn default_profile_covers_idempotency_rstest_case_4_timeout() {
    assert_override_present!(
        "default",
        [
            "filter = \"test(/idempotency_rstest_cases::case_4/)\"",
            "period = \"180s\"",
        ]
    );
}

/// Verifies both Nextest profiles reserve capacity and time for compile contracts.
#[rstest]
#[case("default")]
#[case("ci")]
fn nextest_profiles_keep_compile_contract_timeout_guard(#[case] profile_name: &str) {
    assert_override_present!(
        profile_name,
        [
            "filter = \"package(chutoro-compile-contracts)\"",
            "test-group = \"nested-cargo\"",
            "threads-required = 4",
            NESTED_CARGO_SLOW_TIMEOUT,
        ]
    );
}

/// Verifies compile contracts share the serial group used by other nested builds.
#[test]
fn compiler_starting_tests_share_the_nested_cargo_group() {
    let groups = extract_block(
        NEXTEST_CONFIG,
        "[test-groups]",
        "[profile.default]",
        "nextest test groups",
    )
    .expect("nextest test groups must be declared before the default profile");

    assert!(groups.contains("nested-cargo = { max-threads = 1 }"));
    assert!(NEXTEST_CONFIG.contains(concat!(
        "filter = \"package(chutoro-compile-contracts)\"\n",
        "test-group = \"nested-cargo\""
    )));
    assert!(NEXTEST_CONFIG.contains(concat!(
        "filter = \"binary(dense_testing_feature) | binary(portable_simd_gating) | ",
        "binary(result_api_surface) | binary(session_api_surface) | ",
        "binary(error_code_api_surface) | binary(mst_feature_gate) | ",
        "binary(benchmark_smoke) | binary(benchmark_baseline_end_to_end)\"\n",
        "test-group = \"nested-cargo\""
    )));
}

#[test]
/// Verifies nested benchmark smoke tests remain serialized under Nextest.
fn default_profile_serializes_nested_benchmark_smoke_test() {
    assert_override_present!(
        "default",
        [
            "benchmark_binaries_cover_discovery_and_exact_smoke_paths",
            "threads-required = 8",
            NESTED_BENCH_SMOKE_TIMEOUT,
        ]
    );
}

/// Verifies the default profile reserves threads and time for the shared
/// execution property test.
#[test]
fn default_profile_reserves_threads_for_shared_execution_property() {
    assert_override_present!(
        "default",
        [
            "filter = \"test(/shared_execution_config_reaches_batch_and_session_paths/)\"",
            "threads-required = 4",
            "slow-timeout = { period = \"180s\", terminate-after = 1, grace-period = \"5s\" }",
        ]
    );
}

#[rstest]
#[case("default")]
#[case("ci")]
/// Verifies both profiles preserve the write-lock property-test timeout.
fn profiles_preserve_write_lock_proptest_timeout(#[case] profile_name: &str) {
    assert_override_present!(
        profile_name,
        [
            "generated_hnsw_scoring_does_not_run_inside_write_graph_scope",
            BENCH_SLOW_TIMEOUT,
        ]
    );
}

#[test]
/// Verifies the Makefile exposes a type-checking gate that stays on the
/// repository's stable build standard.
///
/// Cranelift is an opt-in development route reached only through `dev-build`
/// and `dev-test`; a merge gate that silently selected the nightly fragment
/// would make the stable pin a fiction.
fn makefile_exposes_typecheck_gate() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("chutoro-core must be a workspace member");
    let make_output = Command::new("make")
        .args([
            "--dry-run",
            "--always-make",
            "typecheck",
            "CARGO=probe-cargo",
            "BUILD_JOBS=--jobs=3",
        ])
        .current_dir(workspace_root)
        .output()
        .expect("Make dry-run must start");

    assert!(
        make_output.status.success(),
        "Make dry-run should succeed: {}",
        String::from_utf8_lossy(&make_output.stderr)
    );
    let stdout = String::from_utf8(make_output.stdout).expect("Make output must be UTF-8");
    // The recipe sets RUSTFLAGS before the command, so the Cargo invocation is
    // found anywhere on the line rather than only at its start.
    let cargo_commands = stdout
        .lines()
        .filter(|line| line.contains("probe-cargo "))
        .collect::<Vec<_>>();

    assert_eq!(
        cargo_commands.len(),
        1,
        "typecheck must evaluate to exactly one injected Cargo command: {stdout}"
    );
    let typecheck_command = cargo_commands
        .first()
        .expect("exactly one Cargo command must be present");

    assert!(
        !typecheck_command.contains("tools/dev-fast/config.toml"),
        "typecheck must not select the development fragment: {typecheck_command}"
    );
    assert!(
        !typecheck_command.contains("+nightly"),
        "typecheck must stay on the repository toolchain: {typecheck_command}"
    );
    assert!(
        typecheck_command.contains(" check --workspace --all-targets --all-features "),
        "typecheck must check the whole workspace: {typecheck_command}"
    );
    assert!(
        typecheck_command.ends_with("--jobs=3"),
        "typecheck must forward BUILD_JOBS: {typecheck_command}"
    );
}

#[test]
/// Verifies benchmark smoke CI executes the exact HNSW probe.
fn benchmark_smoke_job_covers_hnsw_exact_probe() {
    let smoke_job =
        benchmark_workflow_job_block("benchmark-smoke").expect("benchmark-smoke job must exist");

    assert!(
        smoke_job
            .contains("cargo bench -p chutoro-benches --bench \"${{ matrix.bench }}\" -- --list")
    );
    assert!(smoke_job.contains("if: ${{ matrix.bench == 'hnsw' }}"));
    assert!(smoke_job.contains("cargo bench -p chutoro-benches --bench hnsw --"));
    assert!(smoke_job.contains("--exact"));
    assert!(smoke_job.contains("/tmp/bench-smoke-${{ matrix.bench }}.log"));
    assert!(
        smoke_job
            .contains("${{ matrix.bench == 'hnsw' && '/tmp/bench-smoke-hnsw-exact.log' || '' }}")
    );
}

/// The `ci` profile runs four test threads, which is why the shape each
/// property job runs on is worth pinning rather than leaving to whoever
/// edits the workflow next.
///
/// The pull-request job ran on eight cores until the shape was measured.
/// Its whole "Run property suite" step, compilation and 250 cases together,
/// took 21 to 24 seconds across the four suites on eight cores (run
/// 33852441511), inside jobs of 51 to 57 seconds, four ways in parallel and
/// off the critical path. Eight cores bought nothing worth paying for, so
/// it runs on two and the profile oversubscribes them. That doubles the step,
/// to 52 to 55 seconds, and grows the whole job from 51 to 57 seconds to 79
/// to 87 seconds: a deliberate trade of about thirty seconds of parallel
/// wall time for roughly 60 % of this job's cost. The full before and after
/// table is in the developers guide. The weekly job is off the feedback path
/// and runs on GitHub's four-core hosted runner.
///
/// The pull-request shape is matched as the quoted label inside the
/// expression rather than as `runs-on: <label>`, because a fork's pull
/// request cannot obtain an Ubicloud runner and the lane falls back to
/// GitHub's pool for that case alone. The fallback runs the same profile on
/// four cores, so it oversubscribes less rather than more and the thread
/// count this test exists for still holds.
///
/// Runner placement policy, tool installation, and cache ownership are
/// asserted in `tests/workflow_contracts/`; this test covers only the
/// relationship between the profile and the shapes.
#[rstest]
#[case("property-tests-pr", "'ubicloud-standard-2'")]
#[case("property-tests-weekly", "runs-on: ubuntu-latest")]
/// Verifies property-test jobs use runners with the configured thread capacity.
fn property_tests_runners_satisfy_the_ci_thread_count(
    #[case] job: &str,
    #[case] expected_runner: &str,
) {
    assert!(NEXTEST_CONFIG.contains("[profile.ci]"));
    assert!(NEXTEST_CONFIG.contains("test-threads = 4"));

    let job_block = workflow_job_block(job).expect("property test job must exist");
    assert!(
        job_block.contains(expected_runner),
        "{job} should declare '{expected_runner}'",
    );
}

// The module lives in a subdirectory so Cargo does not discover it as a
// second integration-test crate of its own.
#[path = "nextest_config/dense_parity_overrides.rs"]
mod dense_parity_overrides;
// weave: run 'weave explain chutoro-core/tests/nextest_config.rs' for per-hunk detail, 'weave check' to verify your resolution
