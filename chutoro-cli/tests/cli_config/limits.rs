//! Process-level checks that configured run limits take effect and follow
//! layer precedence.
//!
//! Compiled as a submodule of the `cli_config` integration target.
//! Each case spawns the built binary with a cleared environment, its own
//! working directory, and an explicit home and XDG tree. A refused run proves
//! the memory limit applied; a successful run with a generous limit proves a
//! higher-precedence layer replaced a refusing one.

use std::io;

use rstest::rstest;
use tempfile::TempDir;

use super::common::{
    ConfigSetup, ExpectedOutcome, FULL_CORPUS, SHORT_CORPUS, TextScenario,
    assert_memory_limit_refusal, assert_text_summary, project_dir, stderr_of_failure,
};

/// One `max_bytes` precedence row with an observable outcome.
///
/// A refused run proves the limit applied; a successful run proves the
/// higher-precedence generous limit replaced it. Both directions are needed,
/// because a success alone would not distinguish "no limit" from "the limit
/// was ignored".
struct MaxBytesLimitCase {
    /// Scenario inputs.
    scenario: TextScenario,
    /// Expected outcome.
    expected: ExpectedOutcome,
}

/// Build one `max_bytes` case over the full corpus with no other CLI flags.
const fn limit_case(
    config: ConfigSetup,
    env: &'static [(&'static str, &'static str)],
    cli_max_bytes: Option<&'static str>,
    expected: ExpectedOutcome,
) -> MaxBytesLimitCase {
    MaxBytesLimitCase {
        scenario: TextScenario {
            corpus: FULL_CORPUS,
            config,
            env,
            cli_size: None,
            cli_name: None,
            cli_max_bytes,
        },
        expected,
    }
}

#[rstest]
#[case::file_limit_refuses(limit_case(
    ConfigSetup::File("[cmds.run]\nmax_bytes = \"1K\"\n"),
    &[],
    None,
    ExpectedOutcome::MemoryGuard,
))]
#[case::environment_limit_refuses(limit_case(
    ConfigSetup::Absent,
    &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1K")],
    None,
    ExpectedOutcome::MemoryGuard,
))]
#[case::environment_overrides_file(limit_case(
    ConfigSetup::File("[cmds.run]\nmax_bytes = \"1K\"\n"),
    &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1G")],
    None,
    ExpectedOutcome::Success { name: "words" },
))]
#[case::cli_overrides_configured_limits(limit_case(
    ConfigSetup::File("[cmds.run]\nmax_bytes = \"1G\"\n"),
    &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1G")],
    Some("1K"),
    ExpectedOutcome::MemoryGuard,
))]
#[case::cli_overrides_refusing_file(limit_case(
    ConfigSetup::File("[cmds.run]\nmax_bytes = \"1K\"\n"),
    &[],
    Some("1G"),
    ExpectedOutcome::Success { name: "words" },
))]
fn configured_max_bytes_follows_layer_precedence(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: MaxBytesLimitCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let output = case
        .scenario
        .run(&dir)
        .expect("the chutoro-cli binary must start");

    match case.expected {
        ExpectedOutcome::MemoryGuard => assert_memory_limit_refusal(&output),
        ExpectedOutcome::Success { name } => assert_text_summary(&output, name, 5),
        ExpectedOutcome::Failure { stderr } => {
            let actual = stderr_of_failure(&output);
            assert!(
                actual.contains(stderr),
                "expected `{stderr}` in the diagnostic: {actual}"
            );
        }
    }
}

/// Mixed fields resolve independently: one run setting from the file, the
/// other from the environment, and both take effect.
#[rstest]
fn mixed_fields_from_file_and_environment_both_apply(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");

    // The file relaxes the minimum size so four lines are accepted, while the
    // environment's refusing limit must still abort the run.
    let refused = TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1K")],
        cli_size: None,
        cli_name: None,
        cli_max_bytes: None,
    }
    .run(&dir)
    .expect("the chutoro-cli binary must start");
    assert_memory_limit_refusal(&refused);

    // With the environment limit no longer refusing, the file's relaxed
    // minimum size is what lets the short corpus succeed.
    let permitted = TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1G")],
        cli_size: None,
        cli_name: None,
        cli_max_bytes: None,
    }
    .run(&dir)
    .expect("the chutoro-cli binary must start");
    assert_text_summary(&permitted, "words", 4);
}

/// An explicit `--max-bytes` leaves the file's minimum size in force, and an
/// explicit `--min-cluster-size` leaves the file's limit in force.
#[rstest]
fn explicit_flag_overrides_only_its_own_field(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");

    // Only the limit is explicit, so the file's relaxed minimum size lets the
    // four-line corpus succeed.
    let permitted = TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[],
        cli_size: None,
        cli_name: None,
        cli_max_bytes: Some("1G"),
    }
    .run(&dir)
    .expect("the chutoro-cli binary must start");
    assert_text_summary(&permitted, "words", 4);

    // Only the minimum size is explicit, so the file's refusing limit still
    // aborts the run.
    let refused = TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmax_bytes = \"1K\"\n"),
        env: &[],
        cli_size: Some("4"),
        cli_name: None,
        cli_max_bytes: None,
    }
    .run(&dir)
    .expect("the chutoro-cli binary must start");
    assert_memory_limit_refusal(&refused);
}
