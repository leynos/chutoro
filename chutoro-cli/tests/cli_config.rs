//! Process-level checks for layered CLI configuration.
//!
//! Each case spawns the built binary with a cleared environment, its own
//! working directory, and an explicit home and XDG tree. No host configuration
//! file can reach a case, and no test mutates the test process's environment.

use std::fs;
use std::io;
use std::process::{Command, Output};

use rstest::{fixture, rstest};
use tempfile::TempDir;

/// Corpus with four lines, fewer than the default minimum cluster size.
const SHORT_CORPUS: &str = "alpha\nbeta\ngamma\ndelta\n";

/// Corpus with five lines, enough for the default minimum cluster size.
const FULL_CORPUS: &str = "alpha\nbeta\ngamma\ndelta\nepsilon\n";

/// Create an isolated working directory for one case.
#[fixture]
fn project_dir() -> io::Result<TempDir> {
    TempDir::new()
}

/// Run the built binary with a cleared environment and `dir` as its project
/// directory.
fn run_cli(dir: &TempDir, args: &[&str], envs: &[(&str, &str)]) -> io::Result<Output> {
    let home = dir.path().join("home");
    let xdg = dir.path().join("xdg");
    let xdg_dirs = dir.path().join("xdg-dirs");
    fs::create_dir_all(&home)?;
    fs::create_dir_all(&xdg)?;
    fs::create_dir_all(&xdg_dirs)?;

    Command::new(env!("CARGO_BIN_EXE_chutoro-cli"))
        .args(args)
        .current_dir(dir.path())
        .env_clear()
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("XDG_CONFIG_DIRS", &xdg_dirs)
        .envs(envs.iter().copied())
        .output()
}

/// Write a corpus into `dir` and return its file name.
fn write_corpus(dir: &TempDir, name: &str, contents: &str) -> io::Result<String> {
    fs::write(dir.path().join(name), contents)?;
    Ok(name.to_owned())
}

/// Write `.chutoro.toml` into `dir`.
fn write_config(dir: &TempDir, body: &str) -> io::Result<()> {
    fs::write(dir.path().join(".chutoro.toml"), body)
}

/// Assert that the process failed and return its stderr.
fn stderr_of_failure(output: &Output) -> String {
    assert_eq!(
        output.status.code(),
        Some(1),
        "configuration failures must use exit status 1"
    );
    assert!(
        output.stdout.is_empty(),
        "a failed run must not write a summary: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Assert that a successful run rendered `name` and no diagnostics.
fn assert_text_summary(output: &Output, name: &str, items: usize) {
    assert!(
        output.status.success(),
        "the run should succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let expected = format!("data source: {name}");
    let mut lines = stdout.lines();
    assert_eq!(lines.next(), Some(expected.as_str()));
    assert!(
        lines
            .next()
            .is_some_and(|line| line.starts_with("clusters: "))
    );
    assert_eq!(
        lines.count(),
        items,
        "the summary should hold one assignment per input line"
    );
    assert!(
        output.stderr.is_empty(),
        "a successful run should be quiet: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Configuration-file setup for one scenario.
enum ConfigSetup {
    /// No configuration file.
    Absent,
    /// A TOML file with the supplied body.
    File(&'static str),
    /// A directory occupying the configuration path.
    Directory,
}

/// Inputs shared by every text-source scenario.
struct TextScenario {
    /// Corpus contents written to `words.txt`.
    corpus: &'static str,
    /// Configuration-file setup.
    config: ConfigSetup,
    /// Environment variables supplied to the child.
    env: &'static [(&'static str, &'static str)],
    /// Explicit minimum cluster size, or `None`.
    cli_size: Option<&'static str>,
    /// Explicit data-source name, or `None`.
    cli_name: Option<&'static str>,
}

impl TextScenario {
    /// Stage the inputs and run the text command.
    fn run(&self, dir: &TempDir) -> io::Result<Output> {
        let corpus = write_corpus(dir, "words.txt", self.corpus)?;
        match self.config {
            ConfigSetup::Absent => {}
            ConfigSetup::File(body) => write_config(dir, body)?,
            ConfigSetup::Directory => fs::create_dir(dir.path().join(".chutoro.toml"))?,
        }

        let mut args = vec!["run"];
        if let Some(size) = self.cli_size {
            args.extend(["--min-cluster-size", size]);
        }
        args.extend(["text", corpus.as_str()]);
        if let Some(name) = self.cli_name {
            args.extend(["--name", name]);
        }
        run_cli(dir, &args, self.env)
    }
}

/// Expected result for a minimum-cluster-size scenario.
enum ExpectedOutcome {
    /// The run succeeds and reports this data-source name.
    Success {
        /// Expected `data source:` value.
        name: &'static str,
    },
    /// The run fails and its stderr contains this fragment.
    Failure {
        /// Fragment the diagnostic must contain.
        stderr: &'static str,
    },
}

/// One minimum-cluster-size precedence row.
struct MinSizeCase {
    /// Scenario inputs.
    scenario: TextScenario,
    /// Expected outcome.
    expected: ExpectedOutcome,
    /// Expected assignment count on success; ignored on failure.
    items: usize,
}

#[rstest]
#[case::no_config_default_succeeds(MinSizeCase {
    scenario: TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::Absent,
        env: &[],
        cli_size: None,
        cli_name: None,
    },
    expected: ExpectedOutcome::Success { name: "words" },
    items: 5,
})]
#[case::no_config_default_fails_below_five(MinSizeCase {
    scenario: TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::Absent,
        env: &[],
        cli_size: None,
        cli_name: None,
    },
    expected: ExpectedOutcome::Failure { stderr: "min_cluster_size requires 5" },
    items: 0,
})]
#[case::file_supplies_four(MinSizeCase {
    scenario: TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[],
        cli_size: None,
        cli_name: None,
    },
    expected: ExpectedOutcome::Success { name: "words" },
    items: 4,
})]
#[case::environment_overrides_file(MinSizeCase {
    scenario: TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[("CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE", "5")],
        cli_size: None,
        cli_name: None,
    },
    expected: ExpectedOutcome::Failure { stderr: "min_cluster_size requires 5" },
    items: 0,
})]
#[case::cli_overrides_environment_and_file(MinSizeCase {
    scenario: TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[("CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE", "5")],
        cli_size: Some("4"),
        cli_name: None,
    },
    expected: ExpectedOutcome::Success { name: "words" },
    items: 4,
})]
#[case::explicit_default_overrides_file(MinSizeCase {
    scenario: TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::File("[cmds.run]\nmin_cluster_size = 4\n"),
        env: &[],
        cli_size: Some("5"),
        cli_name: None,
    },
    expected: ExpectedOutcome::Failure { stderr: "min_cluster_size requires 5" },
    items: 0,
})]
fn minimum_cluster_size_follows_layer_precedence(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: MinSizeCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let output = case
        .scenario
        .run(&dir)
        .expect("the chutoro-cli binary must start");

    match case.expected {
        ExpectedOutcome::Success { name } => assert_text_summary(&output, name, case.items),
        ExpectedOutcome::Failure { stderr } => {
            let actual = stderr_of_failure(&output);
            assert!(
                actual.contains(stderr),
                "expected `{stderr}` in the diagnostic: {actual}"
            );
        }
    }
}

/// One data-source-name precedence row for the text namespace.
struct NameCase {
    /// Scenario inputs; the configuration file always supplies a file name.
    scenario: TextScenario,
    /// Expected `data source:` name.
    expected_name: &'static str,
}

#[rstest]
#[case::file_supplies_name(NameCase {
    scenario: TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::File("[cmds.text]\nname = \"file-words\"\n"),
        env: &[],
        cli_size: None,
        cli_name: None,
    },
    expected_name: "file-words",
})]
#[case::environment_overrides_file(NameCase {
    scenario: TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::File("[cmds.text]\nname = \"file-words\"\n"),
        env: &[("CHUTORO_CMDS_TEXT_NAME", "env-words")],
        cli_size: None,
        cli_name: None,
    },
    expected_name: "env-words",
})]
#[case::cli_overrides_environment_and_file(NameCase {
    scenario: TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::File("[cmds.text]\nname = \"file-words\"\n"),
        env: &[("CHUTORO_CMDS_TEXT_NAME", "env-words")],
        cli_size: None,
        cli_name: Some("cli-words"),
    },
    expected_name: "cli-words",
})]
fn text_source_name_uses_highest_present_source(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: NameCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let output = case
        .scenario
        .run(&dir)
        .expect("the chutoro-cli binary must start");

    assert_text_summary(&output, case.expected_name, 5);
}

#[rstest]
#[case::malformed_file(TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::File("[cmds.run\n"),
        env: &[],
        cli_size: None,
        cli_name: None,
})]
#[case::invalid_environment_value(TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::Absent,
        env: &[("CHUTORO_CMDS_RUN_MAX_BYTES", "nope")],
        cli_size: None,
        cli_name: None,
})]
#[case::unreadable_file(TextScenario {
        corpus: FULL_CORPUS,
        config: ConfigSetup::Directory,
        env: &[],
        cli_size: None,
        cli_name: None,
})]
fn configuration_failures_are_actionable(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] scenario: TextScenario,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let output = scenario
        .run(&dir)
        .expect("the chutoro-cli binary must start");
    let stderr = stderr_of_failure(&output);

    assert!(
        stderr.contains("failed to load configuration"),
        "expected an actionable configuration error in: {stderr}"
    );
}

#[rstest]
fn configuration_outside_the_project_directory_is_not_read(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let outside = project_dir().expect("second temporary directory must be created");
    write_config(&outside, "[cmds.run]\nmin_cluster_size = 4\n")
        .expect("configuration file must be written");

    let output = TextScenario {
        corpus: SHORT_CORPUS,
        config: ConfigSetup::Absent,
        env: &[],
        cli_size: None,
        cli_name: None,
    }
    .run(&dir)
    .expect("the chutoro-cli binary must start");
    let stderr = stderr_of_failure(&output);

    assert!(
        stderr.contains("min_cluster_size requires 5"),
        "configuration outside the project must not apply: {stderr}"
    );
}

#[test]
fn help_remains_a_successful_display_request() {
    let dir = project_dir().expect("temporary directory must be created");

    let output = run_cli(&dir, &["--help"], &[]).expect("the chutoro-cli binary must start");
    assert!(
        output.status.success(),
        "help must succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.stdout.is_empty(), "help must write to stdout");
    assert!(output.stderr.is_empty(), "help must not write diagnostics");
}

#[test]
fn unknown_flags_keep_the_parse_failure_status() {
    let dir = project_dir().expect("temporary directory must be created");

    let output = run_cli(&dir, &["--definitely-not-a-flag"], &[])
        .expect("the chutoro-cli binary must start");

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(output.stdout, Vec::<u8>::new());
    assert_ne!(output.stderr, Vec::<u8>::new());
}
