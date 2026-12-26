//! Process-level checks for the single-cluster option.
//!
//! Compiled as a submodule of the `cli_config` integration target. The corpus
//! holds two four-word families and one outlier. The families are separate
//! clusters by default and merge only when a single cluster is allowed, so the
//! printed cluster count shows which value won. Noise counts as one label.

use std::io;

use rstest::rstest;
use tempfile::TempDir;

use super::common::{
    ConfigSetup, project_dir, run_cli, stderr_of_failure, write_config, write_corpus,
};

const WORDS: &str = "apple\napply\napples\nappel\nbanana\nbananas\nbandana\nbanane\nzebra\n";
const VARIABLE: &str = "CHUTORO_CMDS_RUN_ALLOW_SINGLE_CLUSTER";
const FILE_ALLOWS: ConfigSetup = ConfigSetup::File("[cmds.run]\nallow_single_cluster = true\n");

/// Two families and the noise label.
const SEPARATE: &str = "clusters: 3";
/// One merged cluster and the noise label.
const MERGED: &str = "clusters: 2";

/// The layers that may set the option.
struct Layers {
    config: ConfigSetup,
    env: &'static [(&'static str, &'static str)],
    flag: Option<&'static str>,
}

#[rstest]
#[case::default(Layers { config: ConfigSetup::Absent, env: &[], flag: None }, SEPARATE)]
#[case::bare_flag(
    Layers { config: ConfigSetup::Absent, env: &[], flag: Some("--allow-single-cluster") },
    MERGED
)]
#[case::file(Layers { config: FILE_ALLOWS, env: &[], flag: None }, MERGED)]
#[case::environment(
    Layers { config: ConfigSetup::Absent, env: &[(VARIABLE, "true")], flag: None },
    MERGED
)]
#[case::environment_overrides_file(
    Layers { config: FILE_ALLOWS, env: &[(VARIABLE, "false")], flag: None },
    SEPARATE
)]
#[case::explicit_false_overrides_both(
    Layers {
        config: FILE_ALLOWS,
        env: &[(VARIABLE, "true")],
        flag: Some("--allow-single-cluster=false"),
    },
    SEPARATE
)]
fn single_cluster_option_follows_layer_precedence(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] layers: Layers,
    #[case] expected: &str,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let corpus = write_corpus(&dir, "words.txt", WORDS).expect("corpus must be written");
    if let ConfigSetup::File(body) = layers.config {
        write_config(&dir, body).expect("configuration file must be written");
    }
    let mut args = vec!["run", "--min-cluster-size", "2"];
    args.extend(layers.flag);
    args.extend(["text", corpus.as_str()]);

    let output = run_cli(&dir, &args, layers.env).expect("the chutoro-cli binary must start");
    assert!(
        output.status.success(),
        "the run should succeed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(stdout.lines().nth(1), Some(expected));
}

#[rstest]
fn invalid_single_cluster_value_is_a_configuration_error(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let corpus = write_corpus(&dir, "words.txt", WORDS).expect("corpus must be written");

    let output = run_cli(&dir, &["run", "text", &corpus], &[(VARIABLE, "perhaps")])
        .expect("the chutoro-cli binary must start");
    let stderr = stderr_of_failure(&output);
    assert!(
        stderr.contains("failed to load configuration"),
        "expected a configuration error in: {stderr}"
    );
}
