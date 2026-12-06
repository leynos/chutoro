//! Unit tests for scalar source-name configuration and per-field overrides.
//!
//! These cases share the injected-environment helpers with [`super::test_config`]
//! and cover scalar environment values plus independent run-flag overrides.

use std::io;

use rstest::rstest;
use tempfile::TempDir;

use super::test_config::{SourceCase, project_dir, project_env, resolve, write_config};

#[rstest]
#[case::text(SourceCase {
    command: "text",
    operands: &["words.txt"],
    env_key: "CHUTORO_CMDS_TEXT_NAME",
})]
#[case::parquet(SourceCase {
    command: "parquet",
    operands: &["vectors.parquet", "--column", "features"],
    env_key: "CHUTORO_CMDS_PARQUET_NAME",
})]
fn source_name_accepts_scalar_environment_values(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: SourceCase,
    #[values("7", "true", "  padded  ", "[\"words\"]", "{ name = 1 }")] value: &str,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let env = project_env(&dir).with_var(case.env_key, value);
    let mut args = vec!["chutoro", "run", case.command];
    args.extend(case.operands);

    let settings = resolve(&args, &dir, env).expect("scalar name must load");
    assert_eq!(settings.source_name.as_deref(), Some(value));
}

#[rstest]
#[case::number("[cmds.text]\nname = 7\n", "7")]
#[case::boolean("[cmds.text]\nname = true\n", "true")]
#[case::whitespace("[cmds.text]\nname = \"  padded  \"\n", "  padded  ")]
fn source_name_accepts_scalar_file_values(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] body: &str,
    #[case] expected: &str,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(&dir.path().join(".chutoro.toml"), body);

    let settings = resolve(
        &["chutoro", "run", "text", "words.txt"],
        &dir,
        project_env(&dir),
    )
    .expect("scalar file name must load");
    assert_eq!(settings.source_name.as_deref(), Some(expected));
}

#[rstest]
fn explicit_flags_override_only_their_own_field(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        "[cmds.run]\nmin_cluster_size = 6\nmax_bytes = \"6K\"\n",
    );

    let minimum_settings = resolve(
        &[
            "chutoro",
            "run",
            "--min-cluster-size",
            "8",
            "text",
            "words.txt",
        ],
        &dir,
        project_env(&dir),
    )
    .expect("explicit minimum must merge");
    assert_eq!(minimum_settings.min_cluster_size, 8);
    assert_eq!(minimum_settings.max_bytes, Some(6 * 1024));

    let env = project_env(&dir)
        .with_var("CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE", "7")
        .with_var("CHUTORO_CMDS_RUN_MAX_BYTES", "7K");
    let maximum_settings = resolve(
        &["chutoro", "run", "--max-bytes", "8K", "text", "words.txt"],
        &dir,
        env,
    )
    .expect("explicit maximum must merge");
    assert_eq!(maximum_settings.min_cluster_size, 7);
    assert_eq!(maximum_settings.max_bytes, Some(8 * 1024));
}

#[rstest]
#[case::text(SourceCase {
    command: "text",
    operands: &["words.txt"],
    env_key: "CHUTORO_CMDS_TEXT_NAME",
})]
#[case::parquet(SourceCase {
    command: "parquet",
    operands: &["vectors.parquet", "--column", "features"],
    env_key: "CHUTORO_CMDS_PARQUET_NAME",
})]
fn environment_name_masks_an_invalid_file_name(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: SourceCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        &format!("[cmds.{}]\nname = [\"file\"]\n", case.command),
    );
    let env = project_env(&dir).with_var(case.env_key, "env-name");

    let mut args = vec!["chutoro", "run", case.command];
    args.extend(case.operands);
    let settings = resolve(&args, &dir, env).expect("environment must mask the file value");
    assert_eq!(settings.source_name.as_deref(), Some("env-name"));
}

#[rstest]
#[case::text(SourceCase {
    command: "text",
    operands: &["words.txt"],
    env_key: "CHUTORO_CMDS_TEXT_NAME",
})]
fn invalid_file_name_without_an_override_is_a_configuration_error(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: SourceCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    write_config(
        &dir.path().join(".chutoro.toml"),
        &format!("[cmds.{}]\nname = [\"file\"]\n", case.command),
    );

    let mut args = vec!["chutoro", "run", case.command];
    args.extend(case.operands);
    let error = resolve(&args, &dir, project_env(&dir))
        .expect_err("an invalid file name must fail without an override");
    assert!(matches!(error, super::CliError::Config { .. }));
}
