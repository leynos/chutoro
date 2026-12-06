//! Process-level checks for per-source names and run-level byte limits.
//!
//! These cases use the shared isolated project helpers and exercise the
//! Parquet namespace and successful `max_bytes` values from every source.

use std::io;

use cap_std::{ambient_authority, fs::Dir};
use chutoro_providers_dense::testing::{build_list_array, feature_field, write_parquet_file};
use rstest::rstest;
use tempfile::TempDir;

use super::common::{
    FULL_CORPUS, assert_text_summary, project_dir, run_cli, write_config, write_corpus,
};

/// Write a five-row Parquet fixture and return its file name.
fn write_parquet_fixture(dir: &TempDir) -> Result<String, Box<dyn std::error::Error>> {
    let name = "vectors.parquet";
    let rows = vec![
        vec![0.0_f32, 0.0],
        vec![1.0, 1.0],
        vec![2.0, 2.0],
        vec![3.0, 3.0],
        vec![4.0, 4.0],
    ];
    let array = build_list_array(&rows, 2, false)?;
    let field = feature_field(2, false, false)?;
    let project = Dir::open_ambient_dir(dir.path(), ambient_authority())?;
    let mut file = project.create(name)?;
    write_parquet_file(&mut file, field, array)?;
    Ok(name.to_owned())
}

/// One Parquet source-name precedence row.
struct ParquetNameCase {
    /// Configuration file body, when present.
    config: Option<&'static str>,
    /// Environment variables supplied to the child.
    env: &'static [(&'static str, &'static str)],
    /// Explicit `--name` value, when present.
    cli_name: Option<&'static str>,
    /// Expected `data source:` value.
    expected: &'static str,
}

#[rstest]
#[case::file(ParquetNameCase {
    config: Some("[cmds.parquet]\nname = \"file-vectors\"\n"),
    env: &[],
    cli_name: None,
    expected: "file-vectors",
})]
#[case::environment(ParquetNameCase {
    config: None,
    env: &[("CHUTORO_CMDS_PARQUET_NAME", "env-vectors")],
    cli_name: None,
    expected: "env-vectors",
})]
#[case::cli(ParquetNameCase {
    config: None,
    env: &[],
    cli_name: Some("cli-vectors"),
    expected: "cli-vectors",
})]
#[case::environment_overrides_file(ParquetNameCase {
    config: Some("[cmds.parquet]\nname = \"file-vectors\"\n"),
    env: &[("CHUTORO_CMDS_PARQUET_NAME", "env-vectors")],
    cli_name: None,
    expected: "env-vectors",
})]
#[case::cli_overrides_environment_and_file(ParquetNameCase {
    config: Some("[cmds.parquet]\nname = \"file-vectors\"\n"),
    env: &[("CHUTORO_CMDS_PARQUET_NAME", "env-vectors")],
    cli_name: Some("cli-vectors"),
    expected: "cli-vectors",
})]
#[case::structured_environment_name(ParquetNameCase {
    config: Some("[cmds.parquet]\nname = \"file-vectors\"\n"),
    env: &[("CHUTORO_CMDS_PARQUET_NAME", "[\"env-vectors\"]")],
    cli_name: None,
    expected: "[\"env-vectors\"]",
})]
fn parquet_source_name_uses_highest_present_source(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: ParquetNameCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    if let Some(body) = case.config {
        write_config(&dir, body).expect("configuration file must be written");
    }
    let vectors = write_parquet_fixture(&dir).expect("parquet fixture must be written");

    let mut args = vec!["run", "parquet", vectors.as_str(), "--column", "features"];
    if let Some(name) = case.cli_name {
        args.extend(["--name", name]);
    }
    let output = run_cli(&dir, &args, case.env).expect("the chutoro-cli binary must start");

    assert_text_summary(&output, case.expected, 5);
}

/// One successful `max_bytes` source row.
struct MaxBytesCase {
    /// Configuration file body, when present.
    config: Option<&'static str>,
    /// Environment variables supplied to the child.
    env: &'static [(&'static str, &'static str)],
    /// Explicit `--max-bytes` value, when present.
    cli: Option<&'static str>,
}

#[rstest]
#[case::file_integer(MaxBytesCase {
    config: Some("[cmds.run]\nmax_bytes = 1073741824\n"),
    env: &[],
    cli: None,
})]
#[case::environment_integer(MaxBytesCase {
    config: None,
    env: &[("CHUTORO_CMDS_RUN_MAX_BYTES", "1073741824")],
    cli: None,
})]
#[case::cli_integer(MaxBytesCase {
    config: None,
    env: &[],
    cli: Some("1073741824"),
})]
#[case::file_suffix(MaxBytesCase {
    config: Some("[cmds.run]\nmax_bytes = \"1G\"\n"),
    env: &[],
    cli: None,
})]
fn max_bytes_from_each_source_permits_a_run(
    #[from(project_dir)] dir_result: io::Result<TempDir>,
    #[case] case: MaxBytesCase,
) {
    let dir = dir_result.expect("temporary directory must be created");
    let corpus = write_corpus(&dir, "words.txt", FULL_CORPUS).expect("corpus must be written");
    if let Some(body) = case.config {
        write_config(&dir, body).expect("configuration file must be written");
    }

    let mut args = vec!["run"];
    if let Some(value) = case.cli {
        args.extend(["--max-bytes", value]);
    }
    args.extend(["text", corpus.as_str()]);
    let output = run_cli(&dir, &args, case.env).expect("the chutoro-cli binary must start");

    assert_text_summary(&output, "words", 5);
}
