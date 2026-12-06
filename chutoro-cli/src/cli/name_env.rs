//! Environment handling for the raw, textual data-source name.
//!
//! `OrthoConfig`'s environment provider interprets values before the field's
//! deserializer runs: an unquoted `7` becomes a number, `true` becomes a
//! boolean, `["words"]` becomes an array, and surrounding spaces are trimmed.
//! A source name is an arbitrary label, not structured data, so the selected
//! namespace reads its environment variable verbatim and hides it from the
//! structured merge. File values and an explicit `--name` still go through
//! the normal layered load.

use std::ffi::{OsStr, OsString};
use std::sync::Arc;

use ortho_config::{
    EnvSource, OrthoConfig, RequiredConfigSchema, ScanEnvSource, SharedScanEnvSource,
    SubcommandFileContext, load_and_merge_subcommand_for_with_sources_at,
};

use super::commands::CliError;
use super::config::{PARQUET_NAME_ENV, TEXT_NAME_ENV};

/// Inputs for one source namespace's name merge.
pub(super) struct NameMerge<'a> {
    /// Discovered configuration files.
    pub(super) files: SubcommandFileContext<'a>,
    /// The structured environment layer.
    pub(super) merge: SharedScanEnvSource,
    /// Named environment lookups for the verbatim value.
    pub(super) env: &'a dyn EnvSource,
    /// Environment variable that carries the raw name.
    pub(super) key: &'static str,
    /// Whether the command line supplied `--name`.
    pub(super) cli_present: bool,
}

/// Merge one source namespace's name from every layer, preserving the
/// environment value verbatim.
///
/// Precedence remains defaults < files < environment < explicit CLI. The
/// structured load is filtered so the environment cannot corrupt the text;
/// `raw_env` is then applied above the file value, and an explicit CLI name
/// still wins because the loaded value is returned when `cli_present` is true.
///
/// # Errors
/// Returns [`CliError::Config`] when a selected file is malformed.
pub(super) fn merge_source_name<T>(
    cli: &T,
    inputs: NameMerge<'_>,
) -> Result<Option<String>, CliError>
where
    T: NamedSource
        + OrthoConfig
        + serde::Serialize
        + Default
        + clap::CommandFactory
        + RequiredConfigSchema,
{
    let raw_env = raw_env_name(inputs.env, inputs.key);
    let filtered: SharedScanEnvSource = Arc::new(NameFilteredEnv {
        inner: inputs.merge,
    });
    let loaded = load_and_merge_subcommand_for_with_sources_at(cli, inputs.files, filtered)?.name();
    Ok(if inputs.cli_present {
        loaded
    } else {
        raw_env.or(loaded)
    })
}

/// A source namespace whose only setting is the data-source name.
pub(super) trait NamedSource {
    /// Return the loaded data-source name.
    fn name(&self) -> Option<String>;
}

/// Read a source name from the environment without the configuration
/// provider's scalar parsing or whitespace trimming.
fn raw_env_name(env: &dyn EnvSource, key: &str) -> Option<String> {
    env.get(key)
        .map(|value| value.to_string_lossy().into_owned())
}

/// Environment scan layer that hides the raw source-name variables.
///
/// [`merge_source_name`] reads the name verbatim, so the structured provider
/// must not also see it: an environment value such as `["words"]` is valid
/// structured syntax for an array, and deserializing that as a name would
/// reject a value the raw read preserves.
#[derive(Debug)]
struct NameFilteredEnv {
    /// The full environment layer.
    inner: SharedScanEnvSource,
}

impl ScanEnvSource for NameFilteredEnv {
    fn scan(&self) -> Vec<(OsString, OsString)> {
        self.inner
            .scan()
            .into_iter()
            .filter(|(key, _)| !is_raw_name_key(key))
            .collect()
    }
}

/// Report whether `key` names one of the verbatim source-name variables.
fn is_raw_name_key(key: &OsStr) -> bool {
    key.to_str().is_some_and(|text| {
        text.eq_ignore_ascii_case(PARQUET_NAME_ENV) || text.eq_ignore_ascii_case(TEXT_NAME_ENV)
    })
}
