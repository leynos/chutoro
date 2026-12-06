//! Environment handling for the raw, textual data-source name.
//!
//! `OrthoConfig`'s environment provider interprets values before the field's
//! deserializer runs: an unquoted `7` becomes a number, `true` becomes a
//! boolean, `["words"]` becomes an array, and surrounding spaces are trimmed.
//! A source name is an arbitrary label, not structured data, so the selected
//! namespace reads its environment variable verbatim and supplies it as the
//! highest explicit layer. That keeps the text intact, lets the environment
//! mask an invalid file value as precedence requires, and still leaves an
//! explicit `--name` on top.

use ortho_config::{
    EnvSource, OrthoConfig, RequiredConfigSchema, SharedScanEnvSource, SubcommandFileContext,
    load_and_merge_subcommand_for_with_sources_at,
};

use super::commands::CliError;

/// Inputs for one source namespace's name merge.
pub(super) struct NameMerge<'a> {
    /// Discovered configuration files.
    pub(super) files: SubcommandFileContext<'a>,
    /// The structured environment layer.
    pub(super) merge: SharedScanEnvSource,
}

/// Resolve the highest explicit source name above the file layer.
///
/// An explicit `--name` wins; otherwise the environment variable is read
/// verbatim, bypassing the provider's scalar parsing and whitespace trimming.
pub(super) fn explicit_source_name(
    cli_name: Option<&String>,
    env: &dyn EnvSource,
    key: &str,
) -> Option<String> {
    cli_name.cloned().or_else(|| raw_env_name(env, key))
}

/// Merge one source namespace's name from every layer.
///
/// The caller passes the explicit layer already built by
/// [`explicit_source_name`], so the loaded value is the winner: explicit CLI
/// or environment above each file, and the file value when neither is set.
/// An invalid file value is not deserialized when a higher layer overrides it.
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
    Ok(load_and_merge_subcommand_for_with_sources_at(cli, inputs.files, inputs.merge)?.name())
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
