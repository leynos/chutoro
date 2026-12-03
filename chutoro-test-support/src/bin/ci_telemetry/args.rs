//! Parse the small, fixed command line the collector invokes.
//!
//! The binary has four subcommands and a handful of `--name value` options. A
//! hand-written parser keeps the dependency surface unchanged and lets every
//! option be bounded before it reaches a filesystem call.

use std::collections::BTreeMap;
use std::ffi::OsString;

use crate::error::CliError;

/// The usage line every usage error points at.
pub const USAGE: &str = "ci_telemetry {normalize|health|missing|series} [--option value]...";

/// The largest accepted option value.
const MAX_OPTION_VALUE: usize = 512;

/// The largest accepted number of options.
const MAX_OPTIONS: usize = 24;

/// The operation the invocation asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// Join one run's REST data with its lane artefacts.
    Normalize,
    /// Summarize health from published observations.
    Health,
    /// List started lanes without a valid record.
    Missing,
    /// Print the placement series.
    Series,
}

impl Command {
    /// Parse one subcommand name.
    fn parse(value: &str) -> Option<Self> {
        match value {
            "normalize" => Some(Self::Normalize),
            "health" => Some(Self::Health),
            "missing" => Some(Self::Missing),
            "series" => Some(Self::Series),
            _ => None,
        }
    }
}

/// A parsed invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    /// The requested operation.
    pub command: Command,
    /// Options keyed by their name without the leading `--`.
    pub options: BTreeMap<String, String>,
}

impl Args {
    /// Parse arguments after the program name.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] for an unknown command, a malformed option,
    /// a duplicate option, a missing value, or an over-long value.
    ///
    /// # Examples
    ///
    /// ```text
    /// Args::parse(["normalize", "--lanes", "lanes.toml"])
    ///     .map(|args| args.option("lanes")) == Ok(Some("lanes.toml"))
    /// ```
    pub fn parse(arguments: impl Iterator<Item = OsString>) -> Result<Self, CliError> {
        let mut remaining = arguments;
        let command = remaining
            .next()
            .and_then(|value| value.into_string().ok())
            .and_then(|value| Command::parse(&value))
            .ok_or(CliError::Usage(USAGE))?;
        let mut options = BTreeMap::new();
        while let Some(raw_option) = remaining.next() {
            let option = raw_option
                .into_string()
                .map_err(|_| CliError::Usage(USAGE))?;
            let name = option
                .strip_prefix("--")
                .ok_or(CliError::Usage(USAGE))?
                .to_owned();
            if !is_option_name(&name) {
                return Err(CliError::Usage(USAGE));
            }
            if name == "fail-on-missing" {
                insert(&mut options, name, "true".to_owned())?;
                continue;
            }
            let value = remaining
                .next()
                .and_then(|value| value.into_string().ok())
                .ok_or(CliError::Usage(USAGE))?;
            if value.is_empty()
                || value.len() > MAX_OPTION_VALUE
                || value.chars().any(char::is_control)
            {
                return Err(CliError::Usage(USAGE));
            }
            insert(&mut options, name, value)?;
        }
        Ok(Self { command, options })
    }

    /// Return one option value.
    #[must_use]
    pub fn option(&self, name: &str) -> Option<&str> {
        self.options.get(name).map(String::as_str)
    }

    /// Return one required option value.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] when the option is absent.
    pub fn require(&self, name: &'static str) -> Result<&str, CliError> {
        self.option(name).ok_or(CliError::Usage(USAGE))
    }

    /// Report whether a flag is present.
    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        self.options.contains_key(name)
    }

    /// Reject any option the subcommand does not understand.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] when an unexpected option is present, so a
    /// workflow typo cannot be silently ignored.
    pub fn only(&self, allowed: &[&str]) -> Result<(), CliError> {
        if self
            .options
            .keys()
            .all(|key| allowed.contains(&key.as_str()))
        {
            return Ok(());
        }
        Err(CliError::Usage(USAGE))
    }
}

/// Insert one option, rejecting a duplicate and an excessive count.
fn insert(
    options: &mut BTreeMap<String, String>,
    name: String,
    value: String,
) -> Result<(), CliError> {
    if options.len() >= MAX_OPTIONS || options.contains_key(&name) {
        return Err(CliError::Usage(USAGE));
    }
    options.insert(name, value);
    Ok(())
}

/// Report whether `name` is a bounded option name.
fn is_option_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name.chars().all(|ch| ch.is_ascii_lowercase() || ch == '-')
}

#[cfg(test)]
mod tests {
    //! Tests for command-line parsing.

    use super::*;

    /// Parse from string slices.
    fn parse(arguments: &[&str]) -> Result<Args, CliError> {
        Args::parse(arguments.iter().map(OsString::from))
    }

    #[test]
    fn a_normalize_invocation_parses() {
        let args = parse(&["normalize", "--lanes", "lanes.toml"]).expect("must parse");
        assert_eq!(args.command, Command::Normalize);
        assert_eq!(args.option("lanes"), Some("lanes.toml"));
    }

    #[test]
    fn the_flag_needs_no_value() {
        let args = parse(&["health", "--records", "records.jsonl", "--fail-on-missing"])
            .expect("must parse");
        assert!(args.flag("fail-on-missing"));
    }

    #[test]
    fn an_unknown_command_is_a_usage_error() {
        assert!(matches!(parse(&["publish"]), Err(CliError::Usage(_))));
    }

    #[test]
    fn a_duplicate_option_is_a_usage_error() {
        assert!(matches!(
            parse(&["missing", "--records", "a", "--records", "b"]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn an_option_without_a_value_is_a_usage_error() {
        assert!(matches!(
            parse(&["series", "--dir"]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn an_over_long_value_is_a_usage_error() {
        let value = "x".repeat(MAX_OPTION_VALUE + 1);
        assert!(matches!(
            parse(&["series", "--dir", &value]),
            Err(CliError::Usage(_))
        ));
    }

    #[test]
    fn an_unexpected_option_is_rejected_by_the_command() {
        let args = parse(&["missing", "--records", "a", "--other", "b"]).expect("must parse");
        assert!(args.only(&["records"]).is_err());
        assert!(args.only(&["records", "other"]).is_ok());
    }
}
