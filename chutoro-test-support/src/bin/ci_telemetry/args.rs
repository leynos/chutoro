//! Parse the small, fixed command line the collector invokes.
//!
//! The binary has four subcommands and a closed set of `--name value` options.
//! A handwritten parser keeps the dependency surface unchanged and rejects an
//! unknown name before it reaches a filesystem call.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};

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

/// One option name the collector understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum OptionName {
    /// The lane inventory path.
    Lanes,
    /// The REST run payload path.
    Run,
    /// The REST jobs pages path.
    Jobs,
    /// The downloaded artefacts directory.
    Artifacts,
    /// The normalized JSON Lines output path.
    Output,
    /// The health summary output path.
    Health,
    /// The published observations path.
    Records,
    /// Enforce a health failure as a nonzero exit.
    FailOnMissing,
    /// The published series directory.
    Dir,
    /// The series window, such as `7d`.
    Window,
    /// A workflow file filter.
    Workflow,
    /// A job identifier filter.
    Job,
    /// A fixed current time for a reproducible query.
    Now,
}

impl OptionName {
    /// Parse one name without the leading `--`.
    fn parse(value: &str) -> Option<Self> {
        match value {
            "lanes" => Some(Self::Lanes),
            "run" => Some(Self::Run),
            "jobs" => Some(Self::Jobs),
            "artifacts" => Some(Self::Artifacts),
            "output" => Some(Self::Output),
            "health" => Some(Self::Health),
            "records" => Some(Self::Records),
            "fail-on-missing" => Some(Self::FailOnMissing),
            "dir" => Some(Self::Dir),
            "window" => Some(Self::Window),
            "workflow" => Some(Self::Workflow),
            "job" => Some(Self::Job),
            "now" => Some(Self::Now),
            _ => None,
        }
    }
}

/// A parsed invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Args {
    /// The requested operation.
    pub command: Command,
    /// Options keyed by their closed name.
    pub options: BTreeMap<OptionName, String>,
}

impl Args {
    /// Parse arguments after the program name.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] for an unknown command or option, a
    /// duplicate option, a missing value, or an over-long value.
    ///
    /// # Examples
    ///
    /// ```text
    /// Args::parse(["normalize", "--lanes", "lanes.toml"])
    ///     .map(|args| args.option(OptionName::Lanes)) == Ok(Some("lanes.toml"))
    /// ```
    pub fn parse(arguments: impl Iterator<Item = OsString>) -> Result<Self, CliError> {
        let mut remaining = arguments;
        let command_text = remaining
            .next()
            .ok_or(CliError::Usage("the command is missing"))?
            .into_string()
            .map_err(|_| CliError::Usage("the command is not UTF-8"))?;
        let command = Command::parse(&command_text)
            .ok_or(CliError::Usage("the command is not recognized"))?;
        let mut options = BTreeMap::new();
        while let Some(raw_option) = remaining.next() {
            let option = raw_option
                .into_string()
                .map_err(|_| CliError::Usage("an option is not UTF-8"))?;
            let name = option
                .strip_prefix("--")
                .and_then(OptionName::parse)
                .ok_or(CliError::Usage("an option is not recognized"))?;
            if name == OptionName::FailOnMissing {
                insert(&mut options, name, "true".to_owned())?;
                continue;
            }
            let value = remaining
                .next()
                .and_then(|value| value.into_string().ok())
                .ok_or(CliError::Usage("an option value is missing"))?;
            validate_value(&value)?;
            insert(&mut options, name, value)?;
        }
        Ok(Self { command, options })
    }

    /// Return one option value.
    #[must_use]
    pub fn option(&self, name: OptionName) -> Option<&str> {
        self.options.get(&name).map(String::as_str)
    }

    /// Return one required option value.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] when the option is absent.
    pub fn require(&self, name: OptionName) -> Result<&str, CliError> {
        self.option(name)
            .ok_or(CliError::Usage("a required option is missing"))
    }

    /// Report whether a flag is present.
    #[must_use]
    pub fn flag(&self, name: OptionName) -> bool {
        self.options.contains_key(&name)
    }

    /// Reject any option the subcommand does not understand.
    ///
    /// # Errors
    ///
    /// Returns [`CliError::Usage`] when an unexpected option is present, so a
    /// workflow typo cannot be silently ignored.
    pub fn only(&self, allowed: &[OptionName]) -> Result<(), CliError> {
        if self.options.keys().all(|key| allowed.contains(key)) {
            return Ok(());
        }
        Err(CliError::Usage("an option is not valid for this command"))
    }
}

/// Validate one option value.
fn validate_value(value: &str) -> Result<(), CliError> {
    if value.is_empty() {
        return Err(CliError::Usage("an option value is empty"));
    }
    if value.starts_with("--") {
        // A missing shell variable can otherwise hand the next option to this
        // one as its value and silently drop a flag such as --fail-on-missing.
        return Err(CliError::Usage("an option value looks like an option"));
    }
    if value.len() > MAX_OPTION_VALUE {
        return Err(CliError::Usage("an option value is too long"));
    }
    if value.chars().any(char::is_control) {
        return Err(CliError::Usage("an option value has a control character"));
    }
    Ok(())
}

/// Report whether the arguments ask for the usage line in a position where
/// the grammar allows it.
///
/// A standalone `--help` or `-h`, or one where an option name would appear,
/// is a request. The same text in an option-value position belongs to that
/// option, so `--output -h` names an output file rather than showing help.
#[must_use]
pub fn is_help_request(arguments: &[OsString]) -> bool {
    let mut remaining = arguments.iter();
    match remaining.next() {
        None => false,
        Some(first) if is_help_token(first) => true,
        Some(_) => help_after_command(remaining),
    }
}

/// Walk the tokens after the command, recognising help only where an option
/// name may appear.
fn help_after_command<'a>(mut remaining: impl Iterator<Item = &'a OsString>) -> bool {
    while let Some(token) = remaining.next() {
        if is_help_token(token) {
            return true;
        }
        // The next token is this option's value, even when it looks like help.
        if takes_value(token) && remaining.next().is_none() {
            return false;
        }
    }
    false
}

/// Report whether one token is an option that consumes the next token.
fn takes_value(token: &OsStr) -> bool {
    token
        .to_str()
        .and_then(|text| text.strip_prefix("--"))
        .and_then(OptionName::parse)
        .is_some_and(|name| name != OptionName::FailOnMissing)
}

/// Report whether one argument is a help flag.
fn is_help_token(value: &OsStr) -> bool {
    value
        .to_str()
        .is_some_and(|text| text == "--help" || text == "-h")
}

/// Insert one option, rejecting a duplicate and an excessive count.
fn insert(
    options: &mut BTreeMap<OptionName, String>,
    name: OptionName,
    value: String,
) -> Result<(), CliError> {
    if options.len() >= MAX_OPTIONS {
        return Err(CliError::Usage("too many options"));
    }
    if options.contains_key(&name) {
        return Err(CliError::Usage("an option is repeated"));
    }
    options.insert(name, value);
    Ok(())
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
        assert_eq!(args.option(OptionName::Lanes), Some("lanes.toml"));
    }

    #[test]
    fn the_flag_needs_no_value() {
        let args = parse(&["health", "--records", "records.jsonl", "--fail-on-missing"])
            .expect("must parse");
        assert!(args.flag(OptionName::FailOnMissing));
    }

    #[test]
    fn a_missing_option_names_its_reason() {
        let args = parse(&["normalize"]).expect("must parse");
        let error = args
            .require(OptionName::Lanes)
            .expect_err("a missing option must fail");
        assert!(error.to_string().contains("required option"));
    }

    #[test]
    fn an_unknown_command_is_a_usage_error() {
        assert!(matches!(parse(&["publish"]), Err(CliError::Usage(_))));
    }

    #[test]
    fn an_unknown_option_is_a_usage_error() {
        assert!(matches!(
            parse(&["missing", "--records", "a", "--unknown", "b"]),
            Err(CliError::Usage(_))
        ));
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
    fn help_is_only_a_request_in_an_option_position() {
        let arguments = |items: &[&str]| items.iter().map(OsString::from).collect::<Vec<_>>();
        assert!(is_help_request(&arguments(&["--help"])));
        assert!(is_help_request(&arguments(&["normalize", "--help"])));
        assert!(!is_help_request(&arguments(&[
            "health",
            "--records",
            "records.jsonl",
            "--output",
            "-h",
            "--fail-on-missing",
        ])));
        assert!(!is_help_request(&arguments(&["health", "--records", "-h"])));
    }

    #[test]
    fn a_help_like_value_belongs_to_its_option() {
        let args = parse(&[
            "health",
            "--records",
            "records.jsonl",
            "--output",
            "-h",
            "--fail-on-missing",
        ])
        .expect("must parse");
        assert_eq!(args.option(OptionName::Output), Some("-h"));
        assert!(args.flag(OptionName::FailOnMissing));
    }

    #[test]
    fn an_option_value_that_looks_like_an_option_is_a_usage_error() {
        assert!(matches!(
            parse(&[
                "health",
                "--records",
                "records.jsonl",
                "--output",
                "--fail-on-missing"
            ]),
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
        let args = parse(&["missing", "--records", "a", "--window", "7d"]).expect("must parse");
        assert!(args.only(&[OptionName::Records]).is_err());
        assert!(
            args.only(&[OptionName::Records, OptionName::Window])
                .is_ok()
        );
    }
}
