//! Tests for the handwritten argument parser.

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
fn a_health_write_invocation_parses() {
    let args = parse(&[
        "health-write",
        "--records",
        "records.jsonl",
        "--output",
        "health.json",
    ])
    .expect("must parse");
    assert_eq!(args.command, Command::HealthWrite);
    assert_eq!(args.option(OptionName::Output), Some("health.json"));
}

#[test]
fn the_flag_needs_no_value() {
    let args =
        parse(&["health", "--records", "records.jsonl", "--fail-on-missing"]).expect("must parse");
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
