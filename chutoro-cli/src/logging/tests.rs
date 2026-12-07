//! Unit tests for logging initialization.

use super::*;

use mockable::MockEnv;
use rstest::rstest;

#[rstest]
#[case("human", false)]
#[case("HUMAN", false)]
#[case(" json ", true)]
fn parse_log_format_accepts_supported_values(#[case] raw: &str, #[case] expected: bool) {
    let format = parse_log_format(raw).expect("format must parse");
    assert_eq!(format, expected);
}

#[test]
fn parse_log_format_rejects_unknown_values() {
    let err = parse_log_format("xml").expect_err("xml is not supported");
    match err {
        LoggingError::UnsupportedFormat { provided } => assert_eq!(provided, "xml"),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[rstest]
#[case(Ok("human".to_owned()), false)]
#[case(Ok("json".to_owned()), true)]
#[case(Err(env::VarError::NotPresent), false)]
fn log_format_uses_injected_environment(
    #[case] value: Result<String, env::VarError>,
    #[case] expected: bool,
) {
    let mut env = MockEnv::new();
    env.expect_raw().returning(move |key| {
        assert_eq!(key, LOG_FORMAT_ENV);
        value.clone()
    });

    let result = log_format_from_env(&env).expect("format must resolve");
    assert_eq!(result, expected);
}

#[test]
fn log_format_rejects_invalid_injected_value() {
    let mut env = MockEnv::new();
    env.expect_raw().returning(|key| {
        assert_eq!(key, LOG_FORMAT_ENV);
        Ok("xml".to_owned())
    });

    let error = log_format_from_env(&env).expect_err("invalid format must fail");
    assert!(matches!(error, LoggingError::UnsupportedFormat { .. }));
}

#[test]
fn env_filter_uses_injected_rust_log() {
    let mut env = MockEnv::new();
    env.expect_raw().returning(|key| {
        assert_eq!(key, RUST_LOG_ENV);
        Ok("debug".to_owned())
    });

    assert_eq!(env_filter_from_env(&env).to_string(), "debug");
}

/// Assert that a resolved filter is the documented `warn` default.
///
/// Comparing against [`DEFAULT_FILTER`] keeps these tests in step with the
/// intended policy, while the literal pins the level users actually
/// observe. Without the literal, changing the constant to `error` would
/// keep every fallback test green.
fn assert_default_filter(filter: &str) {
    assert_eq!(filter, DEFAULT_FILTER);
    assert_eq!(filter, "warn");
}

#[test]
fn env_filter_defaults_when_rust_log_is_unavailable() {
    let mut env = MockEnv::new();
    env.expect_raw().returning(|key| {
        assert_eq!(key, RUST_LOG_ENV);
        Err(env::VarError::NotPresent)
    });

    assert_default_filter(&env_filter_from_env(&env).to_string());
}

#[test]
fn env_filter_defaults_when_rust_log_is_invalid() {
    let mut env = MockEnv::new();
    env.expect_raw().returning(|key| {
        assert_eq!(key, RUST_LOG_ENV);
        Ok("chutoro=not-a-level".to_owned())
    });

    assert_default_filter(&env_filter_from_env(&env).to_string());
}

#[test]
fn init_logging_is_idempotent() {
    init_logging().expect("logging must initialize");
    init_logging().expect("subsequent calls must be no-ops");
}

#[test]
fn install_reports_a_conflict_when_a_dispatcher_is_already_set() {
    // Take the dispatcher slot the way an embedding caller would. The
    // result is ignored because another test in this binary may have taken
    // it first; either way the slot is occupied before installation runs.
    drop(tracing::subscriber::set_global_default(
        tracing_subscriber::registry(),
    ));

    let mut env = MockEnv::new();
    env.expect_raw()
        .returning(|_| Err(env::VarError::NotPresent));

    let error = install_subscriber_with_env(&env)
        .expect_err("installing over an existing dispatcher must fail");
    assert!(matches!(error, LoggingError::InstallFailed { .. }));
}

#[test]
fn init_logging_poison_recovery_warning_is_observable() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
    use tracing::Level;

    let mutex = INIT_GUARD.get_or_init(|| Mutex::new(()));
    let poisoned = catch_unwind(AssertUnwindSafe(|| {
        let _guard = mutex.lock().expect("fresh init guard must be available");
        panic!("poison the logging init guard for this test");
    }));
    assert!(poisoned.is_err(), "the poisoning panic must unwind");
    assert!(
        mutex.is_poisoned(),
        "the fixture must actually poison the init guard"
    );

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    tracing::subscriber::with_default(subscriber, || {
        init_logging().expect("poison recovery must not fail logging initialization");
    });

    let events = layer.events();
    assert!(
        events.iter().any(|event| {
            event.level == Level::WARN
                && event.target == "chutoro::poison_recovery"
                && event
                    .fields
                    .get("resource")
                    .is_some_and(|value| value == "cli.logging.init_guard")
                && event
                    .fields
                    .get("message")
                    .is_some_and(|value| value == "recovered from a poisoned lock")
        }),
        "the init-guard recovery must be observable; events: {events:?}"
    );
}
