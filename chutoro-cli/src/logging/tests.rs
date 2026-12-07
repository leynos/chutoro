//! Unit tests for logging initialization.

use super::*;

use mockable::MockEnv;
use rstest::rstest;

/// Environment variable selecting the child-process poison scenario.
const POISON_CHILD_ENV: &str = "CHUTORO_INIT_LOGGING_POISON_CHILD";

/// Fully qualified name of the child test, as libtest reports it.
const POISON_TEST_NAME: &str = "logging::tests::init_logging_poison_recovery_warning_is_observable";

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
    use mockable::{DefaultEnv, Env};

    if DefaultEnv.raw(POISON_CHILD_ENV).is_ok() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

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

        init_logging().expect("the first call must recover");
        init_logging().expect("the idempotent retry must recover");
        return;
    }

    let executable = std::env::current_exe().expect("the test binary path must resolve");
    let output = std::process::Command::new(executable)
        .args(["--exact", POISON_TEST_NAME, "--nocapture"])
        .env(POISON_CHILD_ENV, "1")
        .env_remove("CHUTORO_LOG_FORMAT")
        .output()
        .expect("the child test must run");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "the child test must succeed; stderr: {stderr}"
    );
    assert!(
        stderr.contains("resource=cli.logging.init_guard"),
        "the child must report the init-guard resource; stderr: {stderr}"
    );
    assert!(
        stderr.contains("recovered from a poisoned lock"),
        "the child must report the recovery; stderr: {stderr}"
    );
}
