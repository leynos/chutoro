//! Logging initialization for the chutoro CLI.
//!
//! Installs a global `tracing` subscriber with optional JSON formatting and
//! bridges the `log` facade so crates using either API emit structured events.

use mockable::{DefaultEnv, Env};
use std::{
    env,
    sync::{Mutex, MutexGuard, OnceLock},
};
use thiserror::Error;
use tracing::subscriber::SetGlobalDefaultError;
use tracing_log::LogTracer;
use tracing_subscriber::{EnvFilter, Layer, fmt::format::FmtSpan, layer::SubscriberExt};

/// Environment variable selecting human-readable or JSON log output.
const LOG_FORMAT_ENV: &str = "CHUTORO_LOG_FORMAT";

/// Environment variable selecting tracing directives.
const RUST_LOG_ENV: &str = "RUST_LOG";

/// Filter applied when `RUST_LOG` is unset or invalid.
///
/// Span lifecycle events are logged at `info`, so an `info` default would
/// bury the summary under start-up noise on every run.
const DEFAULT_FILTER: &str = "warn";

/// Marker indicating that global logging initialization has completed.
static INITIALIZED: OnceLock<()> = OnceLock::new();

/// Mutex serializing logging initialization attempts.
static INIT_GUARD: OnceLock<Mutex<()>> = OnceLock::new();

/// Errors raised while initializing structured logging.
#[derive(Debug, Error)]
pub enum LoggingError {
    /// Environment variable contained invalid UTF-8 data.
    #[error("environment variable `{name}` contained invalid UTF-8: {source}")]
    InvalidUnicode {
        /// Name of the offending environment variable.
        name: &'static str,
        /// Underlying parse failure.
        #[source]
        source: env::VarError,
    },
    /// Unsupported log format requested via `CHUTORO_LOG_FORMAT`.
    #[error("unsupported log format `{provided}`; expected `human` or `json`")]
    UnsupportedFormat {
        /// Raw value supplied by the user.
        provided: String,
    },
    /// Failed to install the global tracing subscriber.
    #[error("failed to install tracing subscriber: {source}")]
    InstallFailed {
        /// Error raised when another global dispatcher is already set.
        #[source]
        source: SetGlobalDefaultError,
    },
}

/// Install global structured logging if it has not already been configured.
///
/// The log format defaults to human-readable output, but can be switched to
/// JSON by setting `CHUTORO_LOG_FORMAT=json`. Diagnostics are emitted to
/// `stderr` so CLI payloads on `stdout` remain parseable. The log level is
/// controlled via `RUST_LOG` and defaults to `warn`, so a successful run
/// writes only its summary unless the operator asks for diagnostics.
///
/// # Errors
/// Returns [`LoggingError`] if the environment variable contains invalid
/// Unicode or the requested format is unsupported. Subscriber installation
/// failures (for example, when another global logger is already registered)
/// are reported to `stderr` but do not cause this function to return an error.
pub fn init_logging() -> Result<(), LoggingError> {
    let guard = lock_init_guard();

    if INITIALIZED.get().is_some() {
        return Ok(());
    }

    match install_subscriber() {
        Ok(()) => {
            // The guard serializes initialization, so a duplicate marker
            // update would reveal an internal synchronization error.
            mark_initialized();
        }
        Err(LoggingError::InstallFailed { source }) => {
            report_logging_conflict(&source);
            mark_initialized();
        }
        Err(err) => {
            drop(guard);
            return Err(err);
        }
    }

    Ok(())
}

/// Acquire the logging-initialization guard, recovering from poisoning.
///
/// Initialization state is tracked by the [`INITIALIZED`] cell, so a poisoned
/// guard cannot corrupt it. The warning is emitted before the guard is
/// re-acquired. It repeats on each recovery rather than being reported once:
/// initialization is a cold path, and the poison flag is process-global and
/// never cleared, so a once-only report could be consumed by another caller
/// before the operator-visible attempt runs. A recovery that happens before
/// the global subscriber exists has no observer; a later attempt reports
/// again because the poison flag persists.
fn lock_init_guard() -> MutexGuard<'static, ()> {
    let mutex = INIT_GUARD.get_or_init(|| Mutex::new(()));
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            drop(poisoned.into_inner());
            tracing::warn!(
                target: "chutoro::poison_recovery",
                resource = "cli.logging.init_guard",
                "recovered from a poisoned lock"
            );
            mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }
}

/// Record that logging initialization has completed.
fn mark_initialized() {
    let was_already_initialized = INITIALIZED.set(()).is_err();
    debug_assert!(
        !was_already_initialized,
        "the initialization guard permits only one marker update",
    );
}

/// Build and install the configured tracing subscriber.
fn install_subscriber() -> Result<(), LoggingError> {
    install_subscriber_with_env(&DefaultEnv)
}

/// Install logging using an injected environment reader for test isolation.
fn install_subscriber_with_env(env: &dyn Env) -> Result<(), LoggingError> {
    let use_json = log_format_from_env(env)?;

    let env_filter = env_filter_from_env(env);

    let base_fmt_layer = tracing_subscriber::fmt::layer()
        .with_span_events(FmtSpan::FULL)
        .with_writer(std::io::stderr);

    let fmt_layer = if use_json {
        base_fmt_layer.json().with_span_list(true).boxed()
    } else {
        base_fmt_layer.boxed()
    };

    let subscriber = tracing_subscriber::registry()
        .with(env_filter)
        .with(fmt_layer);
    // `set_global_default` installs only the `tracing` dispatcher. The
    // `try_init` convenience would also install the `log` bridge, so pairing
    // it with the explicit bridge below reported a spurious conflict on every
    // run. Keep the failure until the bridge has been attempted.
    let dispatcher_install = tracing::subscriber::set_global_default(subscriber);

    // The dispatcher and the `log` bridge occupy separate global slots, so the
    // bridge is attempted even when installation above failed: a caller that
    // installed its own subscriber still gains forwarding from `log` records.
    // Installing it is best-effort. If another logger already owns the `log`
    // slot, crates emitting via the `log` facade continue using that logger;
    // tracing-native spans and events are unaffected.
    drop(LogTracer::init());

    dispatcher_install.map_err(|source| LoggingError::InstallFailed { source })
}

/// Read the requested output format through an injected environment reader.
fn log_format_from_env(env: &dyn Env) -> Result<bool, LoggingError> {
    match env.raw(LOG_FORMAT_ENV) {
        Ok(raw) => Ok(parse_log_format(&raw)?),
        Err(env::VarError::NotPresent) => Ok(false),
        Err(err @ env::VarError::NotUnicode(_)) => Err(LoggingError::InvalidUnicode {
            name: LOG_FORMAT_ENV,
            source: err,
        }),
    }
}

/// Build a tracing filter from an injected reader, defaulting to `warn`.
fn env_filter_from_env(env: &dyn Env) -> EnvFilter {
    env.raw(RUST_LOG_ENV)
        .ok()
        .and_then(|directives| EnvFilter::try_new(directives).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT_FILTER))
}

/// Emit a pre-initialization diagnostic to stderr when structured logging
/// initialization collides with an existing subscriber.
///
/// Clippy's `print_stderr` lint is denied workspace-wide; suppress it narrowly
/// for this pre-init diagnostic because structured logging is not yet available
/// and stderr is the only output channel.
///
/// # Examples
/// ```ignore
/// use tracing::subscriber::SetGlobalDefaultError;
///
/// fn on_conflict(err: SetGlobalDefaultError) {
///     report_logging_conflict(&err);
/// }
/// ```
#[expect(
    clippy::print_stderr,
    reason = "pre-initialization diagnostic; structured logging unavailable; stderr is sole output channel"
)]
fn report_logging_conflict(source: &SetGlobalDefaultError) {
    eprintln!("structured logging already configured elsewhere: {source}");
}

/// Parse the configured log format, returning whether JSON is enabled.
fn parse_log_format(raw: &str) -> Result<bool, LoggingError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "human" => Ok(false),
        "json" => Ok(true),
        other => Err(LoggingError::UnsupportedFormat {
            provided: other.to_owned(),
        }),
    }
}

#[cfg(test)]
mod tests {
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
    fn init_logging_poison_recovery_still_initializes() {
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
            init_logging().expect("poison recovery must still initialize logging");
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
}
