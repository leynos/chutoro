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
    let (guard, recovered) = lock_init_guard();

    if INITIALIZED.get().is_some() {
        drop(guard);
        warn_init_guard_recovery(recovered);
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
            warn_init_guard_recovery(recovered);
            return Err(err);
        }
    }

    drop(guard);
    warn_init_guard_recovery(recovered);
    Ok(())
}

/// Acquire the logging-initialization guard, recovering from poisoning.
///
/// Initialization state is tracked by the [`INITIALIZED`] cell, so a poisoned
/// guard cannot corrupt it. The returned flag records whether this acquisition
/// recovered a poisoned lock; [`init_logging`] emits the warning after it has
/// released the guard and, on the success path, after the subscriber exists.
fn lock_init_guard() -> (MutexGuard<'static, ()>, bool) {
    let mutex = INIT_GUARD.get_or_init(|| Mutex::new(()));
    match mutex.lock() {
        Ok(guard) => (guard, false),
        Err(poisoned) => (poisoned.into_inner(), true),
    }
}

/// Emit the init-guard recovery warning after the guard has been released.
///
/// Initialization may run before any tracing subscriber exists, and a
/// configuration error returns before installing one, so tracing cannot carry
/// this diagnostic on every path. The existing narrow pre-initialization
/// stderr exception applies. The caller has released the guard before this
/// runs, and a later call reports again because the poison flag persists.
#[expect(
    clippy::print_stderr,
    reason = "pre-initialization diagnostic; tracing may have no subscriber; stderr is the only guaranteed channel"
)]
fn warn_init_guard_recovery(recovered: bool) {
    if recovered {
        eprintln!(
            "chutoro::poison_recovery: recovered from a poisoned lock \
             (resource=cli.logging.init_guard, operation=init_logging)"
        );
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
mod tests;
