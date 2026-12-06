//! The process clock seam.
//!
//! The series query defaults to "now" when `--now` is absent. Reading the
//! system clock inside the query path would make the default unreproducible
//! and untestable, so `main` injects a [`Clock`] and the query asks it for the
//! current instant.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::CliError;

/// Supplies the current time for commands that need "now".
pub trait Clock {
    /// Return seconds since the Unix epoch.
    ///
    /// # Errors
    ///
    /// Returns [`CliError`] when the platform clock cannot be represented.
    fn now_epoch(&self) -> Result<i64, CliError>;
}

/// The system clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_epoch(&self) -> Result<i64, CliError> {
        let elapsed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| CliError::Input("the system clock is before the epoch"))?;
        i64::try_from(elapsed.as_secs())
            .map_err(|_| CliError::Input("the system clock is out of range"))
    }
}
