//! Select and order the observations that answer a placement question.
//!
//! The series command reads published observations back and filters them to a
//! bounded time window. Selection is pure and deterministic so the Make
//! target can be tested without a network or a clock.

use thiserror::Error;

use super::observation::Observation;
use super::time::parse_rfc3339_utc_nanos;

/// The largest window the series command accepts, in seconds.
const MAX_WINDOW_SECONDS: u64 = 90 * 24 * 60 * 60;

/// The window and filters for one series query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeriesFilter {
    /// Workflow file name filter, when supplied.
    pub workflow: Option<String>,
    /// Job identifier filter, when supplied.
    pub job: Option<String>,
    /// Current time as seconds since the epoch.
    pub now_epoch: i64,
    /// Window length in seconds, counting back from `now_epoch`.
    pub window_seconds: u64,
}

/// A problem with a series query or its input.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SeriesError {
    /// The window is zero or beyond the supported bound.
    #[error("the series window must be between one second and ninety days")]
    Window,
    /// A published observation carries an unparseable run timestamp.
    #[error("a published observation has an invalid run timestamp")]
    Timestamp,
}

impl SeriesFilter {
    /// Validate the filter.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Window`] when the window is zero or exceeds
    /// ninety days.
    pub const fn validate(&self) -> Result<(), SeriesError> {
        if self.window_seconds == 0 || self.window_seconds > MAX_WINDOW_SECONDS {
            return Err(SeriesError::Window);
        }
        Ok(())
    }

    /// Return whether an observation belongs in this series.
    ///
    /// # Errors
    ///
    /// Returns [`SeriesError::Timestamp`] when the observation's run creation
    /// timestamp is not an RFC 3339 UTC timestamp.
    pub fn includes(&self, observation: &Observation) -> Result<bool, SeriesError> {
        let created =
            parse_rfc3339_utc_nanos(&observation.run_created_at).ok_or(SeriesError::Timestamp)?;
        let cutoff = self
            .now_epoch
            .saturating_sub(i64::try_from(self.window_seconds).unwrap_or(i64::MAX));
        let workflow_ok = self
            .workflow
            .as_ref()
            .is_none_or(|workflow| workflow == &observation.workflow);
        let job_ok = self.job.as_ref().is_none_or(|job| job == &observation.job);
        if created < (cutoff, 0) {
            return Ok(false);
        }
        if created > (self.now_epoch, 0) {
            return Ok(false);
        }
        if !workflow_ok {
            return Ok(false);
        }
        Ok(job_ok)
    }
}

/// Return the observations in the window, ordered for reading.
///
/// # Errors
///
/// Returns [`SeriesError`] when the window is invalid or a published
/// observation carries an unparseable timestamp.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::series::{SeriesFilter, select};
///
/// let filter = SeriesFilter {
///     workflow: None,
///     job: Some("build-test".to_owned()),
///     now_epoch: 1_796_301_296,
///     window_seconds: 86_400,
/// };
/// let selected = select(&[], &filter).expect("an empty series is valid");
/// assert!(selected.is_empty());
/// ```
pub fn select<'a>(
    observations: &'a [Observation],
    filter: &SeriesFilter,
) -> Result<Vec<&'a Observation>, SeriesError> {
    filter.validate()?;
    let mut selected = observations
        .iter()
        .filter_map(|observation| match filter.includes(observation) {
            Ok(true) => Some(Ok(observation)),
            Ok(false) => None,
            Err(error) => Some(Err(error)),
        })
        .collect::<Result<Vec<_>, _>>()?;
    selected.sort_by(|left, right| {
        let left_created = parse_rfc3339_utc_nanos(&left.run_created_at).unwrap_or((i64::MIN, 0));
        let right_created = parse_rfc3339_utc_nanos(&right.run_created_at).unwrap_or((i64::MIN, 0));
        (
            left_created,
            left.run_id,
            &left.workflow,
            &left.job,
            &left.matrix_value,
        )
            .cmp(&(
                right_created,
                right.run_id,
                &right.workflow,
                &right.job,
                &right.matrix_value,
            ))
    });
    Ok(selected)
}

/// Parse a window such as `7d`, `48h`, or `3600s`.
///
/// # Errors
///
/// Returns [`SeriesError::Window`] when the form is not a positive integer
/// with a supported unit.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::series::parse_window;
///
/// assert_eq!(parse_window("7d"), Ok(7 * 86_400));
/// assert_eq!(parse_window("48h"), Ok(48 * 3_600));
/// assert!(parse_window("0d").is_err());
/// ```
pub fn parse_window(value: &str) -> Result<u64, SeriesError> {
    let mut chars = value.chars();
    let unit = chars.next_back().ok_or(SeriesError::Window)?;
    let multiplier = match unit {
        's' => 1,
        'h' => 3_600,
        'd' => 86_400,
        _ => return Err(SeriesError::Window),
    };
    let amount = chars
        .as_str()
        .parse::<u64>()
        .map_err(|_| SeriesError::Window)?;
    let seconds = amount.checked_mul(multiplier).ok_or(SeriesError::Window)?;
    if seconds == 0 || seconds > MAX_WINDOW_SECONDS {
        return Err(SeriesError::Window);
    }
    Ok(seconds)
}

#[cfg(test)]
mod tests;
