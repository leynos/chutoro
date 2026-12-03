//! Parse GitHub's RFC 3339 UTC timestamps without a date dependency.
//!
//! GitHub REST emits timestamps in one form, `YYYY-MM-DDTHH:MM:SSZ`, with an
//! optional fractional second. The collector only ever subtracts two of them,
//! so the parser returns seconds since the Unix epoch and rejects anything
//! outside the documented shape. A full date library would add a dependency
//! for a single fixed format.

/// Parse one GitHub RFC 3339 UTC timestamp into seconds since the epoch.
///
/// The accepted form is `YYYY-MM-DDTHH:MM:SSZ`, optionally with one to nine
/// fractional-second digits before the `Z`. An offset other than `Z` is
/// rejected because GitHub does not emit one and accepting it would silently
/// change the meaning of a queue wait.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::time::parse_rfc3339_utc;
///
/// assert_eq!(parse_rfc3339_utc("1970-01-01T00:00:00Z"), Some(0));
/// assert_eq!(parse_rfc3339_utc("2026-12-03T12:34:56Z"), Some(1_796_301_296));
/// assert_eq!(parse_rfc3339_utc("2026-12-03T12:34:56.250Z"), Some(1_796_301_296));
/// assert_eq!(parse_rfc3339_utc("2026-12-03 12:34:56"), None);
/// ```
#[must_use]
pub fn parse_rfc3339_utc(input: &str) -> Option<i64> {
    parse_timestamp(input).map(|(seconds, _)| seconds)
}

/// Parse one timestamp into seconds and fractional nanoseconds.
///
/// Series ordering needs the full instant so two runs in the same second sort
/// chronologically rather than by identifier.
///
/// # Examples
///
/// ```
/// use chutoro_test_support::ci::ci_telemetry::time::parse_rfc3339_utc_nanos;
///
/// assert_eq!(
///     parse_rfc3339_utc_nanos("2026-12-03T12:34:56.250Z"),
///     Some((1_796_301_296, 250_000_000))
/// );
/// ```
#[must_use]
pub fn parse_rfc3339_utc_nanos(input: &str) -> Option<(i64, u32)> {
    parse_timestamp(input)
}

/// Parse one timestamp into epoch seconds and fractional nanoseconds.
fn parse_timestamp(input: &str) -> Option<(i64, u32)> {
    let mut cursor = Cursor::new(input);
    let (year, month, day) = cursor.read_date()?;
    let (hour, minute, second, nanos) = cursor.read_time()?;
    cursor.expect(b'Z')?;
    if !cursor.is_at_end() {
        return None;
    }
    let time = CivilTime {
        year,
        month,
        day,
        hour,
        minute,
        second,
    };
    if !is_valid_date(&time) {
        return None;
    }
    if !is_valid_time(&time) {
        return None;
    }
    Some((seconds_since_epoch(&time)?, nanos))
}

/// One parsed calendar date and time of day.
struct CivilTime {
    /// Calendar year.
    year: i64,
    /// Calendar month, 1 to 12.
    month: i64,
    /// Day of month.
    day: i64,
    /// Hour of day.
    hour: i64,
    /// Minute of hour.
    minute: i64,
    /// Second of minute.
    second: i64,
}

/// A byte cursor over one timestamp.
struct Cursor<'a> {
    /// The input bytes.
    bytes: &'a [u8],
    /// The current offset.
    index: usize,
}

impl<'a> Cursor<'a> {
    /// Start at the first byte.
    const fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            index: 0,
        }
    }

    /// Read `YYYY-MM-DDT`.
    fn read_date(&mut self) -> Option<(i64, i64, i64)> {
        let year = self.read_number(4)?;
        self.expect(b'-')?;
        let month = self.read_number(2)?;
        self.expect(b'-')?;
        let day = self.read_number(2)?;
        self.expect(b'T')?;
        Some((year, month, day))
    }

    /// Read `HH:MM:SS` and an optional fractional second.
    fn read_time(&mut self) -> Option<(i64, i64, i64, u32)> {
        let hour = self.read_number(2)?;
        self.expect(b':')?;
        let minute = self.read_number(2)?;
        self.expect(b':')?;
        let second = self.read_number(2)?;
        let nanos = self.skip_fraction()?;
        Some((hour, minute, second, nanos))
    }

    /// Read a fixed-width decimal field, rejecting a short field.
    fn read_number(&mut self, width: usize) -> Option<i64> {
        let mut value = 0i64;
        for _ in 0..width {
            let digit = self.byte()?.checked_sub(b'0')?;
            if digit > 9 {
                return None;
            }
            value = value.checked_mul(10)?.checked_add(i64::from(digit))?;
            self.index += 1;
        }
        Some(value)
    }

    /// Consume one expected separator byte.
    fn expect(&mut self, expected: u8) -> Option<()> {
        if self.byte() != Some(expected) {
            return None;
        }
        self.index += 1;
        Some(())
    }

    /// Consume an optional fractional second and return it as nanoseconds.
    fn skip_fraction(&mut self) -> Option<u32> {
        if self.byte() != Some(b'.') {
            return Some(0);
        }
        self.index += 1;
        let start = self.index;
        while self.byte().is_some_and(|byte| byte.is_ascii_digit()) {
            self.index += 1;
        }
        let digits = self.index.checked_sub(start)?;
        if digits == 0 {
            return None;
        }
        if digits > 9 {
            return None;
        }
        let fractional = self.bytes.get(start..self.index)?;
        let mut nanos = 0u32;
        for byte in fractional {
            let digit = byte.checked_sub(b'0')?;
            nanos = nanos.checked_mul(10)?.checked_add(u32::from(digit))?;
        }
        for _ in digits..9 {
            nanos = nanos.checked_mul(10)?;
        }
        Some(nanos)
    }

    /// Return the current byte.
    fn byte(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    /// Report whether the cursor consumed every byte.
    const fn is_at_end(&self) -> bool {
        self.index == self.bytes.len()
    }
}

/// Report whether the fields form a real calendar date.
fn is_valid_date(time: &CivilTime) -> bool {
    if !(1..=12).contains(&time.month) {
        return false;
    }
    if time.day < 1 {
        return false;
    }
    time.day <= days_in_month(time)
}

/// Report whether the fields form a real time of day.
fn is_valid_time(time: &CivilTime) -> bool {
    if !(0..24).contains(&time.hour) {
        return false;
    }
    if !(0..60).contains(&time.minute) {
        return false;
    }
    (0..60).contains(&time.second)
}

/// Convert one valid timestamp into seconds since the epoch.
fn seconds_since_epoch(time: &CivilTime) -> Option<i64> {
    let days = days_from_civil(time);
    let day_seconds = days.checked_mul(86_400)?;
    let hour_seconds = time.hour.checked_mul(3_600)?;
    let minute_seconds = time.minute.checked_mul(60)?;
    day_seconds
        .checked_add(hour_seconds)?
        .checked_add(minute_seconds)?
        .checked_add(time.second)
}

/// Return the number of days in the time's month.
const fn days_in_month(time: &CivilTime) -> i64 {
    match time.month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(time) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Report whether the time's year is a Gregorian leap year.
const fn is_leap_year(time: &CivilTime) -> bool {
    let year = time.year;
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

/// Convert a civil date to days since 1970-01-01.
///
/// This is Howard Hinnant's `days_from_civil` algorithm. `div_euclid` and
/// `rem_euclid` are used deliberately: they have the floor semantics the
/// algorithm assumes for negative years, and they keep the calculation out of
/// the repository's ban on bare integer division.
const fn days_from_civil(time: &CivilTime) -> i64 {
    let adjusted_year = if time.month <= 2 {
        time.year - 1
    } else {
        time.year
    };
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let month_prime = (time.month + 9).rem_euclid(12);
    let day_of_year = (153 * month_prime + 2).div_euclid(5) + time.day - 1;
    let day_of_era =
        year_of_era * 365 + year_of_era.div_euclid(4) - year_of_era.div_euclid(100) + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    //! Tests for the RFC 3339 parser.

    use super::*;

    #[test]
    fn the_epoch_is_zero() {
        assert_eq!(parse_rfc3339_utc("1970-01-01T00:00:00Z"), Some(0));
    }

    #[test]
    fn a_known_timestamp_matches_its_epoch_second() {
        assert_eq!(
            parse_rfc3339_utc("2026-12-03T12:34:56Z"),
            Some(1_796_301_296)
        );
    }

    #[test]
    fn fractional_seconds_are_ignored_by_the_seconds_parser() {
        assert_eq!(
            parse_rfc3339_utc("2026-12-03T12:34:56.987654321Z"),
            Some(1_796_301_296)
        );
    }

    #[test]
    fn fractional_seconds_are_preserved_for_ordering() {
        assert_eq!(
            parse_rfc3339_utc_nanos("2026-12-03T12:34:56.25Z"),
            Some((1_796_301_296, 250_000_000))
        );
        assert_eq!(
            parse_rfc3339_utc_nanos("2026-12-03T12:34:56.000000001Z"),
            Some((1_796_301_296, 1))
        );
        assert_eq!(
            parse_rfc3339_utc_nanos("2026-12-03T12:34:56Z"),
            Some((1_796_301_296, 0))
        );
    }

    #[test]
    fn leap_days_are_accepted_only_in_leap_years() {
        assert!(parse_rfc3339_utc("2024-02-29T00:00:00Z").is_some());
        assert!(parse_rfc3339_utc("2026-02-29T00:00:00Z").is_none());
        assert!(parse_rfc3339_utc("2000-02-29T00:00:00Z").is_some());
        assert!(parse_rfc3339_utc("1900-02-29T00:00:00Z").is_none());
    }

    #[test]
    fn malformed_forms_are_rejected() {
        for input in [
            "",
            "2026-12-03T12:34:56",
            "2026-12-03T12:34:56+00:00",
            "2026-13-03T12:34:56Z",
            "2026-12-00T12:34:56Z",
            "2026-12-03T24:00:00Z",
            "2026-12-03T12:60:00Z",
            "2026-12-03T12:34:60Z",
            "2026-12-03T12:34:56.Z",
            "2026-12-03T12:34:56.1234567890Z",
            "2026-12-03T12:34:56ZZ",
            "abcd-12-03T12:34:56Z",
        ] {
            assert_eq!(parse_rfc3339_utc(input), None, "{input:?}");
        }
    }
}
