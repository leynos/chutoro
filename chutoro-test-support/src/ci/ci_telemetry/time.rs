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
pub fn parse_rfc3339_utc(input: &str) -> Option<i64> {
    let bytes = input.as_bytes();
    let mut index = 0usize;
    let year = read_number(bytes, &mut index, 4)?;
    expect(bytes, &mut index, b'-')?;
    let month = read_number(bytes, &mut index, 2)?;
    expect(bytes, &mut index, b'-')?;
    let day = read_number(bytes, &mut index, 2)?;
    expect(bytes, &mut index, b'T')?;
    let hour = read_number(bytes, &mut index, 2)?;
    expect(bytes, &mut index, b':')?;
    let minute = read_number(bytes, &mut index, 2)?;
    expect(bytes, &mut index, b':')?;
    let second = read_number(bytes, &mut index, 2)?;

    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        let digits = index.checked_sub(start)?;
        if digits == 0 || digits > 9 {
            return None;
        }
    }

    expect(bytes, &mut index, b'Z')?;
    if index != bytes.len() {
        return None;
    }

    if !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let seconds = days
        .checked_mul(86_400)?
        .checked_add(hour * 3_600)?
        .checked_add(minute * 60)?
        .checked_add(second)?;
    Some(seconds)
}

/// Read a fixed-width decimal field, rejecting a short field.
fn read_number(bytes: &[u8], index: &mut usize, width: usize) -> Option<i64> {
    let mut value = 0i64;
    for _ in 0..width {
        let digit = bytes.get(*index)?.checked_sub(b'0')?;
        if digit > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(i64::from(digit))?;
        *index += 1;
    }
    Some(value)
}

/// Consume one expected separator byte.
fn expect(bytes: &[u8], index: &mut usize, expected: u8) -> Option<()> {
    if bytes.get(*index) != Some(&expected) {
        return None;
    }
    *index += 1;
    Some(())
}

/// Return the number of days in `month` of `year` in the Gregorian calendar.
const fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Report whether `year` is a Gregorian leap year.
const fn is_leap_year(year: i64) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

/// Convert a civil date to days since 1970-01-01.
///
/// This is Howard Hinnant's `days_from_civil` algorithm. `div_euclid` and
/// `rem_euclid` are used deliberately: they have the floor semantics the
/// algorithm assumes for negative years, and they keep the calculation out of
/// the repository's ban on bare integer division.
const fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = if month <= 2 { year - 1 } else { year };
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let month_prime = (month + 9).rem_euclid(12);
    let day_of_year = (153 * month_prime + 2).div_euclid(5) + day - 1;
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
    fn fractional_seconds_are_ignored_because_the_series_is_whole_seconds() {
        assert_eq!(
            parse_rfc3339_utc("2026-12-03T12:34:56.987654321Z"),
            Some(1_796_301_296)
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
