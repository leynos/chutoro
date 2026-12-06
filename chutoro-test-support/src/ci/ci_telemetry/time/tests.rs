//! Tests for the RFC 3339 parser.

use proptest::prelude::*;

use super::*;

/// Test-local Gregorian leap rule, written independently of the parser.
fn oracle_is_leap(year: i64) -> bool {
    year.rem_euclid(4) == 0 && (year.rem_euclid(100) != 0 || year.rem_euclid(400) == 0)
}

/// Test-local month length, written independently of the parser.
fn oracle_month_days(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if oracle_is_leap(year) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Count seconds from the epoch by iterating whole days.
fn oracle_epoch(year: i64, month: u32, day: u32) -> i64 {
    let mut days = 0i64;
    for earlier in 1970..year {
        days += if oracle_is_leap(earlier) { 366 } else { 365 };
    }
    for earlier in 1..month {
        days += i64::from(oracle_month_days(year, earlier));
    }
    days += i64::from(day - 1);
    days * 86_400
}

/// Return the civil date one day after the supplied date.
fn oracle_next_date(year: i64, month: u32, day: u32) -> (i64, u32, u32) {
    if day < oracle_month_days(year, month) {
        (year, month, day + 1)
    } else if month < 12 {
        (year, month + 1, 1)
    } else {
        (year + 1, 1, 1)
    }
}

proptest! {
    /// Every valid civil date parses to the offset the independent day
    /// count produces, across months, years, centuries, and leap days.
    #[test]
    fn arbitrary_civil_dates_match_an_independent_oracle(
        year in 1970i64..2401,
        month in 1u32..13,
        day in 1u32..32,
        hour in 0u32..24,
        minute in 0u32..60,
        second in 0u32..60,
    ) {
        prop_assume!(day <= oracle_month_days(year, month));
        let text = format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
        );
        prop_assert_eq!(
            parse_rfc3339_utc(&text),
            Some(
                    oracle_epoch(year, month, day)
                        + i64::from(hour) * 3_600
                        + i64::from(minute) * 60
                        + i64::from(second),
                )
        );
    }

    /// One civil day is exactly 86,400 seconds, including across month,
    /// year, and leap-day boundaries.
    #[test]
    fn a_day_later_is_exactly_86_400_seconds_later(
        year in 1970i64..2401,
        month in 1u32..13,
        day in 1u32..32,
    ) {
        prop_assume!(day <= oracle_month_days(year, month));
        let (next_year, next_month, next_day) = oracle_next_date(year, month, day);
        let first = format!("{year:04}-{month:02}-{day:02}T12:00:00Z");
        let next = format!("{next_year:04}-{next_month:02}-{next_day:02}T12:00:00Z");
        prop_assert_eq!(
            parse_rfc3339_utc(&next),
            parse_rfc3339_utc(&first).map(|seconds| seconds + 86_400)
        );
    }
}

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
