//! Tests for the record's text formats.

use proptest::prelude::*;
use rstest::rstest;

use super::*;

#[rstest]
#[case::running("outcomes 9\n5 7 started\n6 8 operation 0\n", (9, 5, Some(8)))]
#[case::unknown_peak("outcomes 0\n5 unknown started\n", (0, 5, None))]
#[case::line_cut_short("outcomes 9\n5 7 started\n6 8 oper", (9, 5, Some(7)))]
fn case_is_read_from_complete_lines(
    #[case] log: &str,
    #[case] (outcomes_before, began, process_peak_kib): (usize, u64, Option<u64>),
) {
    let expected = LoggedCase {
        outcomes_before,
        began,
        process_peak_kib,
    };
    assert_eq!(LoggedCase::parse(log), Ok(expected));
}

/// Reading any of these as zero or as absent would miscount the case.
#[rstest]
#[case::empty("", MalformedLog::Header(String::new()))]
#[case::no_count("5 7 started\n", MalformedLog::Header("5 7 started".to_owned()))]
#[case::count_not_a_number(
    "outcomes x\n5 7 started\n",
    MalformedLog::Header("outcomes x".to_owned())
)]
#[case::count_alone("outcomes 9\n", MalformedLog::NoPhase)]
#[case::time_not_a_number(
    "outcomes 9\nx 7 started\n",
    MalformedLog::Progress("x 7 started".to_owned())
)]
#[case::peak_not_a_number(
    "outcomes 9\n5 x started\n",
    MalformedLog::Progress("5 x started".to_owned())
)]
#[case::no_phase_name("outcomes 9\n5 7\n", MalformedLog::Progress("5 7".to_owned()))]
#[case::later_line(
    "outcomes 9\n5 7 started\nx 8 operation 0\n",
    MalformedLog::Progress("x 8 operation 0".to_owned())
)]
fn malformed_log_is_an_error(#[case] log: &str, #[case] expected: MalformedLog) {
    assert_eq!(LoggedCase::parse(log), Err(expected));
}

proptest! {
    /// The header and first phase are one write; a kill can cut any later line.
    #[test]
    fn written_log_reads_back_wherever_a_later_line_is_cut(
        outcomes_before in any::<usize>(),
        readings in prop::collection::vec(any::<(u64, Option<u64>)>(), 1..6),
        cut in any::<prop::sample::Index>(),
    ) {
        let lines: Vec<_> = readings
            .iter()
            .map(|&(millis, process_peak_kib)| {
                Reading { millis, process_peak_kib }.progress_line(&"operation 3")
            })
            .collect();
        let start = header(outcomes_before).len() + lines.first().map_or(0, String::len);
        let mut log = header(outcomes_before) + &lines.concat();
        log.truncate(start + cut.index(log.len() - start + 1));

        let whole = log.lines().count() - 1 - usize::from(!log.ends_with('\n'));
        let expected = LoggedCase {
            outcomes_before,
            began: readings.first().map_or(0, |reading| reading.0),
            process_peak_kib: readings.iter().take(whole).filter_map(|reading| reading.1).max(),
        };
        prop_assert_eq!(LoggedCase::parse(&log), Ok(expected));
    }
}
