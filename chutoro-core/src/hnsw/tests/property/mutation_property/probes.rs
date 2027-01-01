//! Clock and memory readings for the per-case record.
//!
//! The record takes both through [`Probes`], so its tests control them.

use std::{io, time::SystemTime};

use cap_std::{ambient_authority, fs_utf8::Dir};

/// Where a record's clock and memory readings come from.
#[derive(Clone, Copy)]
pub(super) struct Probes {
    pub(super) now: fn() -> SystemTime,
    pub(super) process_peak_kib: fn() -> Option<u64>,
}

impl Probes {
    /// The system clock, and Linux's high-water mark for this process.
    pub(super) const SYSTEM: Self = Self {
        now: SystemTime::now,
        process_peak_kib: logged_process_peak_kib,
    };
}

/// Reads the peak, logging why if it is unavailable. The record then says
/// `unknown`, because a missing reading must not fail the case.
fn logged_process_peak_kib() -> Option<u64> {
    linux_process_peak_kib()
        .inspect_err(|err| tracing::debug!(%err, "process peak memory is unavailable"))
        .ok()
}

/// Peak resident memory of this process so far, where Linux reports it.
fn linux_process_peak_kib() -> io::Result<u64> {
    let status =
        Dir::open_ambient_dir("/proc/self", ambient_authority())?.read_to_string("status")?;
    peak_kib_in(&status).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "no VmHWM value in /proc/self/status",
        )
    })
}

fn peak_kib_in(status: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    //! Tests for the memory reading.

    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::reported(
        "VmPeak:\t 900 kB\nVmHWM:\t   188440 kB\nVmRSS:\t 7 kB\n",
        Some(188_440)
    )]
    #[case::not_reported("VmPeak:\t 900 kB\n", None)]
    #[case::not_a_number("VmHWM:\t many kB\n", None)]
    fn peak_is_read_from_the_process_status(#[case] status: &str, #[case] expected: Option<u64>) {
        assert_eq!(peak_kib_in(status), expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_reports_a_peak() {
        assert!(linux_process_peak_kib().expect("peak") > 0);
    }
}
