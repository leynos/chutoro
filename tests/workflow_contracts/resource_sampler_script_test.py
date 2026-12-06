"""Drive the CI resource sampler's readings against controlled inputs.

The wiring contract proves the two build lanes start and report the sampler;
this module proves the sampler answers the question they carry it for. Every
reading comes from a controlled ``/proc/meminfo`` and a fake ``df``, so a peak
and its percentage are arithmetic on known values rather than whatever the
test host happened to be doing. The process-lifecycle cases live in
``resource_sampler_lifecycle_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import re
import signal
import time
import typing as typ
from pathlib import Path

import pytest
from resource_sampler_support import (
    expect_in,
    expect_match,
    prepare,
    run_action,
    sampler_environment,
    wait_for_value,
    wait_until_gone,
    write_disk_reading,
    write_is_denied,
    write_meminfo,
)


def test_peaks_and_percentage_match_controlled_readings(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The summary reports the worst reading and its share of capacity.

    The two readings move in opposite directions after the first sample, so a
    report that merely echoed the final state would show a lower peak and a
    higher low-water mark than the run actually reached.
    """
    environment = start_sampler()

    write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=750_000)
    write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

    reported = run_action("report", environment)
    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("peak memory used 292 MiB of 976 MiB (30%)", reported.stdout + reported.stderr)
    expect_in("peak disk used 78 MiB of 195 MiB (40%)", reported.stdout + reported.stderr)
    expect_in("minimum free disk 117 MiB", reported.stdout + reported.stderr)

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("### Resource sampler (contract-job)", summary)
    expect_in("| Peak memory used | 292 MiB of 976 MiB (30%) |", summary)
    expect_in("| Peak disk used | 78 MiB of 195 MiB (40%) |", summary)
    expect_in("| Minimum free disk | 117 MiB |", summary)


def test_the_disk_reading_names_the_workspace_volume(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The reading is the workspace volume, not the caller's directory."""
    start_sampler()

    arguments = (tmp_path / "df-readings.args").read_text(encoding="utf-8").strip()

    assert arguments == f"-Pk {tmp_path}", (
        f"df was called with {arguments!r}"
    )


def test_the_report_takes_a_final_reading(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A job that ends between intervals still records its last state.

    The loop is stopped before the readings worsen, so only the report's own
    final sample can have produced the figures the summary carries.
    """
    environment = start_sampler(used_kib=100_000, free_kib=150_000)
    pid = int(
        (tmp_path / "state" / "contract-job" / "sampler.pid")
        .read_text(encoding="utf-8")
        .strip()
    )
    os.kill(pid, signal.SIGTERM)
    assert wait_until_gone(pid), "the loop did not stop before the final sample"
    write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000)
    write_disk_reading(tmp_path / "df-readings", free_kib=90_000)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | 390 MiB of 976 MiB (40%) |", summary)
    expect_in("| Peak disk used | 107 MiB of 195 MiB (55%) |", summary)
    expect_in("| Minimum free disk | 87 MiB |", summary)


def test_the_background_loop_records_intermediate_extrema(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A loop that never samples cannot pass this test.

    Every other runtime test uses a long interval, so the foreground readings
    make them pass whether or not the background loop ever wakes. Here the
    loop is given a short interval, driven past the starting readings, and
    then the starting readings are restored before the report. Only the loop
    can have recorded the extrema the report must retain.
    """
    environment = start_sampler(used_kib=100_000, free_kib=150_000, interval="0.1")
    state = tmp_path / "state" / "contract-job"
    write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000)
    write_disk_reading(tmp_path / "df-readings", free_kib=90_000)
    assert wait_for_value(state / "peak-memory-kib", "400000"), (
        "the background loop never recorded the higher memory reading"
    )
    assert wait_for_value(state / "min-free-kib", "90000"), (
        "the background loop never recorded the lower free-disk reading"
    )
    write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=900_000)
    write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

    reported = run_action("report", environment)
    assert reported.returncode == 0, reported.stdout + reported.stderr

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | 390 MiB of 976 MiB (40%) |", summary)
    expect_in("| Peak disk used | 107 MiB of 195 MiB (55%) |", summary)
    expect_in("| Minimum free disk | 87 MiB |", summary)


def test_reporting_without_a_start_is_not_a_failure(tmp_path: Path) -> None:
    """A lost sampler leaves a gap in the evidence, not a broken job."""
    environment = sampler_environment(tmp_path)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("no samples recorded", reported.stdout + reported.stderr)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in(
        "No samples were recorded; 0 complete, 0 incomplete sample(s).", summary
    )


def _drop_disk_line(tmp_path: Path) -> None:
    """Leave the fake df with its header and no filesystem line."""
    (tmp_path / "df-readings").write_text("", encoding="utf-8")


def _drop_memavailable(tmp_path: Path) -> None:
    """Leave MemTotal without the MemAvailable line the sampler needs."""
    (tmp_path / "meminfo").write_text("MemTotal: 1000000 kB\n", encoding="utf-8")


def _invalidate_memavailable(tmp_path: Path) -> None:
    """Give MemAvailable a value that is not a number."""
    (tmp_path / "meminfo").write_text(
        "MemTotal: 1000000 kB\nMemAvailable: invalid kB\n", encoding="utf-8"
    )


def _drop_all_readings(tmp_path: Path) -> None:
    """Make both the memory and the disk reading unusable."""
    _drop_memavailable(tmp_path)
    _drop_disk_line(tmp_path)


@pytest.mark.parametrize(
    "corrupt",
    (
        pytest.param(_drop_disk_line, id="disk"),
        pytest.param(_drop_memavailable, id="memory"),
        pytest.param(_invalidate_memavailable, id="invalid-memory"),
    ),
)
def test_a_malformed_reading_keeps_the_stored_peak(
    tmp_path: Path,
    corrupt: typ.Callable[[Path], None],
    start_sampler: typ.Callable[..., dict[str, str]],
) -> None:
    """A malformed reading must not discard the measurement already taken.

    The report says the final sample failed and still prints the peaks from
    the last good sample, so a full disk or an old kernel leaves a gap in the
    log rather than a missing or failing summary.
    """
    environment = start_sampler()
    corrupt(tmp_path)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("the final sample failed", reported.stderr)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | 292 MiB of 976 MiB (30%) |", summary)
    expect_in("| Peak disk used | 78 MiB of 195 MiB (40%) |", summary)


def test_a_non_numeric_memory_value_is_not_a_sample(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """`MemAvailable: invalid` must not read as all memory in use.

    awk converts a non-numeric field to zero, so without an explicit digit
    check this would report a 100% peak from a reading that carries no
    measurement at all.
    """
    environment = start_sampler(corrupt=_invalidate_memavailable)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | unavailable |", summary)
    expect_in("| Complete samples | 0 |", summary)
    # The report's own gap cannot be persisted while the directory
    # is read-only, so the count is correctly a lower bound.
    expect_match(
        r"\| Incomplete samples( \(lower bound\))? \| [1-9][0-9]* \|",
        summary,
    )


def test_every_failed_sample_is_reported_in_the_summary(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A run that collected nothing must say so in the summary, not only the log."""
    environment = start_sampler(corrupt=_drop_all_readings)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("No samples were recorded", summary)
    expect_match(r"[1-9][0-9]* incomplete", summary)


def test_a_state_write_failure_is_an_incomplete_sample(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A reading that cannot be persisted is a gap, not a measurement."""
    environment = start_sampler()
    state = tmp_path / "state" / "contract-job"
    state.chmod(0o500)
    try:
        if not write_is_denied(state):
            pytest.skip(
                "the test process can write a 0500 directory; "
                "CAP_DAC_OVERRIDE is in effect"
            )
        write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000)
        reported = run_action("report", environment)
    finally:
        state.chmod(0o700)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("the final sample failed", reported.stderr)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | 292 MiB of 976 MiB (30%) |", summary)
    # The report's own gap cannot be persisted while the directory is
    # read-only, so the count is correctly a lower bound.
    expect_match(
        r"\| Incomplete samples( \(lower bound\))? \| [1-9][0-9]* \|",
        summary,
    )


def test_a_pending_gap_is_flushed_when_the_loop_stops(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A gap kept in the loop's memory is persisted when the loop stops."""
    marker = tmp_path / "gap-recorded"
    environment = start_sampler(interval="0.1", gap_marker=str(marker))
    state = tmp_path / "state" / "contract-job"
    state.chmod(0o500)
    try:
        if not write_is_denied(state):
            pytest.skip(
                "the test process can write a 0500 directory; "
                "CAP_DAC_OVERRIDE is in effect"
            )
        # Wait until the background loop has actually recorded a failed
        # sample; the marker lives outside the unwritable job directory.
        assert wait_for_value(marker, ""), "no background sample was recorded"
    finally:
        state.chmod(0o700)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_match(r"\| Incomplete samples \| [1-9][0-9]* \|", summary)


def test_an_untrusted_state_root_is_refused(tmp_path: Path) -> None:
    """A symlinked state root is refused rather than written through."""
    real = tmp_path / "real-state"
    real.mkdir()
    link = tmp_path / "state-link"
    link.symlink_to(real, target_is_directory=True)
    environment = sampler_environment(tmp_path)
    environment["SAMPLER_STATE_ROOT"] = str(link)

    started = run_action("start", environment)
    reported = run_action("report", environment)

    assert started.returncode == 0, started.stdout + started.stderr
    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("untrusted state", started.stderr + reported.stderr)
    assert not any(real.iterdir()), "nothing may be written under a symlinked root"
    expect_in(
        "No measurement", (tmp_path / "summary.md").read_text(encoding="utf-8")
    )


def test_a_lower_bound_is_reported_when_the_state_root_is_unwritable(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """An unwritable root loses the loop's transfer, so say it is a lower bound."""
    environment = start_sampler(interval="0.1")
    root = tmp_path / "state"
    state = root / "contract-job"
    state.chmod(0o500)
    root.chmod(0o500)
    try:
        if not (write_is_denied(state) and write_is_denied(root)):
            pytest.skip(
                "the test process can write a 0500 directory; "
                "CAP_DAC_OVERRIDE is in effect"
            )
        time.sleep(1.0)
        reported = run_action("report", environment)
    finally:
        root.chmod(0o700)
        state.chmod(0o700)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_match(r"\| Incomplete samples \(lower bound\) \| [1-9][0-9]* \|", summary)

    # A repeated report has no pid file to prove the transfer was missing;
    # the persisted qualification must keep the count a lower bound.
    (tmp_path / "summary.md").write_text("", encoding="utf-8")
    repeated = run_action("report", environment)
    assert repeated.returncode == 0, repeated.stdout + repeated.stderr
    repeated_summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_match(r"\| Incomplete samples \(lower bound\) \|", repeated_summary)


def test_a_consumed_transfer_is_not_counted_twice(tmp_path: Path) -> None:
    """A transfer that cannot be removed must be merged only once."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    root = tmp_path / "state"
    state = root / "contract-job"
    state.mkdir(parents=True)
    state.chmod(0o700)
    root.chmod(0o700)
    (state / "peak-memory-kib").write_text("300000\n", encoding="utf-8")
    (state / "peak-disk-used-kib").write_text("80000\n", encoding="utf-8")
    (state / "disk-total-kib").write_text("200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0\n", encoding="utf-8")
    (state / "complete-samples").write_text("0\n", encoding="utf-8")
    (root / "incomplete-pending-contract-job").write_text("2\n", encoding="utf-8")
    root.chmod(0o500)
    try:
        if not write_is_denied(root):
            pytest.skip(
                "the test process can write a 0500 directory; "
                "CAP_DAC_OVERRIDE is in effect"
            )
        first = run_action("report", environment)
        assert (root / "incomplete-pending-contract-job").exists(), (
            "the first report was meant to leave the transfer unremoved"
        )
        first_summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
        (tmp_path / "summary.md").write_text("", encoding="utf-8")
        second = run_action("report", environment)
        second_summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    finally:
        root.chmod(0o700)

    assert first.returncode == 0, first.stdout + first.stderr
    assert second.returncode == 0, second.stdout + second.stderr
    expect_in("| Incomplete samples | 2 |", first_summary)
    expect_in("| Incomplete samples | 2 |", second_summary)


def test_a_broken_state_directory_does_not_fail_the_step(tmp_path: Path) -> None:
    """A sampler that cannot start is missing evidence, not a job failure."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    environment = sampler_environment(tmp_path)
    environment["SAMPLER_STATE_ROOT"] = str(blocker / "state")

    started = run_action("start", environment)
    reported = run_action("report", environment)

    assert started.returncode == 0, started.stdout + started.stderr
    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("cannot create state directory", started.stderr)
    expect_in("refusing to report from an untrusted state", reported.stderr)
    expect_in(
        "No measurement", (tmp_path / "summary.md").read_text(encoding="utf-8")
    )