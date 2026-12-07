"""Drive the CI resource sampler's healthy readings against controlled inputs.

The wiring contract proves the two build lanes start and report the sampler;
this module proves the healthy reading path answers the question they carry
it for. Every reading comes from a controlled ``/proc/meminfo`` and a fake
``df``, so a peak and its percentage are arithmetic on known values. Failure
and recovery cases live in ``resource_sampler_failure_test``; the process
lifecycle lives in ``resource_sampler_lifecycle_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import typing as typ
from pathlib import Path

from resource_sampler_support import (
    expect_in,
    prepare,
    run_action,
    sampler_environment,
    wait_for_value,
    wait_until_gone,
    write_disk_reading,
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
    state = tmp_path / "state" / "contract-job"
    pid = int((state / "sampler.pid").read_text(encoding="utf-8").strip())
    # Stop the loop through its own pipe; the loop ignores signals. Open the
    # pipe non-blocking, so a loop that has already died fails the test at
    # once instead of waiting forever for a reader that will never come.
    descriptor = os.open(state / "sampler.stop", os.O_WRONLY | os.O_NONBLOCK)
    try:
        os.write(descriptor, b"stop\n")
    finally:
        os.close(descriptor)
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
    assert wait_for_value(state / "peak-memory-kib", "400000", field=0), (
        "the background loop never recorded the higher memory reading"
    )
    assert wait_for_value(state / "peak-memory-kib", "1000000", field=1), (
        "the loop did not record the capacity with the peak"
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


def test_the_recorded_capacity_survives_a_lost_meminfo(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The peak's percentage does not depend on reading meminfo again.

    The capacity is stored with the peak, so a report that cannot read
    /proc/meminfo still prints a share rather than degrading the row to
    "total unavailable".
    """
    environment = start_sampler()
    (tmp_path / "meminfo").write_text(
        "MemTotal: unavailable kB\n", encoding="utf-8"
    )

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("the final sample failed", reported.stderr)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | 292 MiB of 976 MiB (30%) |", summary)


def test_a_persisted_disk_peak_is_reported_without_a_memory_peak(
    tmp_path: Path,
) -> None:
    """A disk peak alone is a measurement, not an empty run.

    The free-space write can fail after the disk pair lands, and the memory
    reading can fail in the same run; the report must print the disk peak
    rather than declaring that nothing was recorded.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    state.chmod(0o700)
    state.parent.chmod(0o700)
    (state / "peak-memory-kib").write_text("0 0\n", encoding="utf-8")
    (state / "peak-disk").write_text("80000 200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text(f"{1 << 60}\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("1 0\n", encoding="utf-8")
    # Fail the report's own final sample, so only the seeded record remains.
    (tmp_path / "meminfo").write_text("MemTotal: unavailable kB\n", encoding="utf-8")
    (tmp_path / "df-readings").write_text("", encoding="utf-8")

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Peak memory used | unavailable |", summary)
    expect_in("| Peak disk used | 78 MiB of 195 MiB (40%) |", summary)
    expect_in("| Minimum free disk | unavailable |", summary)
    assert "No samples were recorded" not in summary


def test_reporting_without_a_start_is_not_a_failure(tmp_path: Path) -> None:
    """A lost sampler leaves a gap in the evidence, not a broken job."""
    environment = sampler_environment(tmp_path)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    expect_in("no samples recorded", reported.stdout + reported.stderr)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("No samples were recorded; 0 complete", summary)
