"""Drive the CI resource sampler against controlled readings.

The wiring contract proves the two build lanes start and report the sampler;
this module proves the sampler answers the question they carry it for. Every
reading comes from a controlled ``/proc/meminfo`` and a fake ``df``, so a peak
and its percentage are arithmetic on known values rather than whatever the
test host happened to be doing. The lifecycle cases run the real script in
child processes, because detachment and targeted cleanup are the properties a
description cannot establish.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
from pathlib import Path

from resource_sampler_support import (
    SCRIPT,
    is_alive,
    prepare,
    run_action,
    sampler_environment,
    wait_for_value,
    wait_until_gone,
    write_disk_reading,
    write_meminfo,
)


def test_peaks_and_percentage_match_controlled_readings(tmp_path: Path) -> None:
    """The summary reports the worst reading and its share of capacity.

    The two readings move in opposite directions after the first sample, so a
    report that merely echoed the final state would show a lower peak and a
    higher low-water mark than the run actually reached.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = run_action("start", environment)
    assert started.returncode == 0, started.stderr

    write_meminfo(tmp_path / "meminfo", total_kib=1_000_000, available_kib=750_000)
    write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

    reported = run_action("report", environment)
    assert reported.returncode == 0, reported.stderr
    assert "peak memory used 292 MiB of 976 MiB (30%)" in reported.stdout
    assert "peak disk used 78 MiB of 195 MiB (40%)" in reported.stdout
    assert "minimum free disk 117 MiB" in reported.stdout

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "### Resource sampler (contract-job)" in summary
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary
    assert "| Minimum free disk | 117 MiB |" in summary


def test_the_report_takes_a_final_reading(tmp_path: Path) -> None:
    """A job that ends between intervals still records its last state.

    The loop is stopped before the readings worsen, so only the report's own
    final sample can have produced the figures the summary carries.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=100_000, free_kib=150_000
    )
    started = run_action("start", environment)
    assert started.returncode == 0, started.stderr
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

    assert reported.returncode == 0, reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 390 MiB of 976 MiB (40%) |" in summary
    assert "| Peak disk used | 107 MiB of 195 MiB (55%) |" in summary
    assert "| Minimum free disk | 87 MiB |" in summary


def test_the_background_loop_records_intermediate_extrema(tmp_path: Path) -> None:
    """A loop that never samples cannot pass this test.

    Every other runtime test uses a long interval, so the foreground readings
    make them pass whether or not the background loop ever wakes. Here the
    loop is given a short interval, driven past the starting readings, and
    then the starting readings are restored before the report. Only the loop
    can have recorded the extrema the report must retain.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=100_000, free_kib=150_000
    )
    environment["SAMPLER_INTERVAL_SECONDS"] = "0.1"
    started = run_action("start", environment)
    assert started.returncode == 0, started.stderr
    state = tmp_path / "state" / "contract-job"
    try:
        write_meminfo(
            tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000
        )
        write_disk_reading(tmp_path / "df-readings", free_kib=90_000)
        assert wait_for_value(state / "peak-memory-kib", "400000"), (
            "the background loop never recorded the higher memory reading"
        )
        assert wait_for_value(state / "min-free-kib", "90000"), (
            "the background loop never recorded the lower free-disk reading"
        )
        write_meminfo(
            tmp_path / "meminfo", total_kib=1_000_000, available_kib=900_000
        )
        write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

        reported = run_action("report", environment)
        assert reported.returncode == 0, reported.stderr
    finally:
        run_action("report", environment)

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 390 MiB of 976 MiB (40%) |" in summary
    assert "| Peak disk used | 107 MiB of 195 MiB (55%) |" in summary
    assert "| Minimum free disk | 87 MiB |" in summary


def test_reporting_without_a_start_is_not_a_failure(tmp_path: Path) -> None:
    """A lost sampler leaves a gap in the evidence, not a broken job."""
    environment = sampler_environment(tmp_path)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "no samples recorded" in reported.stdout
    assert not (tmp_path / "summary.md").exists(), (
        "a report with no samples must not claim a measurement"
    )


def test_a_malformed_disk_reading_keeps_the_stored_peak(tmp_path: Path) -> None:
    """An unreadable df must not discard the measurement already taken."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = run_action("start", environment)
    assert started.returncode == 0, started.stderr
    (tmp_path / "df-readings").write_text("", encoding="utf-8")

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "the final sample failed" in reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary


def test_a_malformed_memory_reading_does_not_fail_the_step(
    tmp_path: Path,
) -> None:
    """A kernel without MemAvailable reports what it knows and stops there."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = run_action("start", environment)
    assert started.returncode == 0, started.stderr
    (tmp_path / "meminfo").write_text("MemTotal: 1000000 kB\n", encoding="utf-8")

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "the final sample failed" in reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary


def test_a_broken_state_directory_does_not_fail_the_step(tmp_path: Path) -> None:
    """A sampler that cannot start is missing evidence, not a job failure."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    environment = sampler_environment(tmp_path)
    environment["SAMPLER_STATE_ROOT"] = str(blocker / "state")

    started = run_action("start", environment)
    reported = run_action("report", environment)

    assert started.returncode == 0, started.stderr
    assert reported.returncode == 0, reported.stderr
    assert "no samples recorded" in reported.stdout


def test_reporting_does_not_mask_a_failed_job(tmp_path: Path) -> None:
    """The report follows a failing step and must leave its status alone."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    command = (
        f"{shlex.quote(str(SCRIPT))} start; "
        "(exit 7); job_status=$?; "
        f"{shlex.quote(str(SCRIPT))} report; report_status=$?; "
        "printf 'report_status=%s\\n' \"$report_status\"; "
        "exit \"$job_status\""
    )

    completed = subprocess.run(
        ["bash", "-c", command],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert completed.returncode == 7, (
        "the report must not turn a failed job into a passing one"
    )
    assert "report_status=0" in completed.stdout, completed.stderr
    assert "peak memory used" in completed.stdout


def test_start_leaves_a_live_sampler_that_report_stops(tmp_path: Path) -> None:
    """The sampler outlives its step, and the report targets only that process."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )

    started = run_action("start", environment, timeout=10)
    assert started.returncode == 0, started.stderr

    pid_file = tmp_path / "state" / "contract-job" / "sampler.pid"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert is_alive(pid), "the sampler must survive the step that started it"
    try:
        reported = run_action("report", environment)
        assert reported.returncode == 0, reported.stderr
    finally:
        run_action("report", environment)

    assert wait_until_gone(pid), "the report must stop the sampler it started"
    assert not pid_file.exists()


def test_one_jobs_report_does_not_stop_another_jobs_sampler(
    tmp_path: Path,
) -> None:
    """State and cleanup are per job, even under a shared runner root."""
    first = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    second = dict(first)
    second["GITHUB_JOB"] = "other-job"
    second["GITHUB_STEP_SUMMARY"] = str(tmp_path / "summary-other.md")

    first_started = run_action("start", first)
    second_started = run_action("start", second)
    assert first_started.returncode == 0, first_started.stderr
    assert second_started.returncode == 0, second_started.stderr

    first_pid = int(
        (tmp_path / "state" / "contract-job" / "sampler.pid")
        .read_text(encoding="utf-8")
        .strip()
    )
    second_pid = int(
        (tmp_path / "state" / "other-job" / "sampler.pid")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert first_pid != second_pid
    try:
        reported = run_action("report", first)
        assert reported.returncode == 0, reported.stderr
        assert wait_until_gone(first_pid)
        assert is_alive(second_pid), (
            "reporting one job stopped another job's sampler"
        )
    finally:
        run_action("report", second)

    assert wait_until_gone(second_pid)