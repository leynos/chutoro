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
import re
import shlex
import signal
import subprocess
import typing as typ
from pathlib import Path

import pytest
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
    assert reported.returncode == 0, reported.stderr
    assert "peak memory used 292 MiB of 976 MiB (30%)" in reported.stdout
    assert "peak disk used 78 MiB of 195 MiB (40%)" in reported.stdout
    assert "minimum free disk 117 MiB" in reported.stdout

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "### Resource sampler (contract-job)" in summary
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary
    assert "| Minimum free disk | 117 MiB |" in summary


def test_the_disk_reading_names_the_workspace_volume(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The reading is the workspace volume, not the caller's directory."""
    start_sampler()

    arguments = (tmp_path / "df-readings.args").read_text(encoding="utf-8").strip()

    assert arguments == f"-Pk {tmp_path}"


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

    assert reported.returncode == 0, reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 390 MiB of 976 MiB (40%) |" in summary
    assert "| Peak disk used | 107 MiB of 195 MiB (55%) |" in summary
    assert "| Minimum free disk | 87 MiB |" in summary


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
    assert reported.returncode == 0, reported.stderr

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
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No samples were recorded; 0 incomplete sample(s)." in summary, (
        "a report with no samples must say so in the summary, not only the log"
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

    assert reported.returncode == 0, reported.stderr
    assert "the final sample failed" in reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary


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

    assert reported.returncode == 0, reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | unavailable |" in summary
    assert re.search(r"\| Incomplete samples \| [1-9][0-9]* \|", summary)


def test_every_failed_sample_is_reported_in_the_summary(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """A run that collected nothing must say so in the summary, not only the log."""
    environment = start_sampler(corrupt=_drop_all_readings)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No samples were recorded" in summary
    assert re.search(r"[1-9][0-9]* incomplete", summary)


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
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "No samples were recorded" in summary


def test_reporting_does_not_mask_a_failed_job(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The report follows a failing step and must leave its status alone."""
    environment = start_sampler()
    command = (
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


def _process_start_ticks(pid: int) -> str:
    """Return the start-time field from ``/proc/<pid>/stat``."""
    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    return stat[stat.rfind(") ") + 2 :].split()[19]


def test_the_report_kills_a_sampler_that_ignores_term(tmp_path: Path) -> None:
    """A sampler that ignores SIGTERM must not outlive the stop timeout."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    environment["SAMPLER_STOP_TIMEOUT_SECONDS"] = "1"
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    (state / "peak-memory-kib").write_text("300000\n", encoding="utf-8")
    (state / "peak-disk-used-kib").write_text("80000\n", encoding="utf-8")
    (state / "disk-total-kib").write_text("200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0\n", encoding="utf-8")
    victim = subprocess.Popen(
        ["bash", "-c", "trap '' TERM; while :; do sleep 1; done"]
    )
    try:
        (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
        (state / "sampler-start-ticks").write_text(
            f"{_process_start_ticks(victim.pid)}\n", encoding="utf-8"
        )

        reported = run_action("report", environment)

        assert reported.returncode == 0, reported.stderr
        victim.wait(timeout=10)
        assert victim.poll() is not None, "the ignored SIGTERM was never escalated"
        assert "did not exit; killing" in reported.stderr
    finally:
        victim.kill()
        victim.wait(timeout=10)


def test_the_report_leaves_an_unrelated_process_alone(tmp_path: Path) -> None:
    """A pid reused after the sampler exited must not be signalled.

    The report trusts the pid only after checking the process start time it
    recorded at start. A mismatched identity is a stale file, not a sampler,
    and killing it would hit whatever now owns the pid.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    (state / "peak-memory-kib").write_text("300000\n", encoding="utf-8")
    (state / "peak-disk-used-kib").write_text("80000\n", encoding="utf-8")
    (state / "disk-total-kib").write_text("200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0\n", encoding="utf-8")
    victim = subprocess.Popen(["sleep", "60"])
    (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
    (state / "sampler-start-ticks").write_text("0\n", encoding="utf-8")
    try:
        reported = run_action("report", environment)

        assert reported.returncode == 0, reported.stderr
        assert "not the sampler this job started" in reported.stderr
        assert victim.poll() is None, "the report signalled an unrelated process"
    finally:
        victim.terminate()
        victim.wait(timeout=10)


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