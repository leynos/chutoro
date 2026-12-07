"""Drive the CI resource sampler's process lifecycle in child processes.

Detachment, the per-job stop pipe and cleanup are properties a description
cannot establish, so these cases start the real script and the real processes
it controls. The controlled-reading reductions are in
``resource_sampler_script_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import typing as typ
from pathlib import Path

import pytest
from resource_sampler_support import (
    SCRIPT,
    expect_in,
    is_alive,
    prepare,
    run_action,
    wait_for_value,
    wait_until_gone,
    write_is_denied,
)


def _pid(state: Path) -> int:
    """Return the pid the state directory records for its sampler."""
    return int((state / "sampler.pid").read_text(encoding="utf-8").strip())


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
        f"the report must not turn a failed job into a passing one: "
        f"{completed.stdout}{completed.stderr}"
    )
    expect_in("report_status=0", completed.stdout + completed.stderr)
    expect_in("peak memory used", completed.stdout + completed.stderr)


def test_report_stops_its_own_sampler_through_the_job_pipe(
    tmp_path: Path, start_sampler: typ.Callable[..., dict[str, str]]
) -> None:
    """The sampler outlives its step, and the stop is a pipe write, not a signal."""
    environment = start_sampler()
    state = tmp_path / "state" / "contract-job"
    pid = _pid(state)
    assert is_alive(pid), "the sampler must survive the step that started it"

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    assert wait_until_gone(pid), "the report must stop the sampler it started"
    assert (state / "sampler.stopped").exists(), (
        "the loop must record its clean shutdown"
    )
    assert not (state / "sampler.pid").exists(), (
        "the report must remove the pid file it stopped"
    )


def test_the_report_leaves_an_unrelated_process_alone(tmp_path: Path) -> None:
    """A stale pid file must never cause a signal to reach another process.

    The stop path writes to the job's pipe and only probes the pid for
    liveness, so a replaced pid cannot be signalled even though the file still
    names it.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    environment["SAMPLER_STOP_TIMEOUT_SECONDS"] = "1"
    state = _seed_state(tmp_path)
    victim = subprocess.Popen(["sleep", "30"])
    try:
        (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
        reported = run_action("report", environment)

        assert reported.returncode == 0, reported.stdout + reported.stderr
        assert victim.poll() is None, "the report signalled an unrelated process"
    finally:
        victim.terminate()
        victim.wait(timeout=10)


@pytest.mark.parametrize("interval", ("0", "15s"))
def test_start_rejects_an_invalid_interval(tmp_path: Path, interval: str) -> None:
    """A wait the loop cannot perform would spin it and never read the stop pipe.

    Zero makes the stop-pipe wait return immediately; a suffix such as ``15s``
    makes the wait fail at once, which spins the loop in the same way.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    environment["SAMPLER_INTERVAL_SECONDS"] = interval

    started = run_action("start", environment)

    assert started.returncode == 0, started.stdout + started.stderr
    expect_in("the interval must be a positive number of seconds", started.stderr)
    state = tmp_path / "state" / "contract-job"
    assert not (state / "sampler.pid").exists(), "no loop may be started"


def test_start_refuses_an_undeletable_previous_transfer(tmp_path: Path) -> None:
    """Resetting the counts while an old transfer survives merges it into the new run."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    state.chmod(0o700)
    state.parent.chmod(0o700)
    (state.parent / "incomplete-pending-contract-job").write_text(
        "2\n", encoding="utf-8"
    )
    state.parent.chmod(0o500)
    try:
        if not write_is_denied(state.parent):
            pytest.skip(
                "the test process can write a 0500 directory; "
                "CAP_DAC_OVERRIDE is in effect"
            )
        started = run_action("start", environment)
    finally:
        state.parent.chmod(0o700)

    assert started.returncode == 0, started.stdout + started.stderr
    expect_in("cannot clear the previous measurement", started.stderr)
    assert not (state / "sampler.pid").exists(), "no loop may be started"


def _seed_state(tmp_path: Path) -> Path:
    """Write the state files a completed start would leave behind."""
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    state.chmod(0o700)
    state.parent.chmod(0o700)
    (state / "peak-memory-kib").write_text("300000\n", encoding="utf-8")
    (state / "peak-disk").write_text("80000 200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0\n", encoding="utf-8")
    (state / "complete-samples").write_text("0\n", encoding="utf-8")
    return state


def test_a_transfer_already_merged_is_not_counted_twice(tmp_path: Path) -> None:
    """A crash between merging and removing the transfer must not double count.

    The merge record names the transfer it includes, so the report that finds
    the transfer still present adds nothing.
    """
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    state = _seed_state(tmp_path)
    (state / "incomplete-samples").write_text("2 2\n", encoding="utf-8")
    (state.parent / "incomplete-pending-contract-job").write_text(
        "2\n", encoding="utf-8"
    )

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stdout + reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    expect_in("| Incomplete samples | 2 |", summary)


def test_one_jobs_report_does_not_stop_another_jobs_sampler(
    tmp_path: Path,
) -> None:
    """State, pipe and cleanup are per job, even under a shared runner root."""
    first = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    second = dict(first)
    second["GITHUB_JOB"] = "other-job"
    second["GITHUB_STEP_SUMMARY"] = str(tmp_path / "summary-other.md")

    first_started = run_action("start", first)
    assert first_started.returncode == 0, first_started.stdout + first_started.stderr
    try:
        second_started = run_action("start", second)
        assert second_started.returncode == 0, (
            second_started.stdout + second_started.stderr
        )
        first_pid = _pid(tmp_path / "state" / "contract-job")
        second_pid = _pid(tmp_path / "state" / "other-job")
        assert first_pid != second_pid, "each job must record its own sampler pid"
        reported = run_action("report", first)
        assert reported.returncode == 0, reported.stdout + reported.stderr
        assert wait_until_gone(first_pid), "reporting job A must stop job A's sampler"
        assert is_alive(second_pid), (
            "reporting one job stopped another job's sampler"
        )
    finally:
        # Report both even when the second start or an inspection failed; a
        # repeated report is harmless. The first report must still run if the
        # second one raises.
        try:
            run_action("report", second)
        finally:
            run_action("report", first)

    assert wait_until_gone(second_pid), (
        "the second job's sampler must stop when its report runs"
    )
