"""Drive the CI resource sampler's process lifecycle in child processes.

Detachment, identity and cleanup are properties a description cannot
establish, so these cases start the real script and the real processes it
signals. The controlled-reading reductions are in
``resource_sampler_script_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import shlex
import subprocess
import threading
import typing as typ
from pathlib import Path

from resource_sampler_support import (
    SCRIPT,
    expect_in,
    is_alive,
    prepare,
    run_action,
    wait_for_value,
    wait_until_gone,
)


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
    expect_in("report_status=0", completed.stdout + completed.stderr)
    expect_in("peak memory used", completed.stdout + completed.stderr)


def test_start_leaves_a_live_sampler_that_report_stops(tmp_path: Path) -> None:
    """The sampler outlives its step, and the report targets only that process."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )

    started = run_action("start", environment, timeout=10)
    assert started.returncode == 0, started.stdout + started.stderr
    try:
        pid_file = tmp_path / "state" / "contract-job" / "sampler.pid"
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert is_alive(pid), "the sampler must survive the step that started it"
        reported = run_action("report", environment)
        assert reported.returncode == 0, reported.stdout + reported.stderr
    finally:
        run_action("report", environment)

    assert wait_until_gone(pid), "the report must stop the sampler it started"
    assert not pid_file.exists(), "the report must remove the pid file it stopped"


def _process_start_ticks(pid: int) -> str:
    """Return the start-time field from ``/proc/<pid>/stat``."""
    stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    return stat[stat.rfind(") ") + 2 :].split()[19]


def _fake_stat(pid: int, start_ticks: str) -> str:
    """Return a ``/proc/<pid>/stat`` line with the given start time.

    After the ``pid (comm) `` prefix, the start time is the twentieth field.
    """
    fields = ["S"] + ["0"] * 18 + [start_ticks]
    return f"{pid} (fake) " + " ".join(fields) + "\n"


def _seed_state(tmp_path: Path) -> Path:
    """Write the state files a completed start would leave behind."""
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    (state / "peak-memory-kib").write_text("300000\n", encoding="utf-8")
    (state / "peak-disk-used-kib").write_text("80000\n", encoding="utf-8")
    (state / "disk-total-kib").write_text("200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0\n", encoding="utf-8")
    return state


def test_the_report_kills_a_sampler_that_ignores_term(tmp_path: Path) -> None:
    """A sampler that ignores SIGTERM must not outlive the stop timeout."""
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    environment["SAMPLER_STOP_TIMEOUT_SECONDS"] = "1"
    state = _seed_state(tmp_path)
    ready = tmp_path / "term-trap-ready"
    command = (
        "trap '' TERM; "
        f": > {shlex.quote(str(ready))}; "
        "while :; do sleep 1; done"
    )
    victim = subprocess.Popen(["bash", "-c", command])
    try:
        assert wait_for_value(ready, ""), "the TERM trap was not installed"
        (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
        (state / "sampler-start-ticks").write_text(
            f"{_process_start_ticks(victim.pid)}\n", encoding="utf-8"
        )

        reported = run_action("report", environment)

        assert reported.returncode == 0, reported.stdout + reported.stderr
        victim.wait(timeout=10)
        assert victim.poll() is not None, "the ignored SIGTERM was never escalated"
        expect_in("did not exit; killing", reported.stderr)
    finally:
        victim.kill()
        victim.wait(timeout=10)


def test_the_report_does_not_escalate_after_the_pid_is_reused(
    tmp_path: Path, monkeypatch
) -> None:
    """A pid reused during the stop wait must not be killed with SIGKILL."""
    # The report reads a SAMPLER_ variable from the process's own environment,
    # so the fake tree is exported to this process, which run_action inherits.
    monkeypatch.setenv("SAMPLER_PROC_ROOT", str(tmp_path / "proc"))
    environment = prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    environment["SAMPLER_STOP_TIMEOUT_SECONDS"] = "3"
    fake_proc = tmp_path / "proc"
    environment["SAMPLER_PROC_ROOT"] = str(fake_proc)
    state = _seed_state(tmp_path)
    ready = tmp_path / "reuse-ready"
    term_seen = tmp_path / "reuse-term-seen"
    command = (
        f"trap ' : > {shlex.quote(str(term_seen))}' TERM; "
        f": > {shlex.quote(str(ready))}; "
        "while :; do sleep 1; done"
    )
    victim = subprocess.Popen(["bash", "-c", command])
    try:
        assert wait_for_value(ready, ""), "the TERM trap was not installed"
        real_ticks = _process_start_ticks(victim.pid)
        (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
        (state / "sampler-start-ticks").write_text(
            f"{real_ticks}\n", encoding="utf-8"
        )
        pid_dir = fake_proc / str(victim.pid)
        pid_dir.mkdir(parents=True)
        stat_path = pid_dir / "stat"
        stat_path.write_text(_fake_stat(victim.pid, real_ticks), encoding="utf-8")

        replaced: dict[str, bool] = {"done": False}

        def replace_identity() -> None:
            """Make the fake process look different once TERM has arrived."""
            if wait_for_value(term_seen, ""):
                stat_path.write_text(
                    _fake_stat(victim.pid, str(int(real_ticks) + 1)),
                    encoding="utf-8",
                )
                replaced["done"] = True

        thread = threading.Thread(target=replace_identity)
        thread.start()
        try:
            reported = run_action("report", environment)
        finally:
            thread.join(timeout=10)

        assert replaced["done"], "the victim never received the first TERM"
        assert reported.returncode == 0, reported.stdout + reported.stderr
        expect_in("no longer belongs to the sampler", reported.stderr)
        assert victim.poll() is None, "the report killed a reused pid"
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
    state = _seed_state(tmp_path)
    victim = subprocess.Popen(["sleep", "60"])
    try:
        (state / "sampler.pid").write_text(f"{victim.pid}\n", encoding="utf-8")
        (state / "sampler-start-ticks").write_text("0\n", encoding="utf-8")
        reported = run_action("report", environment)

        assert reported.returncode == 0, reported.stdout + reported.stderr
        expect_in("not the sampler this job started", reported.stderr)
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
    assert first_started.returncode == 0, first_started.stdout + first_started.stderr
    try:
        second_started = run_action("start", second)
        assert second_started.returncode == 0, (
            second_started.stdout + second_started.stderr
        )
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
        assert first_pid != second_pid, "each job must record its own sampler pid"
        reported = run_action("report", first)
        assert reported.returncode == 0, reported.stdout + reported.stderr
        assert wait_until_gone(first_pid), "reporting job A must stop job A's sampler"
        assert is_alive(second_pid), (
            "reporting one job stopped another job's sampler"
        )
    finally:
        # Report both even when the second start or an inspection failed; a
        # repeated report is harmless.
        run_action("report", second)
        run_action("report", first)

    assert wait_until_gone(second_pid), (
        "the second job's sampler must stop when its report runs"
    )