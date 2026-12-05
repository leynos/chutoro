"""Contract-test the CI resource sampler and the jobs that carry it.

Right-sizing a runner needs the peak memory the job reached and the low-water
disk mark, and neither appears in the job's ordinary output. ``build-test`` and
``coverage-upload`` therefore bracket their work with
``scripts/ci-resource-sampler.sh``, which samples every fifteen seconds and
reports even when the job fails. The benchmark jobs deliberately do not carry
it: the sampler wakes on a timer, and a job whose output is a timing must not
take that interference.

The second half of this module drives the real script against controlled
readings, because a summary that reports an idle run because it collected
nothing would satisfy every wiring assertion while answering no question.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import time
from pathlib import Path

import pytest
from workflow_support import job, jobs, load_workflow, run_script, steps

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci-resource-sampler.sh"
START_STEP = "Start the resource sampler"
REPORT_STEP = "Report resource peaks"
SAMPLED_JOBS = (
    ("ci.yml", "build-test"),
    ("coverage-main.yml", "coverage-upload"),
)
BENCHMARK_WORKFLOW = "benchmark-regressions.yml"
CHECKOUT = "actions/checkout@"


def _step_index(definition: dict[str, object], name: str) -> int:
    """Return the index of the step named ``name``.

    Raises
    ------
    AssertionError
        If the job declares no such step, which is the failure the contract
        is there to report by name.
    """
    for index, step in enumerate(steps(definition)):
        if step.get("name") == name:
            return index
    message = f"no step named {name!r}"
    raise AssertionError(message)


def _checkout_index(definition: dict[str, object]) -> int:
    """Return the index of the job's checkout step."""
    for index, step in enumerate(steps(definition)):
        if str(step.get("uses", "")).startswith(CHECKOUT):
            return index
    message = "the job has no checkout step"
    raise AssertionError(message)


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_sampler_starts_right_after_checkout(
    workflow_name: str, job_name: str
) -> None:
    """Measure from the first work the job does, not from the middle of it.

    The script lives in the repository, so the checkout has to precede it.
    Starting immediately afterwards keeps setup, lint and the build inside the
    measurement, which is what a shape decision has to account for.
    """
    definition = job(workflow_name, job_name)
    start_at = _step_index(definition, START_STEP)
    checkout_at = _checkout_index(definition)
    assert start_at == checkout_at + 1, (
        f"{workflow_name}:{job_name} must start the sampler immediately after "
        f"checkout; found checkout={checkout_at}, start={start_at}"
    )
    script = run_script(steps(definition)[start_at])
    assert "scripts/ci-resource-sampler.sh start" in script, (
        f"{workflow_name}:{job_name} has a {START_STEP!r} step that does not "
        "run the repository sampler, so it measures nothing"
    )


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_sampler_runs_every_fifteen_seconds(
    workflow_name: str, job_name: str
) -> None:
    """A coarser interval can miss the spike a resize decision depends on."""
    definition = job(workflow_name, job_name)
    start = steps(definition)[_step_index(definition, START_STEP)]
    environment = start.get("env")
    assert isinstance(environment, dict), (
        f"{workflow_name}:{job_name} must state the sampler interval"
    )
    assert environment.get("SAMPLER_INTERVAL_SECONDS") == "15", (
        f"{workflow_name}:{job_name} must sample every fifteen seconds"
    )


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_report_is_last_and_runs_after_a_failure(
    workflow_name: str, job_name: str
) -> None:
    """The peak must cover the whole job, including the step that killed it.

    A success-only report loses the measurement in exactly the case that would
    explain the failure, and a report placed before the cache save leaves the
    save itself unsampled.
    """
    definition = job(workflow_name, job_name)
    definition_steps = steps(definition)
    report_at = _step_index(definition, REPORT_STEP)
    assert report_at == len(definition_steps) - 1, (
        f"{workflow_name}:{job_name} must report the peaks last; found "
        f"{len(definition_steps) - 1 - report_at} step(s) after the report"
    )
    assert report_at > _step_index(definition, START_STEP), (
        f"{workflow_name}:{job_name} reports the sampler before starting it"
    )
    report = definition_steps[report_at]
    assert "always()" in str(report.get("if", "")), (
        f"{workflow_name}:{job_name} reports only on success, which discards "
        "the figure that would explain a resource failure"
    )
    assert "scripts/ci-resource-sampler.sh report" in run_script(report), (
        f"{workflow_name}:{job_name} must report through the repository sampler"
    )


def test_benchmark_jobs_do_not_carry_the_sampler() -> None:
    """A sampler that wakes on a timer has no place in a timing."""
    for job_name, definition in jobs(load_workflow(BENCHMARK_WORKFLOW)).items():
        for step in steps(definition):
            assert "ci-resource-sampler" not in run_script(step), (
                f"{BENCHMARK_WORKFLOW}:{job_name} carries the resource "
                "sampler, whose periodic wake would disturb the measurement"
            )


def test_the_sampler_script_is_executable() -> None:
    """A step that invokes the script directly needs the execute bit."""
    assert SCRIPT.is_file(), f"{SCRIPT} must exist"
    assert os.access(SCRIPT, os.X_OK), f"{SCRIPT} must be executable"


def _write_meminfo(path: Path, *, total_kib: int, available_kib: int) -> None:
    """Write a controlled ``/proc/meminfo`` for the sampler to read."""
    path.write_text(
        f"MemTotal:       {total_kib} kB\n"
        f"MemAvailable:   {available_kib} kB\n",
        encoding="utf-8",
    )


def _write_disk_reading(path: Path, *, free_kib: int, total_kib: int = 200_000) -> None:
    """Record one filesystem line for the fake ``df`` to print."""
    path.write_text(
        f"/dev/fake {total_kib} {total_kib - free_kib} {free_kib} 50% /\n",
        encoding="utf-8",
    )


def _write_fake_df(command: Path, readings: Path) -> None:
    """Write a ``df`` stand-in that reports the line currently in ``readings``.

    The sampler parses the available-blocks column, so the stand-in emits the
    header and one filesystem line that ``df -Pk`` would produce.
    """
    command.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'\n"
        f"cat {shlex.quote(str(readings))}\n",
        encoding="utf-8",
    )
    command.chmod(0o755)


def _sampler_environment(tmp_path: Path) -> dict[str, str]:
    """Return an environment that isolates one sampler run under ``tmp_path``."""
    environment = os.environ.copy()
    environment.update(
        {
            "SAMPLER_STATE_ROOT": str(tmp_path / "state"),
            "SAMPLER_MEMINFO": str(tmp_path / "meminfo"),
            "SAMPLER_DF": str(tmp_path / "df"),
            "SAMPLER_INTERVAL_SECONDS": "3600",
            "SAMPLER_STOP_TIMEOUT_SECONDS": "3",
            "GITHUB_JOB": "contract-job",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "RUNNER_TEMP": str(tmp_path),
        }
    )
    return environment


def _prepare(
    tmp_path: Path, *, total_kib: int, used_kib: int, free_kib: int
) -> dict[str, str]:
    """Write controlled readings and return the environment that reads them."""
    _write_meminfo(
        tmp_path / "meminfo",
        total_kib=total_kib,
        available_kib=total_kib - used_kib,
    )
    _write_disk_reading(tmp_path / "df-readings", free_kib=free_kib)
    _write_fake_df(tmp_path / "df", tmp_path / "df-readings")
    return _sampler_environment(tmp_path)


def _run(
    action: str, environment: dict[str, str], *, timeout: float = 30
) -> subprocess.CompletedProcess[str]:
    """Run one sampler action and return its completed process."""
    return subprocess.run(
        [str(SCRIPT), action],
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _is_alive(pid: int) -> bool:
    """Report whether a process id still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until_gone(pid: int, *, timeout: float = 5) -> bool:
    """Wait for a process to disappear, reporting whether it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_alive(pid):
            return True
        time.sleep(0.1)
    return not _is_alive(pid)


def _wait_for_value(path: Path, expected: str, *, timeout: float = 10) -> bool:
    """Wait for a state file to hold ``expected``, reporting whether it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text(encoding="utf-8").strip() == expected:
            return True
        time.sleep(0.05)
    return False


def test_peaks_and_percentage_match_controlled_readings(tmp_path: Path) -> None:
    """The summary reports the worst reading and its share of total memory.

    The two readings move in opposite directions after the first sample, so a
    report that merely echoed the final state would show a lower peak and a
    higher low-water mark than the run actually reached.
    """
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = _run("start", environment)
    assert started.returncode == 0, started.stderr

    _write_meminfo(
        tmp_path / "meminfo", total_kib=1_000_000, available_kib=750_000
    )
    _write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

    reported = _run("report", environment)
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
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=100_000, free_kib=150_000
    )
    started = _run("start", environment)
    assert started.returncode == 0, started.stderr
    pid = int(
        (tmp_path / "state" / "contract-job" / "sampler.pid")
        .read_text(encoding="utf-8")
        .strip()
    )
    os.kill(pid, signal.SIGTERM)
    assert _wait_until_gone(pid), "the loop did not stop before the final sample"
    _write_meminfo(
        tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000
    )
    _write_disk_reading(tmp_path / "df-readings", free_kib=90_000)

    reported = _run("report", environment)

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
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=100_000, free_kib=150_000
    )
    environment["SAMPLER_INTERVAL_SECONDS"] = "0.1"
    started = _run("start", environment)
    assert started.returncode == 0, started.stderr
    state = tmp_path / "state" / "contract-job"
    try:
        _write_meminfo(
            tmp_path / "meminfo", total_kib=1_000_000, available_kib=600_000
        )
        _write_disk_reading(tmp_path / "df-readings", free_kib=90_000)
        assert _wait_for_value(state / "peak-memory-kib", "400000"), (
            "the background loop never recorded the higher memory reading"
        )
        assert _wait_for_value(state / "min-free-kib", "90000"), (
            "the background loop never recorded the lower free-disk reading"
        )
        _write_meminfo(
            tmp_path / "meminfo", total_kib=1_000_000, available_kib=900_000
        )
        _write_disk_reading(tmp_path / "df-readings", free_kib=150_000)

        reported = _run("report", environment)
        assert reported.returncode == 0, reported.stderr
    finally:
        _run("report", environment)

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 390 MiB of 976 MiB (40%) |" in summary
    assert "| Peak disk used | 107 MiB of 195 MiB (55%) |" in summary
    assert "| Minimum free disk | 87 MiB |" in summary


def test_reporting_without_a_start_is_not_a_failure(tmp_path: Path) -> None:
    """A lost sampler leaves a gap in the evidence, not a broken job."""
    environment = _sampler_environment(tmp_path)

    reported = _run("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "no samples recorded" in reported.stdout
    assert not (tmp_path / "summary.md").exists(), (
        "a report with no samples must not claim a measurement"
    )


def test_a_malformed_disk_reading_keeps_the_stored_peak(tmp_path: Path) -> None:
    """An unreadable df must not discard the measurement already taken."""
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = _run("start", environment)
    assert started.returncode == 0, started.stderr
    (tmp_path / "df-readings").write_text("", encoding="utf-8")

    reported = _run("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "the final sample failed" in reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary


def test_a_malformed_memory_reading_does_not_fail_the_step(
    tmp_path: Path,
) -> None:
    """A kernel without MemAvailable reports what it knows and stops there."""
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    started = _run("start", environment)
    assert started.returncode == 0, started.stderr
    (tmp_path / "meminfo").write_text("MemTotal: 1000000 kB\n", encoding="utf-8")

    reported = _run("report", environment)

    assert reported.returncode == 0, reported.stderr
    assert "the final sample failed" in reported.stderr
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| Peak memory used | 292 MiB of 976 MiB (30%) |" in summary
    assert "| Peak disk used | 78 MiB of 195 MiB (40%) |" in summary


def test_a_broken_state_directory_does_not_fail_the_step(tmp_path: Path) -> None:
    """A sampler that cannot start is missing evidence, not a job failure."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    environment = _sampler_environment(tmp_path)
    environment["SAMPLER_STATE_ROOT"] = str(blocker / "state")

    started = _run("start", environment)
    reported = _run("report", environment)

    assert started.returncode == 0, started.stderr
    assert reported.returncode == 0, reported.stderr
    assert "no samples recorded" in reported.stdout


def test_reporting_does_not_mask_a_failed_job(tmp_path: Path) -> None:
    """The report follows a failing step and must leave its status alone."""
    environment = _prepare(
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
    environment = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )

    started = _run("start", environment, timeout=10)
    assert started.returncode == 0, started.stderr

    pid_file = tmp_path / "state" / "contract-job" / "sampler.pid"
    pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _is_alive(pid), "the sampler must survive the step that started it"
    try:
        reported = _run("report", environment)
        assert reported.returncode == 0, reported.stderr
    finally:
        _run("report", environment)

    assert _wait_until_gone(pid), "the report must stop the sampler it started"
    assert not pid_file.exists()


def test_one_jobs_report_does_not_stop_another_jobs_sampler(
    tmp_path: Path,
) -> None:
    """State and cleanup are per job, even under a shared runner root."""
    first = _prepare(
        tmp_path, total_kib=1_000_000, used_kib=300_000, free_kib=120_000
    )
    second = dict(first)
    second["GITHUB_JOB"] = "other-job"
    second["GITHUB_STEP_SUMMARY"] = str(tmp_path / "summary-other.md")

    first_started = _run("start", first)
    second_started = _run("start", second)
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
        reported = _run("report", first)
        assert reported.returncode == 0, reported.stderr
        assert _wait_until_gone(first_pid)
        assert _is_alive(second_pid), (
            "reporting one job stopped another job's sampler"
        )
    finally:
        _run("report", second)

    assert _wait_until_gone(second_pid)