"""Helpers shared by the resource-sampler contract and behaviour tests.

The wiring contract reads the workflows; the behaviour contract drives the
real script against controlled readings. Both need the same script path, step
names, and fixture readers, so those live here rather than being restated.

Re-use policy: import no module here; request the helpers by name.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
from pathlib import Path

import pytest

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
# Upper bounds on how long a wait may last, not on how fast the sampler must be.
# Each wait returns as soon as its condition holds, so a generous bound costs
# nothing on a quiet machine and keeps a busy one from failing a correct run.
ACTION_TIMEOUT_SECONDS = 90
EXIT_TIMEOUT_SECONDS = 30


def write_meminfo(path: Path, *, total_kib: int, available_kib: int) -> None:
    """Write a controlled ``/proc/meminfo`` for the sampler to read."""
    path.write_text(
        f"MemTotal:       {total_kib} kB\n"
        f"MemAvailable:   {available_kib} kB\n",
        encoding="utf-8",
    )


def write_disk_reading(
    path: Path, *, free_kib: int, total_kib: int = 200_000
) -> None:
    """Record one filesystem line for the fake ``df`` to print."""
    path.write_text(
        f"/dev/fake {total_kib} {total_kib - free_kib} {free_kib} 50% /\n",
        encoding="utf-8",
    )


def write_fake_df(command: Path, readings: Path) -> None:
    """Write a ``df`` stand-in that reports the line currently in ``readings``.

    The sampler parses the capacity, used and available columns, so the
    stand-in emits the header and one filesystem line that ``df -Pk`` would
    produce. It also records its arguments, so a contract can prove the
    sampler asked about the workspace volume rather than whatever directory
    the step happened to start in.
    """
    arguments = f"{readings}.args"
    # Write through a temporary file and rename: the foreground sample and the
    # loop's first sample both invoke this stand-in, and a plain redirect
    # would let a reader catch the truncation between them.
    command.write_text(
        "#!/usr/bin/env bash\n"
        f"args={shlex.quote(arguments)}\n"
        "printf '%s\\n' \"$*\" > \"$args.tmp.$$\"\n"
        "mv -f \"$args.tmp.$$\" \"$args\"\n"
        "printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'\n"
        f"cat {shlex.quote(str(readings))}\n",
        encoding="utf-8",
    )
    command.chmod(0o755)


def sampler_environment(tmp_path: Path) -> dict[str, str]:
    """Return an environment that isolates one sampler run under ``tmp_path``."""
    environment = os.environ.copy()
    environment.update(
        {
            "SAMPLER_STATE_ROOT": str(tmp_path / "state"),
            "SAMPLER_MEMINFO": str(tmp_path / "meminfo"),
            "SAMPLER_DF": str(tmp_path / "df"),
            "SAMPLER_INTERVAL_SECONDS": "3600",
            # The script's own default. A case that expects the stop to time out
            # sets a shorter wait itself.
            "SAMPLER_STOP_TIMEOUT_SECONDS": "15",
            "GITHUB_JOB": "contract-job",
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "GITHUB_WORKSPACE": str(tmp_path),
            "RUNNER_TEMP": str(tmp_path),
        }
    )
    return environment


def prepare(
    tmp_path: Path, *, total_kib: int, used_kib: int, free_kib: int
) -> dict[str, str]:
    """Write controlled readings and return the environment that reads them."""
    write_meminfo(
        tmp_path / "meminfo",
        total_kib=total_kib,
        available_kib=total_kib - used_kib,
    )
    write_disk_reading(tmp_path / "df-readings", free_kib=free_kib)
    write_fake_df(tmp_path / "df", tmp_path / "df-readings")
    return sampler_environment(tmp_path)


def run_action(
    action: str, environment: dict[str, str], *, timeout: float = ACTION_TIMEOUT_SECONDS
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


def is_alive(pid: int) -> bool:
    """Report whether a process id still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until_gone(pid: int, *, timeout: float = EXIT_TIMEOUT_SECONDS) -> bool:
    """Wait for a process to disappear, reporting whether it did."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_alive(pid):
            return True
        time.sleep(0.1)
    return not is_alive(pid)


def wait_for_value(
    path: Path, expected: str, *, timeout: float = 10, field: int | None = None
) -> bool:
    """Wait for a state file to hold ``expected``, reporting whether it did.

    ``field`` selects a zero-based whitespace-separated field of the file's
    content, for records that carry more than one value. The default
    compares the whole stripped content.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            fields = content.split()
            actual = (
                content.strip()
                if field is None
                else (fields[field] if field < len(fields) else "")
            )
            if actual == expected:
                return True
        time.sleep(0.05)
    return False


def write_is_denied(directory: Path) -> bool:
    """Report whether a file inside ``directory`` cannot be written.

    A ``chmod`` does not deny a process holding ``CAP_DAC_OVERRIDE``, so a
    permission test must confirm the denial it intends to exercise rather
    than assume the mode alone is enough.
    """
    probe = directory / ".write-probe"
    try:
        probe.write_text("probe", encoding="utf-8")
    except OSError:
        return True
    probe.unlink(missing_ok=True)
    return False


def require_write_denied(directory: Path) -> None:
    """Skip the case unless ``directory`` genuinely denies writes.

    ``CAP_DAC_OVERRIDE`` defeats the ``chmod`` a permission case relies on, so
    every such case probes the denial it intends to exercise and skips with a
    named reason rather than assuming the mode alone is enough.
    """
    if not write_is_denied(directory):
        pytest.skip(
            "the test process can write a 0500 directory; "
            "CAP_DAC_OVERRIDE is in effect"
        )


def seed_state(tmp_path: Path) -> Path:
    """Write the state files a completed start would leave behind."""
    state = tmp_path / "state" / "contract-job"
    state.mkdir(parents=True)
    state.chmod(0o700)
    state.parent.chmod(0o700)
    (state / "peak-memory-kib").write_text("300000 1000000\n", encoding="utf-8")
    (state / "peak-disk").write_text("80000 200000\n", encoding="utf-8")
    (state / "min-free-kib").write_text("120000\n", encoding="utf-8")
    (state / "incomplete-samples").write_text("0 0\n", encoding="utf-8")
    (state / "complete-samples").write_text("0\n", encoding="utf-8")
    return state


def expect_in(needle: str, text: str) -> None:
    """Assert that ``needle`` occurs in ``text``, showing ``text`` on failure."""
    assert needle in text, f"expected {needle!r} in the observed output:\n{text}"


def expect_match(pattern: str, text: str) -> None:
    """Assert that ``pattern`` matches ``text``, showing ``text`` on failure."""
    assert re.search(pattern, text), (
        f"expected a match for {pattern!r} in the observed output:\n{text}"
    )


def start_stand_in_loop(state: Path) -> subprocess.Popen[bytes]:
    """Start a process that answers the sampler's stop request, and only that.

    It writes the stopped marker after a message arrives on the job's pipe. If
    none does, its read times out and it exits with an error and no marker, so
    a report that never asks the loop to stop cannot look like one that did.
    The caller must kill and reap the process.

    Parameters
    ----------
    state
        The job's state directory, which receives the pipe and the marker.

    Returns
    -------
    subprocess.Popen[bytes]
        The running process. It exits with zero after a completed handshake.
    """
    stop_pipe = state / "sampler.stop"
    os.mkfifo(stop_pipe)
    stopped = state / "sampler.stopped"
    command = (
        f"exec 3<> {shlex.quote(str(stop_pipe))}; "
        f"read -r -t {ACTION_TIMEOUT_SECONDS} _ <&3 && "
        f": > {shlex.quote(str(stopped))}"
    )
    return subprocess.Popen(["bash", "-c", command])
