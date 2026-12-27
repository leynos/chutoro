"""Contract-test the instruction-count benchmark gate and its pinned tools.

The counted tier is the benchmark gate's pass or fail signal (ADR 0022). These
tests pin the workflow job that runs it, the versions of the tools it
installs, and the installer's refusal to install an unverified archive.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import typing as typ
from pathlib import Path

import pytest
from workflow_support import ROOT, job, steps

WORKFLOW = "benchmark-regressions.yml"
COUNTS_JOB = "benchmark-instruction-counts"
INSTALLER = ROOT / "scripts" / "install-gungraun-runner.sh"


def _runner_version() -> str:
    """Return the pinned gungraun-runner version."""
    return (ROOT / "tools/gungraun-runner/VERSION").read_text("utf-8").strip()


def _script(name: str) -> str:
    """Return one step's shell script."""
    matching = [
        step
        for step in steps(job(WORKFLOW, COUNTS_JOB))
        if step.get("name") == name
    ]
    assert len(matching) == 1, name
    return matching[0]["run"]


def test_the_counted_gate_runs_when_the_policy_compares() -> None:
    """The gate follows the same policy as the comparison it replaces."""
    definition = job(WORKFLOW, COUNTS_JOB)

    assert "should_compare == 'true'" in definition["if"], definition["if"]
    assert definition["runs-on"] == "ubuntu-24.04", "the Valgrind pin names it"
    assert COUNTS_JOB in job(WORKFLOW, "report-failure")["needs"]


def test_the_tools_are_installed_at_their_pins_before_counting() -> None:
    """Neither tool may float or be fetched once counting has started."""
    names = [step.get("name", "") for step in steps(job(WORKFLOW, COUNTS_JOB))]
    install = "Install the pinned Valgrind and gungraun-runner"

    assert names.index(install) < names.index("Count the reference commit")
    script = _script(install)
    assert "valgrind=$(cat tools/valgrind/VERSION)" in script
    assert "scripts/install-gungraun-runner.sh" in script


def test_the_runner_pin_matches_the_locked_library() -> None:
    """Gungraun refuses to run with a runner of another version."""
    lock = (ROOT / "Cargo.lock").read_text("utf-8")
    version = _runner_version()

    assert f'name = "gungraun"\nversion = "{version}"\n' in lock
    sums = (ROOT / "tools/gungraun-runner/SHA256SUMS").read_text("utf-8")
    assert f"gungraun-runner-v{version}-x86_64-unknown-linux-gnu.tar.gz" in sums


@pytest.mark.parametrize(
    ("step", "flag"),
    [
        ("Count the reference commit", "--save-baseline=ci_reference"),
        ("Count the current commit", "--baseline=ci_reference"),
        ("Count the current commit", "--save-summary=json"),
        ("Judge the instruction counts", "instruction-tolerances.toml"),
    ],
)
def test_the_counted_steps_pass_their_arguments(step: str, flag: str) -> None:
    """The comparison and judgement must read the same evidence."""
    assert flag in _script(step)


def test_only_a_counted_regression_fails_as_performance() -> None:
    """Exit 1 is a regression; other failures are lane defects."""
    script = _script("Judge the instruction counts")

    assert "::error::performance regression" in script
    assert "lane defect, not a performance regression" in script


def _run_installer(
    tmp_path: Path, path_prefix: Path
) -> subprocess.CompletedProcess[str]:
    """Run the installer with stand-ins first on ``PATH``."""
    environment = {
        **os.environ,
        "PATH": f"{path_prefix}{os.pathsep}{os.environ['PATH']}",
        "GUNGRAUN_INSTALL_PREFIX": str(tmp_path / "prefix"),
    }
    return subprocess.run(
        ["bash", str(INSTALLER)],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def _stand_in(directory: Path, name: str, body: str) -> None:
    """Write an executable stand-in named ``name``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n", "utf-8")
    path.chmod(0o755)


@pytest.fixture
def linux_x86_64(tmp_path: Path) -> typ.Iterator[Path]:
    """Return a stand-in directory reporting a supported host."""
    directory = tmp_path / "bin"
    _stand_in(directory, "uname", '[ "$1" = -s ] && echo Linux || echo x86_64')
    yield directory
    shutil.rmtree(directory, ignore_errors=True)


def test_a_current_runner_is_not_downloaded_again(
    tmp_path: Path, linux_x86_64: Path
) -> None:
    """A warm prefix must not reach the network."""
    _stand_in(linux_x86_64, "curl", "exit 99")
    _stand_in(
        tmp_path / "prefix" / "bin",
        "gungraun-runner",
        f"echo gungraun-runner {_runner_version()}",
    )

    completed = _run_installer(tmp_path, linux_x86_64)

    assert completed.returncode == 0, completed.stderr
    assert "already installed" in completed.stdout


def test_an_archive_that_misses_its_pin_is_not_installed(
    tmp_path: Path, linux_x86_64: Path
) -> None:
    """A tampered download must leave the prefix empty."""
    _stand_in(
        linux_x86_64,
        "curl",
        'while [ "$1" != -o ]; do shift; done; echo tampered >"$2"',
    )

    completed = _run_installer(tmp_path, linux_x86_64)

    assert completed.returncode != 0
    assert "SHA-256 mismatch" in completed.stderr
    assert not (tmp_path / "prefix" / "bin" / "gungraun-runner").exists()
