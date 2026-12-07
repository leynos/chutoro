"""Execute the benchmark baseline workflow's scripts against stub tools.

The structure tests in ``benchmark_baseline_compare_test`` inspect the
workflow text. These tests run the same stage scripts with ``bash -e -o
pipefail`` against a stub Cargo and a controlled evidence tree, so a script
change that ignores a failed log write or misreads its own verdict fails here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
import shutil
import subprocess
import typing as typ

import pytest
from workflow_support import job, steps

WORKFLOW = "benchmark-regressions.yml"
COMPARE_JOB = "benchmark-baseline-compare"


def _steps() -> list[dict[str, typ.Any]]:
    """Return the comparison job's steps."""
    return steps(job(WORKFLOW, COMPARE_JOB))


# --- Executing the workflow paths -------------------------------------------


def _step_run(name: str) -> str:
    """Return one workflow step's shell script."""
    matching = [step for step in _steps() if step.get("name") == name]
    assert len(matching) == 1, name
    return matching[0]["run"]


def _render_step(script: str) -> str:
    """Resolve the GitHub expressions these steps use."""
    values = {
        "matrix.bench": "hnsw",
        "steps.reference.outputs.reason": "shallow",
        "steps.reference.outputs.has_reference": "true",
    }

    def substitute(match: re.Match[str]) -> str:
        """Resolve one GitHub expression to its test value."""
        return values.get(match.group(1).strip(), "")

    rendered = re.sub(r"\$\{\{\s*(.*?)\s*\}\}", substitute, script)
    assert "${{" not in rendered, rendered
    return rendered


def _verdict_text(
    outcome: str,
    *,
    stage: str = "classify",
    failed_stage: str | None = None,
) -> str:
    """Return a pretty verdict document the workflow can read."""
    return json.dumps(
        {
            "schema_version": 1,
            "bench": "hnsw",
            "outcome": outcome,
            "stage": stage,
            "failed_stage": failed_stage,
            "reason": "test fixture",
            "reference_revision": None,
            "current_revision": None,
            "threshold": 0.05,
            "comparable_count": 0,
            "cases": [],
            "diagnostics": [],
        },
        indent=2,
    )


@dataclass
class StepRun:
    """Options for executing one workflow step script."""

    cargo_exit: int = 0
    cargo_body: str = ""
    log_path: str | None = None
    verdict: str | None = None
    with_cargo: bool = True
    stage: str = "test"


#: Tools the step scripts may invoke, deliberately excluding `cargo`.
#:
#: The harness gives the scripts a PATH built only from these symlinks, so a
#: test that asks for no stub Cargo cannot accidentally resolve a host Cargo.
STEP_TOOLS = (
    "awk",
    "bash",
    "basename",
    "cat",
    "chmod",
    "cp",
    "cut",
    "date",
    "dirname",
    "env",
    "expr",
    "grep",
    "head",
    "jq",
    "mkdir",
    "mktemp",
    "paste",
    "python3",
    "rm",
    "sed",
    "sh",
    "sort",
    "tail",
    "tee",
    "touch",
    "tr",
    "wc",
)


def _tools_directory(tmp_path: Path) -> Path:
    """Return a directory of symlinks to the tools the scripts use."""
    directory = tmp_path / "tools"
    directory.mkdir()
    for tool in STEP_TOOLS:
        source = shutil.which(tool)
        assert source is not None, f"the host must provide {tool}"
        (directory / tool).symlink_to(source)
    return directory


def _run_step(
    name: str,
    tmp_path: Path,
    options: StepRun,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    """Execute one workflow step with a stub Cargo and a controlled tree."""
    cargo_exit = options.cargo_exit
    cargo_body = options.cargo_body
    log_path = options.log_path
    verdict = options.verdict
    with_cargo = options.with_cargo
    stage = options.stage
    evidence = tmp_path / "bench-evidence" / "hnsw"
    evidence.mkdir(parents=True)
    (evidence / "current-stage").write_text(stage, encoding="utf-8")
    if verdict is not None:
        (evidence / "verdict.json").write_text(verdict, encoding="utf-8")
    if log_path is not None:
        # A directory where tee expects a file makes the log write fail.
        (evidence / log_path).mkdir()
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    tools = _tools_directory(tmp_path)
    if with_cargo:
        cargo = bin_directory / "cargo"
        cargo.write_text(
            f"#!/bin/sh\n{cargo_body}\nexit {cargo_exit}\n",
            encoding="utf-8",
        )
        cargo.chmod(0o755)
        path = f"{bin_directory}:{tools}"
    else:
        path = str(tools)
    github_output = tmp_path / "github-output"
    github_output.write_text("", encoding="utf-8")
    summary = tmp_path / "github-summary"
    summary.write_text("", encoding="utf-8")
    environment = {
        "PATH": path,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(github_output),
        "GITHUB_STEP_SUMMARY": str(summary),
        "CHUTORO_BASELINE_THRESHOLD": "0.05",
        "EVIDENCE": str(evidence),
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _render_step(_step_run(name))],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, evidence, github_output


@dataclass
class EvidencePath:
    """One workflow path and the stub behaviour it needs."""

    step_name: str
    log_name: str
    cargo_exit: int
    verdict: str | None


EVIDENCE_PATHS = [
    EvidencePath("Stage reference baselines", "preflight.log", 0, None),
    EvidencePath(
        "Warn when no reference commit exists",
        "classify.log",
        4,
        _verdict_text("no_reference"),
    ),
    EvidencePath(
        "Classify benchmark comparison",
        "classify.log",
        0,
        _verdict_text("pass"),
    ),
]


@pytest.mark.parametrize("case", EVIDENCE_PATHS)
def test_a_failed_log_writer_fails_the_actual_step(
    case: EvidencePath,
    tmp_path: Path,
) -> None:
    """A successful helper with an unwritable log fails the real script."""
    result, evidence, output = _run_step(
        case.step_name,
        tmp_path,
        StepRun(
            cargo_exit=case.cargo_exit,
            log_path=case.log_name,
            verdict=case.verdict,
        ),
    )

    assert result.returncode == 2, result.stderr
    assert not (evidence / "classified").exists(), case.step_name
    if case.step_name.startswith("Stage"):
        assert "status=0" not in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("case", EVIDENCE_PATHS)
def test_a_successful_log_writer_completes_the_actual_step(
    case: EvidencePath,
    tmp_path: Path,
) -> None:
    """The same scripts succeed and preserve their verdict when tee works."""
    result, evidence, output = _run_step(
        case.step_name,
        tmp_path,
        StepRun(cargo_exit=case.cargo_exit, verdict=case.verdict),
    )

    assert result.returncode == 0, result.stderr
    if case.step_name.startswith("Stage"):
        assert "status=0" in output.read_text(encoding="utf-8")
    else:
        assert (evidence / "classified").exists(), case.step_name


@pytest.mark.parametrize(("with_cargo", "cargo_exit"), [(False, 0), (True, 1)])
def test_the_failure_handler_records_a_setup_failure(
    with_cargo: bool,
    cargo_exit: int,
    tmp_path: Path,
) -> None:
    """A stale verdict must be replaced even when the helper cannot run."""
    stale = _verdict_text(
        "incompatible",
        failed_stage="classify",
    )
    result, evidence, _ = _run_step(
        "Record the failed stage in the verdict",
        tmp_path,
        StepRun(
            cargo_exit=cargo_exit,
            verdict=stale,
            with_cargo=with_cargo,
            stage="setup",
        ),
    )

    assert result.returncode == 1, result.stderr
    final = json.loads((evidence / "verdict.json").read_text(encoding="utf-8"))
    assert final["outcome"] == "incomplete", final
    assert final["stage"] == "classify", final
    assert final["failed_stage"] == "setup", final


def test_the_failure_handler_accepts_only_its_fresh_verdict(tmp_path: Path) -> None:
    """A fresh failure verdict is copied; no duplicate fallback is appended."""
    fresh = _verdict_text("incomplete", failed_stage="setup")
    cargo_body = (
        """cat > "$EVIDENCE/failure-verdict.json" <<'JSON'
"""
        + fresh
        + """
JSON"""
    )
    stale = _verdict_text("incompatible", failed_stage="classify")
    result, evidence, _ = _run_step(
        "Record the failed stage in the verdict",
        tmp_path,
        StepRun(
            cargo_exit=2,
            cargo_body=cargo_body,
            verdict=stale,
            stage="setup",
        ),
    )

    assert result.returncode == 1, result.stderr
    final = json.loads((evidence / "verdict.json").read_text(encoding="utf-8"))
    assert final == json.loads(fresh), final
    assert final["diagnostics"] == [], final
