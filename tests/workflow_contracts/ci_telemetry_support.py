"""Shared vocabulary for the runner-placement telemetry contracts.

The inventory, lane, collector, and script contracts all read the same file
and use the same small helpers. Keeping them here is what stops the modules
from disagreeing about which artefact name or record line is expected.

Re-use policy: import no test module here; the contract modules import this
one. It is a support module, not a fixture collection.
"""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
import typing as typ
from pathlib import Path

from workflow_support import ROOT, run_script, steps, uses_reference

INVENTORY_PATH = ROOT / "tools" / "ci-telemetry" / "lanes.toml"
SCRIPT_PATH = ROOT / "scripts" / "ci-telemetry.sh"
EXTRACT_PATH = ROOT / "scripts" / "ci-telemetry-extract.py"
SELECT_RUNS_SCRIPT_PATH = ROOT / "scripts" / "ci-telemetry-select-runs.sh"
COLLECT_SCRIPT_PATH = ROOT / "scripts" / "ci-telemetry-collect.sh"
PUBLISH_SCRIPT_PATH = ROOT / "scripts" / "ci-telemetry-publish.sh"
COLLECTOR_SCRIPT_PATHS = (
    SELECT_RUNS_SCRIPT_PATH,
    COLLECT_SCRIPT_PATH,
    PUBLISH_SCRIPT_PATH,
)
COLLECTOR_NAME = "ci-telemetry.yml"
COLLECTOR_PATH = ROOT / ".github" / "workflows" / COLLECTOR_NAME
MAKEFILE_PATH = ROOT / "Makefile"

#: The stable record line, bounded by the same character set as the script.
RECORD_LINE = re.compile(r"^[a-z][a-z0-9_-]*=[A-Za-z0-9._-]{1,64}$")

#: The inventory, parsed once for parametrization.
INVENTORY = tomllib.loads(INVENTORY_PATH.read_text(encoding="utf-8"))

#: Every (workflow file, job) coordinate the inventory declares.
LANE_COORDINATES = tuple(
    sorted(
        (workflow["file"], lane_definition["job"])
        for workflow in INVENTORY["workflow"]
        for lane_definition in workflow["lane"]
    )
)


def workflows() -> dict[str, dict[str, typ.Any]]:
    """Return the inventory workflows keyed by file name."""
    return {workflow["file"]: workflow for workflow in INVENTORY["workflow"]}


def lane(workflow_file: str, job_name: str) -> dict[str, typ.Any]:
    """Return one inventory lane."""
    for lane_definition in workflows()[workflow_file]["lane"]:
        if lane_definition["job"] == job_name:
            return lane_definition
    raise AssertionError(f"{workflow_file}:{job_name} is missing from the inventory")


def normalised(condition: object) -> str | None:
    """Return a step condition with the expression wrapper removed."""
    if not isinstance(condition, str):
        return None
    return condition.strip().removeprefix("${{").removesuffix("}}").strip()


def telemetry_steps(definition: dict[str, typ.Any]) -> list[dict[str, typ.Any]]:
    """Return the steps that invoke the lane telemetry script."""
    return [
        step
        for step in steps(definition)
        if "scripts/ci-telemetry.sh" in run_script(step)
    ]


def telemetry_upload(definition: dict[str, typ.Any]) -> dict[str, typ.Any]:
    """Return the unique telemetry artefact upload step."""
    found = [
        step
        for step in steps(definition)
        if uses_reference(step).startswith("actions/upload-artifact@")
        and "telemetry" in str(step.get("name", "")).lower()
    ]
    assert len(found) == 1, f"expected one telemetry upload, found {len(found)}"
    return found[0]


def run_finalize(
    tmp_path: Path, **environment: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run the lane finalizer with a controlled environment."""
    values = {
        "PATH": os.environ.get("PATH", ""),
        "RUNNER_TEMP": str(tmp_path),
        "TELEMETRY_WORKFLOW": "ci.yml",
        "TELEMETRY_JOB": "build-test",
        "TELEMETRY_EVENT_NAME": "pull_request",
        "TELEMETRY_PR_FORK": "false",
        "TELEMETRY_PR_AUTHOR": "someone",
        "TELEMETRY_RUNNER_ENVIRONMENT": "self-hosted",
        "TELEMETRY_RUN_ID": "7",
        "TELEMETRY_RUN_ATTEMPT": "1",
        "TELEMETRY_CACHE_KIND": "none",
    }
    values.update(environment)
    completed = subprocess.run(
        ["bash", str(SCRIPT_PATH), "finalize"],
        cwd=ROOT,
        env=values,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed, tmp_path / "ci-telemetry" / "record.kv"