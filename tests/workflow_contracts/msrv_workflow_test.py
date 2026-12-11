"""Contract-test the MSRV workflow's triggers, permissions and command.

The MSRV job is the only place the stable floor is exercised, because every
other job runs the pinned nightly. These cases hold the properties that keep
the check running when it should (every pull request and push to main, weekly,
and on demand), keep it unprivileged, and keep it calling the one script that
owns the check.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ
from pathlib import Path

import yaml

WORKFLOW_PATH: typ.Final[Path] = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "msrv.yml"
)


def _workflow() -> dict[str, typ.Any]:
    """Parse the workflow; YAML 1.1 reads the ``on`` key as the boolean True."""
    document = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    document["on"] = document.pop(True, document.get("on"))
    return document


def _job() -> dict[str, typ.Any]:
    """Return the single MSRV job."""
    jobs = _workflow()["jobs"]
    assert list(jobs) == ["msrv"], "the workflow must hold exactly the msrv job"
    return jobs["msrv"]


def test_the_workflow_runs_on_every_trigger_that_can_raise_the_floor() -> None:
    """Pull requests, pushes to main, the weekly schedule and manual runs."""
    triggers = _workflow()["on"]
    assert set(triggers) == {"pull_request", "push", "schedule", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    assert len(triggers["schedule"]) == 1
    assert triggers["schedule"][0]["cron"].split()[-1] == "1", "weekly, on Mondays"


def test_only_pull_request_runs_are_cancelled_by_a_newer_push() -> None:
    """Scheduled and pushed runs fall back to their own run id and are kept."""
    concurrency = _workflow()["concurrency"]
    assert "github.run_id" in concurrency["group"]
    assert "github.event.pull_request.number" in concurrency["group"]
    assert "github.event_name == 'pull_request'" in str(
        concurrency["cancel-in-progress"]
    )


def test_the_token_has_no_scopes_except_read_on_the_job() -> None:
    """The workflow defaults to no permissions and the job asks for read only."""
    assert _workflow()["permissions"] == {}
    assert _job()["permissions"] == {"contents": "read"}


def test_the_checkout_does_not_persist_credentials() -> None:
    """Nothing in the job pushes, so the token stays out of the clone."""
    checkout = next(
        step for step in _job()["steps"] if "actions/checkout" in step.get("uses", "")
    )
    assert checkout["with"]["persist-credentials"] is False


def test_the_job_is_bounded_and_delegates_to_the_make_target() -> None:
    """A 45-minute ceiling, and one step that runs ``make test-msrv``."""
    job = _job()
    assert job["timeout-minutes"] == 45
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert commands == ["make test-msrv"]
