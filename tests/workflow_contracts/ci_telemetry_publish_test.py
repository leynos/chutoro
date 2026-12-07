"""Execute the telemetry publisher against a controlled published branch.

The publisher merges recovered lanes, recomputes health, prunes expired
records, and copies the newest health summary to ``latest.json``. These tests
run the real shell program with a temporary ``PATH`` holding ``gh`` and
``git`` stubs and a fake ``ci_telemetry`` binary, so a merge, prune, or
selection regression fails here rather than against the live telemetry
branch.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from ci_telemetry_behaviour_support import (
    Sandbox,
    _prepare_collected,
    _publish,
    _publish_existing_branch,
    _records,
    _stored_record,
    _write_branch_fixture,
    build_sandbox,
)


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    """Create a stub PATH, a collector binary, and the script outputs."""
    return build_sandbox(tmp_path)


def test_publish_merges_recovered_lanes(sandbox: Sandbox) -> None:
    """A recovered lane is merged into the stored file and health is rebuilt."""
    fixture = _write_branch_fixture(sandbox, {"runs/42/1.jsonl": _records(
        ("ci.yml", "build-test", "-", "-", "completed-with-record"),
        ("ci.yml", "verus-proofs", "-", "-", "completed-with-record"))})
    _prepare_collected(sandbox, ["42\t1\ttrue"])
    (sandbox.collected / "runs/42").mkdir()
    (sandbox.collected / "runs/42/1.jsonl").write_text(_records(
        ("ci.yml", "build-test", "-", "-", "completed-with-record"),
        ("ci.yml", "verus-proofs", "-", "-", "completed-without-record"),
        ("coverage-main.yml", "coverage-upload", "-", "-", "completed-with-record")),
        encoding="utf-8")
    completed = _publish_existing_branch(sandbox, fixture)
    assert completed.returncode == 0, completed.stderr
    assert "merged recovered lanes into runs/42/1.jsonl" in completed.stderr
    branch = sandbox.runner / "ci-telemetry-branch"
    merged = {(record["workflow"], record["job"]): record["state"]
              for record in map(json.loads,
                                (branch / "runs/42/1.jsonl").read_text().splitlines())}
    assert merged == {("ci.yml", "build-test"): "completed-with-record",
                      ("ci.yml", "verus-proofs"): "completed-with-record",
                      ("coverage-main.yml", "coverage-upload"): "completed-with-record"}
    # The collected tree held no health summary, so this content can only
    # come from the binary the publisher invoked.
    health = branch / "health/42-1.json"
    assert health.read_text(encoding="utf-8") == '{"ok": true}'


def test_publish_fails_when_a_normalisation_failed(sandbox: Sandbox) -> None:
    """A failed normalisation fails publication even with no new records."""
    _prepare_collected(sandbox, ["42\t1\ttrue"])
    completed = _publish(sandbox, FAILED="1")
    assert completed.returncode == 1
    assert "1 attempt(s) could not be normalized" in completed.stderr


def test_publish_fails_when_the_published_run_is_unhealthy(sandbox: Sandbox) -> None:
    """A stored run that still misses a lane fails the publication gate."""
    _prepare_collected(sandbox, ["42\t1\tfalse"], missing="ci.yml\tbuild-test\t-\n")
    (sandbox.collected / "runs/42").mkdir()
    (sandbox.collected / "runs/42/1.jsonl").write_text(
        _records(("ci.yml", "build-test", "-", "-", "completed-without-record")),
        encoding="utf-8")
    (sandbox.collected / "health/42-1.json").write_text("{}", encoding="utf-8")
    completed = _publish(sandbox, FAKE_CT_UNHEALTHY="runs/42/1.jsonl")
    assert completed.returncode == 1
    assert "is missing lane records" in completed.stderr
    assert "an unhealthy run was collected" in completed.stderr
    assert "ci.yml\tbuild-test\t-" in completed.stderr


def _utc_days_ago(days: int) -> str:
    """Return an RFC 3339 UTC instant some whole days before now."""
    instant = datetime.now(timezone.utc) - timedelta(days=days)
    return instant.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_publish_prunes_expired_runs(sandbox: Sandbox) -> None:
    """Pruning removes an expired record and its health, keeping newer runs."""
    fixture = _write_branch_fixture(sandbox, {
        "runs/200/1.jsonl": _stored_record(_utc_days_ago(200)),
        "runs/201/1.jsonl": _stored_record(_utc_days_ago(1)),
        "health/200-1.json": '{"run": "200"}',
        "health/201-1.json": '{"run": "201"}',
    })
    _prepare_collected(sandbox)
    completed = _publish_existing_branch(sandbox, fixture, PRUNE="true")
    assert completed.returncode == 0, completed.stderr
    branch = sandbox.runner / "ci-telemetry-branch"
    assert not (branch / "runs/200").exists(), "the empty run directory is removed"
    assert not (branch / "health/200-1.json").exists()
    assert (branch / "runs/201/1.jsonl").is_file()
    assert (branch / "health/201-1.json").is_file()


@pytest.mark.parametrize(
    ("health_files", "expected"),
    [
        (
            {
                "9-1.json": '{"run": "9-1"}',
                "10-1.json": '{"run": "10-1"}',
                "10-2.json": '{"run": "10-2"}',
                "10-10.json": '{"run": "10-10"}',
            },
            "10-10.json",
        ),
        (
            {"9-10.json": '{"run": "9-10"}', "10-1.json": '{"run": "10-1"}'},
            "10-1.json",
        ),
    ],
    ids=["digit-count", "lexical-order"],
)
def test_publish_selects_the_latest_health_numerically(
    sandbox: Sandbox, health_files: dict[str, str], expected: str
) -> None:
    """The latest health summary is the numerically greatest identifier."""
    fixture = _write_branch_fixture(
        sandbox,
        {f"health/{name}": content for name, content in health_files.items()},
    )
    _prepare_collected(sandbox)
    completed = _publish_existing_branch(sandbox, fixture)
    assert completed.returncode == 0, completed.stderr
    latest = sandbox.runner / "ci-telemetry-branch" / "health" / "latest.json"
    assert latest.read_text(encoding="utf-8") == health_files[expected]
    # The contents differ, so an exact match proves which file was copied.
    assert len(set(health_files.values())) == len(health_files)