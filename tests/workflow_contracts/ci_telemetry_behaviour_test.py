"""Execute the telemetry selector and collector against controlled stubs.

The selector decides which runs to reconcile and the collector decides which
attempts to keep. These tests run the real shell programs with a temporary
``PATH`` holding ``gh`` and ``git`` stubs and a fake ``ci_telemetry`` binary,
so a control-flow, output, or exit-status regression fails here rather than
during the nightly reconciliation. The publish behaviour lives in
``ci_telemetry_publish_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ
import zipfile
from pathlib import Path

import pytest

from ci_telemetry_behaviour_support import (
    COMPLETED,
    Sandbox,
    _collect,
    _outputs,
    _run,
    _run_targets,
    _write_gh_control,
    build_sandbox,
)
from ci_telemetry_shell_reading import (
    INTERPRETER_COMMANDS,
    TRUSTED_INTERPRETER_SCRIPTS,
    command_words,
)
from ci_telemetry_support import SELECT_RUNS_SCRIPT_PATH


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    """Create a stub PATH, a collector binary, and the script outputs."""
    return build_sandbox(tmp_path)


@pytest.mark.parametrize("line", ["python3 x", "if python3 x", "if ! python3 x"])
def test_command_words_sees_an_interpreter_after_a_keyword(line: str) -> None:
    """A keyword or negation must not hide the interpreter that follows."""
    assert command_words(line) == [("python3", "x")]


def test_the_trusted_script_rule_classifies_an_interpreter_argument() -> None:
    """Only the extractor may receive a file from the artefact download."""
    [(command, argument)] = command_words(
        "python3 scripts/ci-telemetry-extract.py archive out")
    assert command in INTERPRETER_COMMANDS
    assert argument in TRUSTED_INTERPRETER_SCRIPTS
    [(command, argument)] = command_words("bash /tmp/downloaded.sh")
    assert command in INTERPRETER_COMMANDS
    assert argument not in TRUSTED_INTERPRETER_SCRIPTS


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ({"SOURCE_RUN": "123", "SOURCE_ATTEMPT": "2"}, "123\t2\n"),
        ({"INPUT_RUN": "456"}, "456\t\n"),
    ],
)
def test_select_runs_takes_the_selected_source(
    sandbox: Sandbox, case: dict[str, str], expected: str
) -> None:
    """A workflow_run selects its attempt; a dispatch selects the run."""
    defaults = {"SOURCE_RUN": "", "SOURCE_ATTEMPT": "", "INPUT_RUN": "",
                "WINDOW_HOURS": "48", "ENFORCE_SINCE": "2026-12-10T00:00:00Z"}
    completed = _run(SELECT_RUNS_SCRIPT_PATH, sandbox, **(defaults | case))
    assert completed.returncode == 0, completed.stderr
    source = sandbox.runner / "ci-telemetry-source"
    assert (source / "run-targets").read_text(encoding="utf-8") == expected
    assert _outputs(sandbox)["count"] == "1"


def test_select_runs_searches_the_window_and_refuses_saturation(
    sandbox: Sandbox,
) -> None:
    """The window searches every workflow and refuses a saturated result."""
    workflows = ["ci.yml", "benchmark-regressions.yml", "coverage-main.yml",
                 "kani-pr.yml", "property-tests.yml"]
    _write_gh_control(sandbox, {"run_ids": {name: ["11", "12"] for name in workflows}})
    values = {"SOURCE_RUN": "", "INPUT_RUN": "", "WINDOW_HOURS": "48",
              "ENFORCE_SINCE": "2026-12-10T00:00:00Z"}
    completed = _run(SELECT_RUNS_SCRIPT_PATH, sandbox, **values)
    assert completed.returncode == 0, completed.stderr
    source = sandbox.runner / "ci-telemetry-source"
    assert (source / "run-targets").read_text(encoding="utf-8") == "11\t\n12\t\n" * 5
    assert _outputs(sandbox)["count"] == "10"
    sandbox.output.write_text("", encoding="utf-8")
    saturated = _run(SELECT_RUNS_SCRIPT_PATH, sandbox, **values, FAKE_GH_SATURATE="1")
    assert saturated.returncode == 1
    assert "saturates the run search for ci.yml" in saturated.stderr
    assert "count=" not in sandbox.output.read_text(encoding="utf-8")


def test_collect_records_a_rejected_artefact_as_missing(sandbox: Sandbox) -> None:
    """An empty archive is missing evidence and must not stop later attempts."""
    archive = sandbox.root / "attempt-2.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("record.kv", b"x")
    _write_gh_control(sandbox, {
        "attempts": {"42/1": COMPLETED, "42/2": COMPLETED},
        "artifacts": {"42": [
            {"id": 900, "name": "ci-telemetry-build-test-1"},
            {"id": 901, "name": "ci-telemetry-build-test-2"}]},
        "archives": {"901": str(archive)}})
    _run_targets(sandbox, "42\t1", "42\t2")
    completed = _collect(sandbox, FAKE_CT_UNHEALTHY="runs/42/1.jsonl")
    assert completed.returncode == 0, completed.stderr
    assert "was rejected; skipping" in completed.stderr
    collected = sandbox.collected
    assert (collected / "runs/42/1.jsonl").is_file()
    assert (collected / "runs/42/2.jsonl").is_file()
    missing = (collected / "missing.txt").read_text(encoding="utf-8")
    assert "runs/42/1.jsonl" in missing and "runs/42/2.jsonl" not in missing
    reconciliation = (collected / "reconciliation.txt").read_text(encoding="utf-8")
    assert "42\t1\tfalse" in reconciliation and "42\t2\ttrue" in reconciliation
    assert _outputs(sandbox) == {"collected": "2", "failed": "0", "prune": "false"}


def test_collect_continues_after_a_valid_archive_with_no_entries(
    sandbox: Sandbox,
) -> None:
    """A valid ZIP with zero entries must leave its destination measurable.

    The collector measures the extracted directory with ``du`` immediately
    after a successful extraction, so an extractor that skips creating the
    destination aborts the whole run under ``set -e`` and loses attempt 2.
    """
    archive = sandbox.root / "attempt-1.zip"
    zipfile.ZipFile(archive, "w").close()
    _write_gh_control(sandbox, {
        "attempts": {"42/1": COMPLETED, "42/2": COMPLETED},
        "artifacts": {"42": [
            {"id": 900, "name": "ci-telemetry-build-test-1"}]},
        "archives": {"900": str(archive)}})
    _run_targets(sandbox, "42\t1", "42\t2")
    completed = _collect(sandbox)
    assert completed.returncode == 0, completed.stderr
    assert "was rejected; skipping" not in completed.stderr
    collected = sandbox.collected
    assert (collected / "runs/42/1.jsonl").is_file()
    assert (collected / "runs/42/2.jsonl").is_file()
    reconciliation = (collected / "reconciliation.txt").read_text(encoding="utf-8")
    assert "42\t1\ttrue" in reconciliation and "42\t2\ttrue" in reconciliation
    assert _outputs(sandbox) == {"collected": "2", "failed": "0", "prune": "false"}


def test_collect_discards_a_failed_normalisation(sandbox: Sandbox) -> None:
    """A failed normalisation counts as failed and releases its inputs."""
    _write_gh_control(sandbox, {
        "attempts": {"77/1": COMPLETED, "77/2": COMPLETED}, "artifacts": {"77": []}})
    _run_targets(sandbox, "77\t1", "77\t2")
    completed = _collect(sandbox, FAKE_CT_NORMALIZE_FAIL="runs/77/1.jsonl")
    assert completed.returncode == 0, completed.stderr
    assert "could not be normalized" in completed.stderr
    collected = sandbox.collected
    assert not (collected / "runs/77/1.jsonl").exists()
    assert not (collected / "health/77-1.json").exists()
    assert (collected / "runs/77/2.jsonl").is_file()
    assert (collected / "health/77-2.json").is_file()
    reconciliation = (collected / "reconciliation.txt").read_text(encoding="utf-8")
    assert "77\t1\terror" in reconciliation and "77\t2\ttrue" in reconciliation
    assert _outputs(sandbox) == {"collected": "1", "failed": "1", "prune": "false"}
    assert not list((sandbox.runner / "ci-telemetry-input/77").iterdir())


def test_collect_enforces_only_runs_created_after_the_rollout(sandbox: Sandbox) -> None:
    """A run created before ENFORCE_SINCE is collected but not enforced."""
    before = {"status": "completed", "created_at": "2026-12-09T23:59:59Z"}
    at_threshold = {"status": "completed", "created_at": "2026-12-10T00:00:00Z"}
    after = {"status": "completed", "created_at": "2026-12-11T00:00:00Z"}
    _write_gh_control(sandbox, {
        "attempts": {"99/1": before, "99/2": at_threshold, "99/3": after},
        "artifacts": {"99": []}})
    _run_targets(sandbox, "99\t1", "99\t2", "99\t3")
    unhealthy = "runs/99/1.jsonl,runs/99/2.jsonl,runs/99/3.jsonl"
    completed = _collect(sandbox, FAKE_CT_UNHEALTHY=unhealthy)
    assert completed.returncode == 0, completed.stderr
    collected = sandbox.collected
    reconciliation = (collected / "reconciliation.txt").read_text(encoding="utf-8")
    assert "99\t1\ttrue" in reconciliation, "a pre-rollout run is advisory"
    assert "99\t2\tfalse" in reconciliation, "the threshold is enforced"
    assert "99\t3\tfalse" in reconciliation, "a post-rollout run is enforced"
    missing = (collected / "missing.txt").read_text(encoding="utf-8")
    assert "runs/99/1.jsonl" not in missing
    assert "runs/99/2.jsonl" in missing and "runs/99/3.jsonl" in missing


def test_collect_defers_an_incomplete_attempt(sandbox: Sandbox) -> None:
    """An in-progress attempt is skipped without failing the collection."""
    _write_gh_control(sandbox, {
        "attempt_counts": {"88": 2},
        "attempts": {"88/1": {"status": "in_progress",
                              "created_at": "2026-12-11T00:00:00Z"},
                     "88/2": COMPLETED},
        "artifacts": {"88": []}})
    _run_targets(sandbox, "88\t")
    completed = _collect(sandbox)
    assert completed.returncode == 0, completed.stderr
    assert "attempt 1 of run 88 is not complete; deferring" in completed.stderr
    collected = sandbox.collected
    assert not (collected / "runs/88/1.jsonl").exists()
    assert (collected / "runs/88/2.jsonl").is_file()
    assert _outputs(sandbox)["collected"] == "1"