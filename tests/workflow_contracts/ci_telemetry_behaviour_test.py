"""Execute the telemetry collector's shell programs against controlled stubs.

The collector's three scripts decide which runs to reconcile, which attempts
to keep, and what the published branch holds. These tests run the real
programs with a temporary ``PATH`` holding ``gh`` and ``git`` stubs and a
fake ``ci_telemetry`` binary, so a control-flow, output, or exit-status
regression fails here rather than during the nightly reconciliation.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import json
import os
import subprocess
import typing as typ
import zipfile
from pathlib import Path

import pytest

from ci_telemetry_shell_reading import (
    INTERPRETER_COMMANDS,
    TRUSTED_INTERPRETER_SCRIPTS,
    command_words,
)
from ci_telemetry_support import (
    COLLECT_SCRIPT_PATH,
    PUBLISH_SCRIPT_PATH,
    SELECT_RUNS_SCRIPT_PATH,
)
from workflow_support import ROOT

#: A completed attempt payload the collector accepts.
COMPLETED = {"status": "completed", "created_at": "2026-12-11T00:00:00Z"}

_FAKE_BINARY = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

def option(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv[1:] else ""

def matches(name, value):
    return any(part and part in value for part in os.environ.get(name, "").split(","))

args = sys.argv[1:]
unhealthy = matches("FAKE_CT_UNHEALTHY", option("--records"))
if args[:1] == ["normalize"]:
    output = option("--output")
    record = {"workflow": "ci.yml", "job": "build-test", "matrix_axis": "-",
              "matrix_value": "-", "state": "completed-with-record",
              "run_created_at": "2026-12-11T00:00:00Z"}
    if matches("FAKE_CT_NORMALIZE_FAIL", output):
        # A real failing normalizer can write one output before it reports
        # the failure; the collector must remove both.
        Path(output).write_text(json.dumps(record) + "\n", encoding="utf-8")
        Path(option("--health")).write_text('{"ok": false}', encoding="utf-8")
        sys.exit(1)
    Path(output).write_text(json.dumps(record) + "\n", encoding="utf-8")
    Path(option("--health")).write_text('{"ok": true}', encoding="utf-8")
elif args[:1] == ["missing"] and unhealthy:
    print(option("--records") + "\tcompleted-without-record")
    sys.exit(1)
elif args[:1] in (["health"], ["health-write"]):
    if output := option("--output"):
        Path(output).write_text(json.dumps({"ok": not unhealthy}), encoding="utf-8")
    if "--fail-on-missing" in args and unhealthy:
        sys.exit(1)
sys.exit(0)
'''

_FAKE_GH = r'''#!/usr/bin/env python3
import json, os, re, sys
from pathlib import Path

args = sys.argv[1:]
control = json.loads(Path(os.environ["FAKE_GH_CONTROL"]).read_text(encoding="utf-8"))
jq = args[args.index("--jq") + 1] if "--jq" in args else ""
url = [arg for arg in args[1:] if not arg.startswith("--") and arg != jq][-1]

def compact(value): return json.dumps(value, separators=(",", ":"))

if found := re.search(r"/workflows/([^/]+)/runs\?", url):
    ids = (range(1, 1001) if os.environ.get("FAKE_GH_SATURATE") == "1"
           else control.get("run_ids", {}).get(found.group(1), []))
    print("\n".join(map(str, ids)))
elif found := re.search(r"/artifacts/(\d+)/zip$", url):
    if path := control.get("archives", {}).get(found.group(1)):
        sys.stdout.buffer.write(Path(path).read_bytes())
elif found := re.search(r"/runs/(\d+)/artifacts\?", url):
    attempt = re.search(r'endswith\("-([0-9]+)"\)', jq)
    for entry in control.get("artifacts", {}).get(found.group(1), []):
        if not attempt or entry["name"].endswith("-" + attempt.group(1)):
            print(str(entry["id"]) + "\t" + entry["name"])
elif "/jobs?" in url:
    print(compact({"total_count": 0, "jobs": []}))
elif found := re.search(r"/runs/(\d+)/attempts/(\d+)$", url):
    key = found.group(1) + "/" + found.group(2)
    print(compact(control.get("attempts", {}).get(key, {})))
elif found := re.search(r"/runs/(\d+)$", url):
    print(control.get("attempt_counts", {}).get(found.group(1), 1))
else:
    sys.exit("unhandled gh call: " + url)
'''

_FAKE_GIT = r'''#!/usr/bin/env bash
case "$1" in
  ls-remote) [[ "${FAKE_GIT_BRANCH_EXISTS:-0}" == "1" ]] && exit 0; exit 2 ;;
  worktree)
    if [[ "$2" == "add" ]]; then
      mkdir -p "$4"
      [[ -n "${FAKE_GIT_FIXTURE:-}" ]] && cp -a "$FAKE_GIT_FIXTURE/." "$4/"
    fi
    exit 0 ;;
  diff) exit 1 ;;
esac
exit 0
'''


class Sandbox(typ.NamedTuple):
    """One test's stub toolchain, output files, and base environment."""

    root: Path
    runner: Path
    collected: Path
    workspace: Path
    output: Path
    gh_control: Path
    env: dict[str, str]


@pytest.fixture
def sandbox(tmp_path: Path) -> Sandbox:
    """Create a stub PATH, a collector binary, and the script outputs."""
    root = tmp_path / "sandbox"
    bin_dir, runner = root / "bin", root / "runner"
    workspace = root / "workspace"
    collected = runner / "ci-telemetry-collected"
    for directory in (bin_dir, workspace / "target" / "debug", runner, collected):
        directory.mkdir(parents=True)
    stubs = ((bin_dir / "gh", _FAKE_GH), (bin_dir / "git", _FAKE_GIT),
             (workspace / "target" / "debug" / "ci_telemetry", _FAKE_BINARY))
    for path, source in stubs:
        path.write_text(source, encoding="utf-8")
        path.chmod(0o755)
    control = root / "gh-control.json"
    control.write_text("{}", encoding="utf-8")
    output = root / "github-output"
    output.write_text("", encoding="utf-8")
    (root / "step-summary").write_text("", encoding="utf-8")
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "HOME": str(root), "REPOSITORY": "owner/repo", "GH_TOKEN": "dummy-token",
        "RUNNER_TEMP": str(runner), "GITHUB_WORKSPACE": str(workspace),
        "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(root / "step-summary"),
        "FAKE_GH_CONTROL": str(control),
    }
    return Sandbox(root, runner, collected, workspace, output, control, env)


def _run(
    script: Path, sandbox: Sandbox, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run one collector script with the sandbox environment."""
    return subprocess.run(
        ["bash", str(script)], cwd=ROOT, env=sandbox.env | environment,
        capture_output=True, text=True, check=False)


def _outputs(sandbox: Sandbox) -> dict[str, str]:
    """Return the collector step outputs written so far."""
    text = sandbox.output.read_text(encoding="utf-8")
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def _write_gh_control(sandbox: Sandbox, control: dict[str, typ.Any]) -> None:
    """Install the gh stub's answers for one test."""
    sandbox.gh_control.write_text(json.dumps(control), encoding="utf-8")


def _run_targets(sandbox: Sandbox, *rows: str) -> None:
    """Write the selected run-target rows the collector reads."""
    source = sandbox.runner / "ci-telemetry-source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "run-targets").write_text(
        "".join(f"{row}\n" for row in rows), encoding="utf-8")


def _collect(sandbox: Sandbox, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run the collector with its required bounds."""
    bounds = {"EVENT_NAME": "workflow_run", "ENFORCE_SINCE": "2026-12-10T00:00:00Z",
              "MAX_ARCHIVE_BYTES": "1048576", "MAX_ARTEFACTS_PER_ATTEMPT": "16",
              "MAX_EXTRACTED_BYTES": "1048576"}
    return _run(COLLECT_SCRIPT_PATH, sandbox, **(bounds | environment))


def _publish(sandbox: Sandbox, **environment: str) -> subprocess.CompletedProcess[str]:
    """Run the publisher against the sandbox branch worktree."""
    values = {"PRUNE": "false", "FAILED": "0",
              "COLLECTED": str(sandbox.collected),
              "BIN": str(sandbox.workspace / "target" / "debug" / "ci_telemetry")}
    return _run(PUBLISH_SCRIPT_PATH, sandbox, **(values | environment))


def _prepare_collected(
    sandbox: Sandbox, rows: typ.Iterable[str] = (), missing: str = ""
) -> None:
    """Create the collected directory the publisher consumes."""
    for name in ("runs", "health"):
        (sandbox.collected / name).mkdir(parents=True, exist_ok=True)
    (sandbox.collected / "reconciliation.txt").write_text(
        "".join(f"{row}\n" for row in rows), encoding="utf-8")
    (sandbox.collected / "missing.txt").write_text(missing, encoding="utf-8")


def _records(*lanes: tuple[str, str, str, str, str]) -> str:
    """Render JSON Lines for ``(workflow, job, axis, value, state)`` lanes."""
    fields = ("workflow", "job", "matrix_axis", "matrix_value", "state")
    return "".join(
        json.dumps(dict(zip(fields, lane, strict=True))
                   | {"run_created_at": "2026-12-11T00:00:00Z"}) + "\n"
        for lane in lanes)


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


def test_publish_merges_recovered_lanes(sandbox: Sandbox) -> None:
    """A recovered lane is merged into the stored file and health is rebuilt."""
    fixture = sandbox.root / "branch"
    (fixture / "runs/42").mkdir(parents=True)
    (fixture / "runs/42/1.jsonl").write_text(_records(
        ("ci.yml", "build-test", "-", "-", "completed-with-record"),
        ("ci.yml", "verus-proofs", "-", "-", "completed-with-record")),
        encoding="utf-8")
    _prepare_collected(sandbox, ["42\t1\ttrue"])
    (sandbox.collected / "runs/42").mkdir()
    (sandbox.collected / "runs/42/1.jsonl").write_text(_records(
        ("ci.yml", "build-test", "-", "-", "completed-with-record"),
        ("ci.yml", "verus-proofs", "-", "-", "completed-without-record"),
        ("coverage-main.yml", "coverage-upload", "-", "-", "completed-with-record")),
        encoding="utf-8")
    completed = _publish(
        sandbox, FAKE_GIT_BRANCH_EXISTS="1", FAKE_GIT_FIXTURE=str(fixture))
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
