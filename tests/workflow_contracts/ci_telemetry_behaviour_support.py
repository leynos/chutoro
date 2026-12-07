"""Shared harness for the telemetry collector's shell behaviour tests.

The select, collect, and publish behaviour modules run the real shell
programs against a temporary ``PATH`` holding ``gh`` and ``git`` stubs and a
fake ``ci_telemetry`` binary. Three modules would otherwise restate the same
sandbox, record, and branch-fixture helpers, so one definition of each lives
here.

Re-use policy: this module imports no test module; the behaviour test modules
import it. It holds harness construction only, and pytest fixtures stay local
to the module that requests them.
"""

from __future__ import annotations

import json
import os
import subprocess
import typing as typ
from pathlib import Path

from ci_telemetry_support import COLLECT_SCRIPT_PATH, PUBLISH_SCRIPT_PATH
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


def build_sandbox(tmp_path: Path) -> Sandbox:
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


def _publish_existing_branch(
    sandbox: Sandbox, fixture: Path, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Publish onto a checked-out fixture standing in for the remote branch."""
    return _publish(sandbox, FAKE_GIT_BRANCH_EXISTS="1",
                    FAKE_GIT_FIXTURE=str(fixture), **environment)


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


def _stored_record(created: str) -> str:
    """Render one stored record with ``created`` as its run creation time.

    The publisher prunes on the first line's ``run_created_at``, read by a
    ``sed`` pattern that expects compact JSON, so this record omits the
    default separator spaces.
    """
    record = {
        "workflow": "ci.yml",
        "job": "build-test",
        "matrix_axis": "-",
        "matrix_value": "-",
        "state": "completed-with-record",
        "run_created_at": created,
    }
    return json.dumps(record, separators=(",", ":")) + "\n"


def _write_branch_fixture(sandbox: Sandbox, files: dict[str, str]) -> Path:
    """Write the published-branch contents the git stub checks out."""
    fixture = sandbox.root / "branch"
    fixture.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        path = fixture / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return fixture