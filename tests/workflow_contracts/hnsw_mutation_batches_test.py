"""Check progress, case records and early termination in the weekly mutation lane."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
import yaml

TEST_NAME = "hnsw::tests::property::tests::hnsw_mutations_preserve_invariants_proptest"
SCRIPT = "scripts/run-hnsw-mutation-batches.sh"
WORKFLOW = Path(".github/workflows/property-tests.yml")

# Stands in for one batch: two recorded cases and the input of a third.
RECORD_BATCH = """
cargo() {
    [[ "$PROPTEST_CASES" == 1000 && "$PROPTEST_TIMEOUT" == 10000 ]] || return 2
    echo "cargo $*"
    local dir=$CHUTORO_HNSW_CASE_RECORD_DIR
    for outcome in passed rejected; do
        printf '{"outcome":"%s","elapsed_us":2500,"after_failure":false,' "$outcome"
        printf '"process_peak_kib":4096}\\n'
    done >>"$dir/cases.jsonl"
    local before=$(wc -c <"$dir/cases.jsonl")
    printf '{"outcome":' >>"$dir/cases.jsonl"
    echo '{}' >"$dir/last-case.json"
    printf '%s\\n' "outcomes $before" '1000 8192 started' '1200 8192 operation 3' >"$dir/phases.log"
    [[ "$batch" != "$stop_at" ]] || return 124
}
"""


def record_environment(root: Path) -> dict[str, str]:
    """Return an environment that keeps the case record under `root`."""
    return {**os.environ, "CHUTORO_HNSW_CASE_RECORD_DIR": str(root)}


def check_summaries(summaries: list[str], statuses: list[str]) -> None:
    """Require one summary per status that counts the stub's recorded cases."""
    assert [line.split("status=")[1].split()[0] for line in summaries] == statuses
    for line in summaries:
        assert "passed=1 rejected=1 failed=0 interrupted=0 shrinking=0 " in line
        assert " slowest_ms=2.5 " in line
        assert " seen_process_peak_kib=8192 unreadable=1 " in line
        assert line.endswith(" first_failure_phase=none last_phase=operation_3")
        assert " case_s=" in line and " wall_s=" in line


@pytest.mark.parametrize("failure", [0, 1, 3, 25])
def test_mutation_batches_stop_on_failure(failure: int, tmp_path: Path) -> None:
    """Every batch is summarized and a failure stops later draws."""
    stale = tmp_path / "batch-1" / "cases.jsonl"
    stale.parent.mkdir()
    stale.write_text("stale\n", encoding="utf-8")
    result = subprocess.run(
        [
            "bash",
            "-c",
            f'stop_at=$1\n{RECORD_BATCH}\nsource "$2"',
            "test",
            str(failure),
            SCRIPT,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=record_environment(tmp_path),
    )
    lines = result.stdout.splitlines()
    started = [line for line in lines if line.startswith("starting")]
    commands = {line for line in lines if line.startswith("cargo")}
    summaries = [line for line in lines if line.startswith("summary")]
    assert result.returncode == (124 if failure else 0), result.stderr
    assert commands == {
        f"cargo nextest run --profile ci -p chutoro-core -E test(={TEST_NAME})"
    }
    assert len(started) == (failure or 25)
    assert len({line.split("seed=")[1].split()[0] for line in started}) == len(started)
    assert result.stdout.count("completed batch=") == (failure - 1 if failure else 25)
    statuses = ["completed"] * len(started)
    if failure:
        statuses[-1] = "incomplete"
    check_summaries(summaries, statuses)
    assert (tmp_path / f"batch-{len(started)}" / "last-case.json").is_file()


def summary_line(directory: Path, started: float = 0) -> str:
    """Return the line the batch script prints for the record in `directory`."""
    result = subprocess.run(
        [
            "python3",
            "scripts/hnsw_batch_summary.py",
            "incomplete",
            "1",
            str(directory),
            str(started),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_summary_counts_failures_and_shrinking(tmp_path: Path) -> None:
    """Failed and shrinking cases are counted, and a missing peak is ignored."""
    cases = [
        ("passed", False, 2048),
        ("interrupted", False, None),
        ("failed", True, 4096),
        ("failed", True, None),
    ]
    record = [
        json.dumps(
            {
                "outcome": outcome,
                "elapsed_us": 2500,
                "after_failure": after_failure,
                "process_peak_kib": peak,
            }
        )
        for outcome, after_failure, peak in cases
    ]
    (tmp_path / "cases.jsonl").write_text("\n".join([*record, ""]), encoding="utf-8")
    kept = "outcomes 0\n1000 1 started\n1200 1 operation 7\n"
    (tmp_path / "first-failure-phases.log").write_text(kept, encoding="utf-8")
    summary = summary_line(tmp_path)
    assert "passed=1 rejected=0 failed=2 interrupted=1 shrinking=2 " in summary
    assert " first_failure_phase=operation_7 " in summary
    assert " seen_process_peak_kib=4096 unreadable=0 " in summary


def test_stalled_case_is_not_counted_as_overhead(tmp_path: Path) -> None:
    """The time and memory of an unfinished case are reported as its own."""
    now = time.time()
    case = {"outcome": "passed", "elapsed_us": 1_000_000, "after_failure": False}
    line = json.dumps({**case, "process_peak_kib": 2048})
    (tmp_path / "cases.jsonl").write_text(f"{line}\n", encoding="utf-8")
    began = int((now - 60) * 1e3)
    log = f"outcomes {len(line) + 1}\n{began} 4096 started\n{began + 5} 8192 operation 0\n"
    (tmp_path / "phases.log").write_text(log, encoding="utf-8")
    summary = summary_line(tmp_path, started=now - 63)
    fields = dict(field.split("=") for field in summary.split()[1:])
    assert 60 <= float(fields["active_s"]) < 90
    assert float(fields["case_s"]) == 1
    assert float(fields["overhead_s"]) == pytest.approx(2, abs=0.2)
    assert fields["seen_process_peak_kib"] == "8192"


def test_summary_without_any_peak_reports_it_unknown(tmp_path: Path) -> None:
    """A platform that reports no memory peak must not break the summary."""
    case = {"outcome": "passed", "elapsed_us": 1, "after_failure": False}
    line = json.dumps({**case, "process_peak_kib": None})
    (tmp_path / "cases.jsonl").write_text(f"{line}\n", encoding="utf-8")
    assert " seen_process_peak_kib=unknown " in summary_line(tmp_path)


@pytest.mark.parametrize("ignores_term", [False, True])
def test_timed_out_run_keeps_its_evidence(ignores_term: bool, tmp_path: Path) -> None:
    """A run stopped by `timeout` leaves the last case and a partial summary.

    The stub that ignores TERM stands for a hung child. The summary must be
    printed first, and `timeout` must then kill the child. If it outlived the
    script, it would hold the log pipe open and stall the job.
    """
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    guard = "trap '' TERM\n" if ignores_term else ""
    cargo.write_text(
        f"#!/usr/bin/env bash\n{guard}"
        'cd "$CHUTORO_HNSW_CASE_RECORD_DIR"\n'
        'echo "{}" >last-case.json\n'
        'echo "$(date +%s%3N) 4096 operation 1" >phases.log\n'
        "exec sleep 60\n",
        encoding="utf-8",
    )
    cargo.chmod(0o755)
    environment = record_environment(tmp_path / "record")
    environment["PATH"] = f"{cargo.parent}{os.pathsep}{environment['PATH']}"
    result = subprocess.run(
        ["timeout", "--kill-after=3s", "2s", "bash", SCRIPT],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        timeout=30,
    )
    # `timeout` is in the group that it kills, so it reports the signal itself.
    expected = -signal.SIGKILL if ignores_term else 124
    assert result.returncode == expected, result.stderr
    (summary,) = [x for x in result.stdout.splitlines() if x.startswith("summary")]
    assert summary.startswith("summary batch=1 status=incomplete ")
    assert " active_s=0.0 " not in summary
    assert summary.endswith(" last_phase=operation_1")
    assert (tmp_path / "record" / "batch-1" / "last-case.json").is_file()


CASE_LINE = (
    '{"outcome":"passed","elapsed_us":1,"after_failure":false,'
    '"process_peak_kib":null}\n'
)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({}, "none"),
        ({"last-case.json": "{}", "phases.log": ""}, "saving_input"),
        ({"phases.log": "1000 1 saving input\n"}, "saving_input"),
        ({"phases.log": "1000 1 started\n1200 1 operation 3\n"}, "operation_3"),
        ({"phases.log": "1000 1 operation 3\n12"}, "operation_3"),
        (
            {"phases.log": "outcomes 0\n1000 1 started\n", "cases.jsonl": CASE_LINE},
            "between_cases",
        ),
        (
            {"phases.log": "outcomes 0\n1 1 build\n", "cases.jsonl": CASE_LINE[:-1]},
            "build",
        ),
    ],
)
def test_summary_names_the_phase_reached(
    files: dict[str, str], expected: str, tmp_path: Path
) -> None:
    """A stopped case names its phase, and a finished one is not blamed."""
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert summary_line(tmp_path).split()[-1] == f"last_phase={expected}"


@pytest.mark.parametrize("fork", [True, False])
def test_hnsw_step_runs_the_mutation_property_once(fork: bool) -> None:
    """Forked runs use the bounded batches; unforked runs keep the selector."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["property-tests-weekly"]["steps"]
    (run,) = [step["run"] for step in steps if step.get("name") == "Run property suite"]
    stubs = """
    cargo() { echo "cargo $*"; }
    timeout() { echo "timeout $*"; }
    tee() { cat; }
    """
    result = subprocess.run(
        ["bash", "-c", stubs + run.replace("${{ matrix.suite }}", "hnsw")],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "NEXTEST_PROFILE": "ci",
            "CHUTORO_PBT_FORK": json.dumps(fork),
        },
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    bounded = [line for line in lines if line.startswith("timeout")]
    (direct,) = [line for line in lines if line.startswith("cargo")]
    assert bounded == (
        [f"timeout --kill-after=15s 1800s bash {SCRIPT}"] if fork else []
    )
    assert (TEST_NAME in direct.split()) is not fork


def test_batch_record_survives_a_passing_run() -> None:
    """The weekly job uploads the log and case record unless it is cancelled."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["property-tests-weekly"]["steps"]
    (upload,) = [
        step
        for step in steps
        if step.get("with", {}).get("name") == "hnsw-mutation-batches"
    ]
    assert upload["if"] == "${{ !cancelled() && matrix.suite == 'hnsw' }}"
    assert upload["with"]["path"].split() == [
        "/tmp/property-hnsw-mutation.log",
        "/tmp/property-hnsw-cases",
    ]
