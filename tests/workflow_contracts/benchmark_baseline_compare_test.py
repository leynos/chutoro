"""Contract-test the scheduled benchmark baseline comparison lane.

The lane failed on every scheduled run from the day it was added until #261,
because it looked for a saved baseline at ``target/criterion/ci-reference``.
Criterion writes each benchmark's data beneath ``<output-root>/<benchmark-id>/
<baseline-name>/``, so that path never exists. The lane also copied a directory
and re-ran the benchmark, which measured twice and never compared anything.

These tests pin the replacement sequence to the helper that resolves the real
layout, and they pin the job-status policy that decides when the lane is red.
A future edit that reintroduces the literal path, that lets a successful save
count as a pass, or that uploads the evidence outside the job's temp directory
fails here rather than in a scheduled run nobody reads.

Run via ``make test-workflow-contracts``.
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
from workflow_support import job, read_workflow_text, steps

WORKFLOW = "benchmark-regressions.yml"
COMPARE_JOB = "benchmark-baseline-compare"

#: The literal path that made every earlier run fail before comparing.
OBSOLETE_PATH = "target/criterion/ci-reference"

#: The pipeline-status capture every evidence path must use.
PIPELINE_STATUS_CHECK = """statuses=("${PIPESTATUS[@]}")
status=${statuses[0]}
tee_status=${statuses[1]}
if [ "${tee_status}" -ne 0 ]; then"""


#: Helper invocations the lane must reach, in the order they must appear.
HELPER_SEQUENCE = ("inventory", "inventory", "stage", "classify")


def _steps(job_name: str = COMPARE_JOB) -> list[dict[str, typ.Any]]:
    """Return the comparison job's steps."""
    return steps(job(WORKFLOW, job_name))


def _scripts(job_name: str = COMPARE_JOB) -> list[str]:
    """Return every ``run:`` script in the job, in order."""
    return [
        step["run"]
        for step in _steps(job_name)
        if isinstance(step.get("run"), str)
    ]


def _script_text(job_name: str = COMPARE_JOB) -> str:
    """Return the job's scripts joined into one document."""
    return "\n".join(_scripts(job_name))


def _helper_invocations(text: str) -> list[str]:
    """Return the helper subcommands the text invokes, in order."""
    pattern = re.compile(
        r"benchmark_baseline\s+--\s+(inventory|stage|classify)"
        r"|--bin\s+benchmark_baseline\s+--\s+(inventory|stage|classify)"
    )
    found: list[str] = []
    for match in pattern.finditer(text):
        subcommand = match.group(1) or match.group(2)
        found.append(subcommand)
    return found


def test_the_obsolete_baseline_path_is_gone() -> None:
    """The single-directory assumption must not come back."""
    text = read_workflow_text(_workflow_path())

    assert OBSOLETE_PATH not in text, (
        f"{WORKFLOW} still looks for {OBSOLETE_PATH}; Criterion stores one "
        "directory per benchmark id beneath the output root"
    )


def test_the_literal_transfer_is_gone() -> None:
    """Copying a baseline directory was the mechanism that hid the real error."""
    text = _script_text()
    joined = re.sub(r"\s+", " ", text)

    assert "cp -R" not in joined, "the lane must stage through the helper"
    assert "rm -rf" not in joined, "the lane must not delete baseline trees inline"


def _reference_path_scripts() -> str:
    """Return the scripts that run only when a reference commit exists."""
    condition = "${{ steps.reference.outputs.has_reference == 'true' }}"
    return "\n".join(
        step["run"]
        for step in _steps()
        if step.get("if") == condition and isinstance(step.get("run"), str)
    )


def test_helper_subcommands_run_in_order() -> None:
    """Both measurements are inventoried, then staged, then classified."""
    invocations = _helper_invocations(_reference_path_scripts())

    assert invocations == list(HELPER_SEQUENCE), (
        "expected inventory, inventory, stage, classify; found "
        f"{invocations}"
    )


def test_evidence_is_created_before_checkout_or_rust_setup() -> None:
    """Evidence must exist even when checkout or Rust setup fails."""
    names = [step.get("name", "") for step in _steps()]
    assert names[0] == "Create benchmark evidence directory", names
    first_use = next(step for step in _steps() if "uses" in step)
    assert "checkout" in first_use["uses"], first_use


def test_failure_evidence_does_not_depend_on_a_built_helper() -> None:
    """A setup failure must still leave a diagnosed verdict."""
    text = _script_text()

    assert "command -v cargo" in text, "the handler must check for the helper"
    assert "python3 -" in text, "a shell fallback must record the failed stage"


def test_no_reference_marker_requires_status_agreement() -> None:
    """"no_reference" must preserve a verdict only for its own exit status."""
    guard = [
        step
        for step in _steps()
        if "has_reference != 'true'" in str(step.get("if", ""))
    ]
    assert len(guard) == 1
    text = guard[0].get("run", "")

    assert '"no_reference"' in text, "the marker must name the expected outcome"
    assert 'status}" -eq 4' in text, "the marker must require the no-reference status"


@pytest.mark.parametrize(
    "step_name",
    [
        "Stage reference baselines",
        "Warn when no reference commit exists",
        "Classify benchmark comparison",
    ],
)
def test_each_evidence_path_checks_the_log_writer(step_name: str) -> None:
    """Stage, no-reference, and classify must all inspect the tee status."""
    steps = [step for step in _steps() if step.get("name") == step_name]
    assert len(steps) == 1, step_name
    assert PIPELINE_STATUS_CHECK in steps[0].get("run", ""), step_name


def _run_bash(script: str) -> subprocess.CompletedProcess[str]:
    """Run a Bash snippet and return its completed process."""
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_failed_log_writer_blocks_the_classified_marker(tmp_path: Path) -> None:
    """A successful command with an unwritable log must not touch the marker."""
    marker = tmp_path / "classified"
    blocked = tmp_path / "log-directory"
    blocked.mkdir()
    script = (
        "set +e\n"
        f'true | tee "{blocked}"\n'
        f"{PIPELINE_STATUS_CHECK}\n"
        "  exit 2\n"
        "fi\n"
        f'touch "{marker}"\n'
    )
    result = _run_bash(script)
    assert result.returncode == 2, result.stderr
    assert not marker.exists(), "a failed log writer preserved the verdict"

    log = tmp_path / "classify.log"
    script = (
        "set +e\n"
        f'true | tee "{log}" > /dev/null\n'
        f"{PIPELINE_STATUS_CHECK}\n"
        "  exit 2\n"
        "fi\n"
        f'touch "{marker}"\n'
    )
    result = _run_bash(script)
    assert result.returncode == 0, result.stderr
    assert marker.exists(), "a successful log write must allow the marker"


def test_the_failure_handler_reads_only_its_own_fresh_verdict() -> None:
    """A stale incompatible verdict must not count as a recorded failure."""
    text = _script_text()

    assert 'failure_verdict="${evidence}/failure-verdict.json"' in text
    assert 'rm -f "${failure_verdict}"' in text
    assert '--verdict "${failure_verdict}"' in text
    assert 'cp "${failure_verdict}" "${evidence}/verdict.json"' in text


def test_a_stale_verdict_does_not_supply_a_failed_stage(tmp_path: Path) -> None:
    """The handler's fresh path is empty until its own attempt writes it."""
    failure = tmp_path / "failure-verdict.json"
    reader = tmp_path / "read-stage.sh"
    reader.write_text(
        r"""#!/usr/bin/env bash
failed_stage="$(sed -n 's/^[[:space:]]*"failed_stage": "\([a-z_-]*\)",$/\1/p' "$1" 2>/dev/null | head -1)"
printf "%s" "$failed_stage"
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        ["bash", str(reader), str(failure)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout == "", "an absent fresh verdict must not be accepted"

    failure.write_text(
        '{\n'
        '  "outcome": "incomplete",\n'
        '  "stage": "classify",\n'
        '  "failed_stage": "classify",\n'
        '  "reason": "stage classify failed"\n'
        '}\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        ["bash", str(reader), str(failure)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.stdout == "classify"


def test_a_recorded_incomplete_verdict_does_not_trigger_the_fallback() -> None:
    """The helper exits 2 after recording an incomplete verdict."""
    text = _script_text()

    assert 'failed_stage="$(sed' in text
    assert 'if [ "${failed_stage}" = "${stage}" ]' in text


def test_setup_failures_are_recorded_as_distinct_stages() -> None:
    """Checkout and Rust setup failures must name the stage that failed."""
    text = _script_text()

    assert '"checkout" >' in text, "the initial evidence must name checkout"
    assert '"setup" >' in text, "a setup-stage marker must precede Rust setup"
    assert "checkout|setup" in text, "the failure handler must label both stages"


def test_the_independent_fallback_runs_when_the_helper_fails() -> None:
    """An installed Cargo is not enough; the helper itself must succeed."""
    text = _script_text()

    assert "recorded=0" in text and "recorded=1" in text, text
    assert 'if [ "${recorded}" -ne 1 ]' in text, "the fallback must run on helper failure"


def test_benchmark_commands_are_locked() -> None:
    """A benchmark run must not update the workspace lockfile."""
    text = re.sub(r"\s+", " ", _script_text())

    assert text.count("cargo bench --locked -p chutoro-benches") >= 2, (
        "every measurement and comparison must pass --locked"
    )


def test_uncompared_identifiers_are_named_in_warnings() -> None:
    """A pass must still surface identifiers the lane did not compare."""
    text = _script_text()

    assert "new_unverified ids were not compared" in text
    assert "removed ids had no current data" in text


def test_evidence_lives_outside_the_reference_worktree() -> None:
    """Evidence must survive the worktree removal that follows the comparison."""
    text = _script_text()

    assert "RUNNER_TEMP}/bench-evidence/" in text, (
        "evidence must be written below RUNNER_TEMP"
    )
    assert "/tmp/chutoro-reference-" not in text, (
        "the reference worktree must not share the evidence directory"
    )


def test_no_reference_warns_without_a_substitute_measurement() -> None:
    """A shallow or root checkout must record an outcome, not fake a pass."""
    guard = [
        step
        for step in _steps()
        if "has_reference != 'true'" in str(step.get("if", ""))
    ]
    assert len(guard) == 1, "exactly one step owns the no-reference path"
    text = guard[0].get("run", "")

    assert "--no-reference" in text, "the warning path must record a reason"
    assert "exit 0" in text, "a missing reference is a warning, not a failure"
    assert "::warning::" in text, "the outcome must be visible in the run summary"
    assert "--save-baseline" not in text, (
        "a missing reference must not save a current-only baseline as a substitute"
    )


def test_a_pass_requires_classification() -> None:
    """A successful save or comparison is not a pass."""
    classify_steps = [
        step
        for step in _steps()
        if "Classify benchmark comparison" in step.get("name", "")
    ]
    assert len(classify_steps) == 1, "the lane must classify exactly once"
    script = classify_steps[0].get("run", "")
    assert "outcome=pass" in script, "only a classify result of pass is a success"

    for step in _steps():
        name = step.get("name", "")
        if "Save current baseline" in name or "Save reference baseline" in name:
            assert "outcome=pass" not in step.get("run", ""), name


def _classify_case_arms(script: str) -> dict[str, str]:
    """Split a shell ``case`` block into its labelled arms.

    The labels the workflow uses are exit statuses, so the mapping from a
    helper result to a job status is readable without running the script.
    """
    arms: dict[str, str] = {}
    pattern = re.compile(r"^\s*(\d+|\*)\)\n((?:.*\n)*?)\s*;;", re.M)
    for match in pattern.finditer(script):
        arms[match.group(1)] = match.group(2)
    return arms


def test_a_regression_fails_with_a_performance_message() -> None:
    """A regression is the only red the policy attributes to performance."""
    classify = [
        step.get("run", "")
        for step in _steps()
        if "Classify benchmark comparison" in step.get("name", "")
    ]
    assert len(classify) == 1
    arms = _classify_case_arms(classify[0])

    assert "::error::performance regression" in arms.get("1", ""), arms
    assert "exit 1" in arms.get("1", ""), "a regression must fail the step"


def test_the_job_status_policy_maps_every_helper_outcome() -> None:
    """Each documented outcome maps to the job status the policy states."""
    classify = [
        step.get("run", "")
        for step in _steps()
        if "Classify benchmark comparison" in step.get("name", "")
    ]
    assert len(classify) == 1
    script = classify[0]
    arms = _classify_case_arms(script)
    for label in ("0", "1", "3", "4", "*"):
        assert label in arms, f"the classifier has no arm for exit {label}"

    assert "outcome=pass" in arms["0"], arms["0"]
    assert "exit 1" in arms["1"], "a regression must fail the step"
    assert "::warning::" in arms["3"], "incompatible must warn"
    assert "::warning::" in arms["4"], "no_reference must warn"
    # Resolve incomplete status through its explicit arm when one exists,
    # otherwise through the wildcard, so an explicit `2)` arm that
    # succeeded cannot hide behind a failing wildcard.
    incomplete = arms.get("2", arms["*"])
    assert "exit 2" in incomplete, "incomplete evidence must fail the step"
    # A warning-only arm may omit an exit or exit zero, but a non-zero exit
    # there would fail the job despite the policy.
    for label in ("0", "3", "4"):
        exits = re.findall(r"\bexit\s+(\d+)", arms[label])
        assert all(code == "0" for code in exits), (label, arms[label])


def test_a_lane_defect_says_it_is_not_a_regression() -> None:
    """A broken lane must not read as a measured slowdown."""
    text = _script_text()

    assert "lane defect, not a performance regression" in text, (
        "broken evidence must be distinguishable from a regression"
    )


def test_evidence_upload_covers_every_stage_log() -> None:
    """The uploaded evidence must include both logs and every manifest."""
    uploads = [
        step
        for step in _steps()
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]

    assert len(uploads) == 1, "the lane uploads exactly one evidence artifact"
    upload = uploads[0]
    assert upload.get("if") == "always()", "evidence must be uploaded on failure"
    options = upload.get("with", {})
    assert options.get("if-no-files-found") == "error"
    assert int(options.get("retention-days", 0)) > 0, "retention must be explicit"
    path = options.get("path", "")
    # The upload must cover the evidence directory, not one file from it.
    assert path.rstrip("/").endswith(
        "/bench-evidence/${{ matrix.bench }}"
    ), path
    assert "*" not in path and not path.endswith((".json", ".log")), path


def test_failed_stage_is_recorded_in_the_verdict() -> None:
    """The failure handler must name the stage in the durable evidence."""
    text = _script_text()

    assert "--failed-stage" in text, "the verdict must record the failed stage"
    assert "current-stage" in text, "each step must publish the stage it owns"


def test_pull_request_path_coverage_is_preserved() -> None:
    """A helper change must still run the lane on a pull request."""
    text = read_workflow_text(_workflow_path())

    assert "'chutoro-test-support/**'" in text, (
        "the pull-request path filter must keep covering the helper"
    )


def _workflow_path() -> typ.Any:
    """Return the workflow file path."""
    from workflow_support import WORKFLOW_DIR

    return WORKFLOW_DIR / WORKFLOW


@pytest.mark.parametrize(
    ("feature", "expected"),
    [
        ("--load-baseline", "the comparison must load the measured current data"),
        ("--baseline ci-reference", "the comparison must name the reference baseline"),
        ("--save-baseline ci-current", "the current measurement is saved once"),
        ("--save-baseline ci-reference", "the reference measurement is saved once"),
    ],
)
def test_criterion_flags_are_present(feature: str, expected: str) -> None:
    """The comparison must not measure again."""
    text = re.sub(r"\s+", " ", _script_text())

    assert feature in text, expected


def test_the_comparison_selects_both_baselines_and_the_filter() -> None:
    """The comparison loads the measured data and names the reference once."""
    compare_steps = [
        step
        for step in _steps()
        if "Compare current against reference baseline" in step.get("name", "")
    ]
    assert len(compare_steps) == 1, "the lane compares in exactly one step"
    script = compare_steps[0].get("run", "")

    for flag in (
        "--load-baseline ci-current",
        "--baseline ci-reference",
        "--noplot",
        "--color never",
    ):
        assert flag in script, f"the comparison must pass {flag}"
    assert "filter.txt" in script, "the comparison must use the emitted filter"
    assert "--exact" not in script, "an exact filter would select nothing"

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

