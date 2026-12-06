"""Contract-test the default-branch telemetry collector.

The collector is the one component that can write to a long-lived branch, so
its shape is held deliberately narrow: hosted runners, empty top-level
permissions, one read-only collect job, one write-only publish job, a
default-branch checkout, and no reference to the event head. It must also
publish one idempotent file per run attempt and gate reconciliation on the
missing-record report.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import re
import typing as typ

from ci_telemetry_support import (
    COLLECT_SCRIPT_PATH,
    COLLECTOR_NAME,
    COLLECTOR_PATH,
    COLLECTOR_SCRIPT_PATHS,
    INVENTORY,
    MAKEFILE_PATH,
    PUBLISH_SCRIPT_PATH,
    SELECT_RUNS_SCRIPT_PATH,
)
from workflow_support import (
    job,
    jobs,
    load_workflow,
    run_script,
    runner_labels,
    steps,
    triggers,
    uses_reference,
)

#: Words that would execute downloaded content if handed a file to run.
INTERPRETER_COMMANDS = frozenset(
    {
        ".",
        "bash",
        "dash",
        "eval",
        "exec",
        "ksh",
        "node",
        "perl",
        "pwsh",
        "python",
        "python3",
        "ruby",
        "sh",
        "source",
        "zsh",
    }
)

#: Shell keywords that may precede the executable in a compound command.
SHELL_KEYWORDS = frozenset(
    {"do", "done", "elif", "else", "fi", "for", "if", "then", "until", "while"}
)

#: Scripts the collector may run through an interpreter on purpose.
TRUSTED_INTERPRETER_SCRIPTS = frozenset({"scripts/ci-telemetry-extract.py"})


def _is_assignment(token: str) -> bool:
    """Return whether a token is a leading shell variable assignment."""
    return "=" in token and not token.startswith(("$", "("))


def _is_prefix_token(token: str) -> bool:
    """Return whether a token is a shell keyword or an assignment."""
    return token in SHELL_KEYWORDS or _is_assignment(token)


def _skip_prefix_tokens(tokens: list[str]) -> list[str]:
    """Drop shell keywords and environment assignments before the command."""
    index = 0
    while index < len(tokens):
        if not _is_prefix_token(tokens[index]):
            return tokens[index:]
        index += 1
    return []


def _command_pair(tokens: list[str]) -> tuple[str, str]:
    """Return the command word and its first argument."""
    command = tokens[0].strip("'\"").removeprefix("./")
    argument = tokens[1].strip("'\"") if len(tokens) > 1 else ""
    return command, argument


def _command_words(line: str) -> list[tuple[str, str]]:
    """Return the first word and argument of each simple command on a line.

    The split treats command substitutions as their own command position, so
    an interpreter hidden inside ``$(...)`` is still seen. Words in an echo
    message are not command positions and are not returned.
    """
    words = []
    for segment in re.split(r"\|\||&&|[|;]|\$\(", line):
        tokens = segment.strip(" \t()").split()
        if not tokens or tokens[0].startswith("#"):
            continue
        tokens = _skip_prefix_tokens(tokens)
        if tokens:
            words.append(_command_pair(tokens))
    return words


def _script_lines(workflow: dict[str, typ.Any]) -> list[tuple[str, object, str]]:
    """Return every (job, step name, line) the collector executes.

    The workflow delegates its collection and publication programs to
    ``scripts/ci-telemetry-*.sh``, so the scan must follow those files as
    well as the inline steps. Otherwise moving a command out of the workflow
    would silently remove it from the downloaded-content check.
    """
    lines = []
    for name, definition in jobs(workflow).items():
        for step in steps(definition):
            for line in run_script(step).splitlines():
                lines.append((name, step.get("name"), line))
    for path in COLLECTOR_SCRIPT_PATHS:
        for line in path.read_text(encoding="utf-8").splitlines():
            lines.append((path.name, path.name, line))
    return lines


def test_collector_triggers_and_workflow_names() -> None:
    """The collector runs for completed inventoried workflows and a cron."""
    workflow = load_workflow(COLLECTOR_NAME)
    declared = triggers(workflow)
    workflow_run = declared.get("workflow_run")
    assert isinstance(workflow_run, dict), "workflow_run must be a mapping"
    assert workflow_run.get("types") == ["completed"], (
        "the collector must run when a workflow completes"
    )
    expected_names = {entry["name"] for entry in INVENTORY["workflow"]}
    assert set(workflow_run.get("workflows", [])) == expected_names, (
        "the collector's workflow_run list must match the inventory names"
    )
    schedule = declared.get("schedule")
    assert isinstance(schedule, list), "the collector must declare a schedule list"
    assert schedule, "the collector must declare a cron entry"
    minute = str(schedule[0].get("cron", "")).split()[0]
    assert minute.isdigit(), "the cron minute must be numeric"
    assert minute != "0", (
        "reconciliation must run off the hour so it does not race the estate"
    )
    dispatch = declared.get("workflow_dispatch")
    assert isinstance(dispatch, dict), "the collector must be dispatchable"
    inputs = dispatch.get("inputs", {})
    assert inputs.get("window_hours", {}).get("default") == "48", (
        "dispatch must default to a 48-hour reconciliation window"
    )
    assert "run_id" in inputs, "dispatch must accept one run id"


def test_collector_uses_hosted_runners_and_least_privilege() -> None:
    """A collector must never become a paid lane or hold more than it needs."""
    workflow = load_workflow(COLLECTOR_NAME)
    assert workflow.get("permissions") == {}, (
        "the collector must grant nothing at the workflow level"
    )
    definitions = jobs(workflow)
    assert set(definitions) == {"collect", "publish"}, (
        "the collector must keep exactly one collect and one publish job"
    )
    for name, definition in definitions.items():
        assert runner_labels(definition) == ["ubuntu-latest"], (
            f"collector job {name} must stay on GitHub-hosted runners"
        )
    collect_permissions = definitions["collect"].get("permissions")
    assert isinstance(collect_permissions, dict), (
        "the collect job must declare its permissions"
    )
    assert collect_permissions == {"actions": "read", "contents": "read"}, (
        "the collect job must only read actions and contents"
    )
    publish_permissions = definitions["publish"].get("permissions")
    assert isinstance(publish_permissions, dict), (
        "the publish job must declare its permissions"
    )
    assert publish_permissions == {"contents": "write"}, (
        "the publish job must only write contents"
    )


def test_collector_checks_out_only_the_default_branch() -> None:
    """The event head is untrusted and must never be checked out."""
    workflow = load_workflow(COLLECTOR_NAME)
    checkout = "${{ github.event.repository.default_branch }}"
    for name, definition in jobs(workflow).items():
        for step in steps(definition):
            if not uses_reference(step).startswith("actions/checkout@"):
                continue
            with_block = step.get("with", {})
            assert isinstance(with_block, dict), (
                f"collector job {name} checkout must declare its inputs"
            )
            assert with_block.get("ref") == checkout, (
                f"collector job {name} must check out the default branch"
            )
    raw = COLLECTOR_PATH.read_text(encoding="utf-8")
    for forbidden in ("head_sha", "head_branch", "workflow_run.head"):
        assert forbidden not in raw, f"the collector must not reference {forbidden!r}"


def _assert_collection_evidence(source_environment: str, collect_scripts: str) -> None:
    """The collect job must use attempt endpoints and bound the rollout."""
    assert "github.event.workflow_run.run_attempt" in source_environment, (
        "the source environment must carry the completed attempt"
    )
    assert "/attempts/$attempt" in collect_scripts, (
        "collection must use the attempt-specific run endpoint"
    )
    assert "/attempts/$attempt/jobs" in collect_scripts, (
        "collection must use the attempt-specific jobs endpoint"
    )
    assert "ENFORCE_SINCE" in collect_scripts, (
        "collection must apply the rollout bound"
    )
    assert "is not complete; deferring" in collect_scripts, (
        "an incomplete attempt must be deferred, not recorded"
    )
    assert "could not be normalized" in collect_scripts, (
        "a normalization failure must be reported"
    )
    assert "runs/$run_id/$attempt.jsonl" in collect_scripts, (
        "collection must write one file per attempt"
    )
    assert "MAX_ARTEFACTS_PER_ATTEMPT" in collect_scripts, (
        "collection must bound the artefact count"
    )
    assert "MAX_EXTRACTED_BYTES" in collect_scripts, (
        "collection must bound the aggregate extracted bytes"
    )
    assert "du -sb" in collect_scripts, (
        "collection must measure each extracted artefact"
    )
    assert 'rm -rf "$attempt_input"' in collect_scripts, (
        "collection must release an attempt's extracted input"
    )
    assert 'startswith(\\"ci-telemetry-\\")' in collect_scripts, (
        "artefact selection must stay inside the telemetry namespace"
    )
    assert "/actions/workflows/$workflow/runs" in collect_scripts, (
        "reconciliation must search each inventoried workflow separately"
    )
    assert ">= 1000" in collect_scripts, (
        "a saturated run search must fail instead of omitting runs"
    )


def _assert_publish_evidence(publish_scripts: str) -> None:
    """The publish job must merge, recompute health, and push the branch."""
    assert "health/latest.json" in publish_scripts, (
        "publication must update the latest health summary"
    )
    assert "-name '*-*.json'" in publish_scripts, (
        "the latest health summary must be selected by attempt identifier"
    )
    assert "HEAD:refs/heads/$branch" in publish_scripts, (
        "publication must push the telemetry branch"
    )
    assert "missing.txt" in publish_scripts, (
        "the final gate must report the missing rows"
    )
    assert "reconciliation.txt" in publish_scripts, (
        "the final gate must read the reconciliation rows"
    )
    assert "PRUNE" in publish_scripts, "publication must honour the prune output"
    assert "merge_records" in publish_scripts, (
        "publication must merge recovered lanes"
    )
    assert "health --records" in publish_scripts, (
        "publication must recompute health from records"
    )
    assert "completed-with-record" in publish_scripts, (
        "publication must preserve valid lanes"
    )
    assert "180 days" in publish_scripts, "publication must prune after 180 days"
    assert "ci-telemetry-binary" in COLLECTOR_PATH.read_text(encoding="utf-8"), (
        "publication must reuse the collector binary"
    )


def _assert_failure_reporting(collect_scripts: str, publish_scripts: str) -> None:
    """A normalization failure must fail the run even with no collection."""
    collect_outputs = job(COLLECTOR_NAME, "collect").get("outputs", {})
    assert collect_outputs.get("failed") == "${{ steps.collect.outputs.failed }}", (
        "the collect job must export its normalization-failure count"
    )
    assert "failed=$failed" in collect_scripts, (
        "collection must count a failed normalization"
    )
    assert "FAILED" in publish_scripts, (
        "publication must read the failure count"
    )
    assert "health --fail-on-missing" in publish_scripts, (
        "the final gate must judge the merged records, not the single "
        "collection that observed them"
    )
    publish_condition = str(job(COLLECTOR_NAME, "publish").get("if", ""))
    assert "failed" in publish_condition, (
        "a collection failure must run the publish job that reports it, even "
        "when no attempt was collected"
    )
    assert "prune" in publish_condition, (
        "publishing must still run for a reconciliation with no new runs, so "
        "expired records are pruned"
    )


def test_collector_publishes_one_file_per_attempt_and_gates_reconciliation() -> None:
    """Publication is idempotent per attempt and reconciliation can fail."""
    collect_steps = steps(job(COLLECTOR_NAME, "collect"))
    collect_scripts = "\n".join(
        [run_script(step) for step in collect_steps]
        + [
            SELECT_RUNS_SCRIPT_PATH.read_text(encoding="utf-8"),
            COLLECT_SCRIPT_PATH.read_text(encoding="utf-8"),
        ]
    )
    source_environment = "\n".join(str(step.get("env", {})) for step in collect_steps)
    publish_scripts = "\n".join(
        [run_script(step) for step in steps(job(COLLECTOR_NAME, "publish"))]
        + [PUBLISH_SCRIPT_PATH.read_text(encoding="utf-8")]
    )
    _assert_collection_evidence(source_environment, collect_scripts)
    _assert_publish_evidence(publish_scripts)
    _assert_failure_reporting(collect_scripts, publish_scripts)


def test_the_collector_delegates_its_shell_to_scripts() -> None:
    """The workflow is a thin orchestration file, not a shell program."""
    text = COLLECTOR_PATH.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 400, (
        "the collector workflow must stay within the repository's 400-line limit"
    )
    collect_scripts = "\n".join(
        run_script(step) for step in steps(job(COLLECTOR_NAME, "collect"))
    )
    publish_scripts = "\n".join(
        run_script(step) for step in steps(job(COLLECTOR_NAME, "publish"))
    )
    assert "scripts/ci-telemetry-select-runs.sh" in collect_scripts, (
        "the collect job must delegate source selection"
    )
    assert "scripts/ci-telemetry-collect.sh" in collect_scripts, (
        "the collect job must delegate attempt collection"
    )
    assert "scripts/ci-telemetry-publish.sh" in publish_scripts, (
        "the publish job must delegate publication"
    )
    for path in COLLECTOR_SCRIPT_PATHS:
        assert path.is_file(), f"{path.name} must exist"
        assert os.access(path, os.X_OK), (
            f"{path.name} is invoked directly and must be executable"
        )


def test_the_collector_installs_mold_before_building() -> None:
    """The Linux rustflags link with mold, so the build needs the installer."""
    definition = job(COLLECTOR_NAME, "collect")
    installs = [
        index
        for index, step in enumerate(steps(definition))
        if "scripts/install-mold.sh" in run_script(step)
    ]
    builds = [
        index
        for index, step in enumerate(steps(definition))
        if "cargo build" in run_script(step)
    ]
    assert len(installs) == 1, f"expected one mold install, found {installs!r}"
    assert len(builds) == 1, f"expected one collector build, found {builds!r}"
    assert installs[0] < builds[0], (
        "the collector build must run after the pinned mold installer"
    )


def test_the_collector_downloads_artifacts_without_executing_them() -> None:
    """No collector command may hand downloaded content to an interpreter."""
    workflow = load_workflow(COLLECTOR_NAME)
    scripts = "\n".join(
        [
            run_script(step)
            for definition in jobs(workflow).values()
            for step in steps(definition)
        ]
        + [path.read_text(encoding="utf-8") for path in COLLECTOR_SCRIPT_PATHS]
    )
    assert "gh api" in scripts, "the collector must download artefacts"
    assert "ci-telemetry-extract.py" in scripts, (
        "artefacts must be extracted within bounds"
    )
    assert "MAX_ARCHIVE_BYTES" in scripts, (
        "the compressed archive download must be bounded"
    )
    assert "stat -c %s" in scripts, (
        "the archive size must be checked before extraction"
    )
    assert "gh run download" not in scripts, (
        "gh run download extracts without an expanded-size bound"
    )
    for name, step_name, line in _script_lines(workflow):
        for command, argument in _command_words(line):
            if command not in INTERPRETER_COMMANDS:
                continue
            assert argument in TRUSTED_INTERPRETER_SCRIPTS, (
                f"collector job {name} step {step_name!r} may execute "
                f"downloaded content with {command!r}: {line.strip()!r}"
            )


def test_the_series_target_reads_the_published_branch() -> None:
    """The maintainer-facing query must be a Make target, not a hand command."""
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    assert "ci-telemetry-series:" in text, "the series query must be a Make target"
    assert "series --dir" in text, "the target must invoke the series command"
    assert "CI_TELEMETRY_WINDOW" in text, "the target must expose the query window"