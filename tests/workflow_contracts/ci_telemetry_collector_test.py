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

from ci_telemetry_support import (
    COLLECTOR_NAME,
    COLLECTOR_PATH,
    INVENTORY,
    MAKEFILE_PATH,
)
from workflow_support import (
    job,
    jobs,
    load_workflow,
    runner_labels,
    run_script,
    steps,
    triggers,
    uses_reference,
)


def test_collector_triggers_and_workflow_names() -> None:
    """The collector runs for completed inventoried workflows and a cron."""
    workflow = load_workflow(COLLECTOR_NAME)
    declared = triggers(workflow)
    workflow_run = declared.get("workflow_run")
    assert isinstance(workflow_run, dict)
    assert workflow_run.get("types") == ["completed"]
    expected_names = {entry["name"] for entry in INVENTORY["workflow"]}
    assert set(workflow_run.get("workflows", [])) == expected_names, (
        "the collector's workflow_run list must match the inventory names"
    )
    schedule = declared.get("schedule")
    assert isinstance(schedule, list) and schedule
    minute = str(schedule[0].get("cron", "")).split()[0]
    assert minute.isdigit() and minute != "0", (
        "reconciliation must run off the hour so it does not race the estate"
    )
    dispatch = declared.get("workflow_dispatch")
    assert isinstance(dispatch, dict)
    inputs = dispatch.get("inputs", {})
    assert inputs.get("window_hours", {}).get("default") == "48"
    assert "run_id" in inputs


def test_collector_uses_hosted_runners_and_least_privilege() -> None:
    """A collector must never become a paid lane or hold more than it needs."""
    workflow = load_workflow(COLLECTOR_NAME)
    assert workflow.get("permissions") == {}, (
        "the collector must grant nothing at the workflow level"
    )
    definitions = jobs(workflow)
    assert set(definitions) == {"collect", "publish"}
    for name, definition in definitions.items():
        assert runner_labels(definition) == ["ubuntu-latest"], (
            f"collector job {name} must stay on GitHub-hosted runners"
        )
    assert definitions["collect"].get("permissions") == {
        "actions": "read",
        "contents": "read",
    }
    assert definitions["publish"].get("permissions") == {"contents": "write"}


def test_collector_checks_out_only_the_default_branch() -> None:
    """The event head is untrusted and must never be checked out."""
    workflow = load_workflow(COLLECTOR_NAME)
    checkout = "${{ github.event.repository.default_branch }}"
    for name, definition in jobs(workflow).items():
        for step in steps(definition):
            if not uses_reference(step).startswith("actions/checkout@"):
                continue
            with_block = step.get("with", {})
            assert isinstance(with_block, dict)
            assert with_block.get("ref") == checkout, (
                f"collector job {name} must check out the default branch"
            )
    raw = COLLECTOR_PATH.read_text(encoding="utf-8")
    for forbidden in ("head_sha", "head_branch", "workflow_run.head"):
        assert forbidden not in raw, f"the collector must not reference {forbidden!r}"


def test_collector_publishes_one_file_per_attempt_and_gates_reconciliation() -> None:
    """Publication is idempotent per attempt and reconciliation can fail."""
    workflow = load_workflow(COLLECTOR_NAME)
    collect_steps = steps(job(COLLECTOR_NAME, "collect"))
    collect_scripts = "\n".join(run_script(step) for step in collect_steps)
    source_environment = "\n".join(str(step.get("env", {})) for step in collect_steps)
    publish_scripts = "\n".join(
        run_script(step) for step in steps(job(COLLECTOR_NAME, "publish"))
    )
    assert "github.event.workflow_run.run_attempt" in source_environment
    assert "/attempts/$attempt" in collect_scripts
    assert "/attempts/$attempt/jobs" in collect_scripts
    assert "ENFORCE_SINCE" in collect_scripts
    assert "is not complete; deferring" in collect_scripts
    assert "could not be normalized" in collect_scripts
    assert "runs/$run_id/$attempt.jsonl" in collect_scripts
    assert "health/latest.json" in publish_scripts
    assert "-name '*-*.json'" in publish_scripts
    assert "HEAD:refs/heads/$branch" in publish_scripts
    assert "missing.txt" in publish_scripts
    assert "reconciliation.txt" in publish_scripts
    assert "PRUNE" in publish_scripts
    assert "merge_records" in publish_scripts
    assert "health --records" in publish_scripts
    assert "completed-with-record" in publish_scripts
    assert "180 days" in publish_scripts
    assert "ci-telemetry-binary" in COLLECTOR_PATH.read_text(encoding="utf-8")
    # A normalize failure must fail the collector even when no attempt was
    # collected; otherwise a skipped publish job hides it.
    collect_outputs = job(COLLECTOR_NAME, "collect").get("outputs", {})
    assert collect_outputs.get("failed") == "${{ steps.collect.outputs.failed }}"
    assert "failed=$failed" in collect_scripts
    assert "FAILED" in publish_scripts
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
    """The workflow downloads artefacts and hands paths to the parser."""
    workflow = load_workflow(COLLECTOR_NAME)
    scripts = "\n".join(
        run_script(step)
        for definition in jobs(workflow).values()
        for step in steps(definition)
    )
    assert "gh run download" in scripts
    assert "--artifacts" in scripts
    # A download must feed the parser, not a shell interpreter.
    for line in scripts.splitlines():
        stripped = line.strip()
        if "artifacts" not in stripped:
            continue
        assert not stripped.startswith(("bash ", "sh ", "source ", ". ")), (
            f"the collector must not execute artefact content: {stripped!r}"
        )


def test_the_series_target_reads_the_published_branch() -> None:
    """The maintainer-facing query must be a Make target, not a hand command."""
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    assert "ci-telemetry-series:" in text
    assert "series --dir" in text
    assert "CI_TELEMETRY_WINDOW" in text