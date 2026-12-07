"""Contract-test the CI jobs that carry the resource sampler.

Right-sizing a runner needs the peak memory the job reached and the low-water
disk mark, and neither appears in the job's ordinary output. ``build-test`` and
``coverage-upload`` therefore bracket their work with
``scripts/ci-resource-sampler.sh``, which samples every fifteen seconds and
reports even when the job fails. The benchmark jobs deliberately do not carry
it: the sampler wakes on a timer, and a job whose output is a timing must not
take that interference.

The script's readings are exercised separately in
``resource_sampler_script_test``, because a summary that reports an idle run
would satisfy every wiring assertion while answering no question.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os

import pytest
from resource_sampler_support import (
    BENCHMARK_WORKFLOW,
    CHECKOUT,
    REPORT_STEP,
    SCRIPT,
    START_STEP,
    SAMPLED_JOBS,
)
from workflow_support import (
    job,
    jobs,
    load_workflow,
    run_script,
    steps,
    workflow_names,
)


def _step_index(definition: dict[str, object], name: str) -> int:
    """Return the index of the step named ``name``.

    Raises
    ------
    AssertionError
        If the job declares no such step, which is the failure the contract
        is there to report by name.
    """
    for index, step in enumerate(steps(definition)):
        if step.get("name") == name:
            return index
    message = f"no step named {name!r}"
    raise AssertionError(message)


def _checkout_index(definition: dict[str, object]) -> int:
    """Return the index of the job's checkout step."""
    for index, step in enumerate(steps(definition)):
        if str(step.get("uses", "")).startswith(CHECKOUT):
            return index
    message = "the job has no checkout step"
    raise AssertionError(message)


def _report_condition(step: dict[str, object]) -> str:
    """Return a step's ``if`` expression without the ``${{ }}`` wrapper.

    Normalizing lets the contract accept both spellings while rejecting a
    condition that still requires success, such as
    ``${{ always() && success() }}``. Reporting the raw expression would let
    that condition pass a substring check.
    """
    condition = str(step.get("if", "")).strip()
    if condition.startswith("${{") and condition.endswith("}}"):
        condition = condition[3:-2].strip()
    return condition


def test_report_condition_normalises_expression_wrappers() -> None:
    """Both unconditional spellings pass; a success conjunct does not."""
    assert _report_condition({"if": "always()"}) == "always()"
    assert _report_condition({"if": "${{ always() }}"}) == "always()"
    assert _report_condition({"if": "${{ always() && success() }}"}) != "always()"


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_sampler_starts_right_after_checkout(
    workflow_name: str, job_name: str
) -> None:
    """Measure from the first work the job does, not from the middle of it.

    The script lives in the repository, so the checkout has to precede it.
    Starting immediately afterwards keeps setup, lint and the build inside the
    measurement, which is what a shape decision has to account for.
    """
    definition = job(workflow_name, job_name)
    start_at = _step_index(definition, START_STEP)
    checkout_at = _checkout_index(definition)
    assert start_at == checkout_at + 1, (
        f"{workflow_name}:{job_name} must start the sampler immediately after "
        f"checkout; found checkout={checkout_at}, start={start_at}"
    )
    script = run_script(steps(definition)[start_at])
    assert "scripts/ci-resource-sampler.sh start" in script, (
        f"{workflow_name}:{job_name} has a {START_STEP!r} step that does not "
        "run the repository sampler, so it measures nothing"
    )


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_sampler_runs_every_fifteen_seconds(
    workflow_name: str, job_name: str
) -> None:
    """A coarser interval can miss the spike a resize decision depends on."""
    definition = job(workflow_name, job_name)
    start = steps(definition)[_step_index(definition, START_STEP)]
    environment = start.get("env")
    assert isinstance(environment, dict), (
        f"{workflow_name}:{job_name} must state the sampler interval"
    )
    assert environment.get("SAMPLER_INTERVAL_SECONDS") == "15", (
        f"{workflow_name}:{job_name} must sample every fifteen seconds"
    )


@pytest.mark.parametrize(("workflow_name", "job_name"), SAMPLED_JOBS)
def test_the_report_is_last_and_runs_after_a_failure(
    workflow_name: str, job_name: str
) -> None:
    """The peak must cover the whole job, including the step that killed it.

    A success-only report loses the measurement in exactly the case that would
    explain the failure, and a report placed before the cache save leaves the
    save itself unsampled.
    """
    definition = job(workflow_name, job_name)
    definition_steps = steps(definition)
    report_at = _step_index(definition, REPORT_STEP)
    assert report_at == len(definition_steps) - 1, (
        f"{workflow_name}:{job_name} must report the peaks last; found "
        f"{len(definition_steps) - 1 - report_at} step(s) after the report"
    )
    assert report_at > _step_index(definition, START_STEP), (
        f"{workflow_name}:{job_name} reports the sampler before starting it"
    )
    report = definition_steps[report_at]
    condition = _report_condition(report)
    assert condition == "always()", (
        f"{workflow_name}:{job_name} must report unconditionally; found "
        f"{condition!r}, which still skips a failed run"
    )
    assert "scripts/ci-resource-sampler.sh report" in run_script(report), (
        f"{workflow_name}:{job_name} must report through the repository sampler"
    )


def test_only_the_named_jobs_call_the_sampler() -> None:
    """The guide names the permitted call sites; hold every workflow to it."""
    allowed = set(SAMPLED_JOBS)
    callers = {
        (workflow_name, job_name)
        for workflow_name in workflow_names()
        for job_name, definition in jobs(load_workflow(workflow_name)).items()
        if any(
            "ci-resource-sampler" in run_script(step) for step in steps(definition)
        )
    }
    assert callers == allowed, (
        "the sampler's callers must be exactly the jobs the guide names; "
        f"found {sorted(callers)}, expected {sorted(allowed)}"
    )


def test_benchmark_jobs_do_not_carry_the_sampler() -> None:
    """A sampler that wakes on a timer has no place in a timing."""
    for job_name, definition in jobs(load_workflow(BENCHMARK_WORKFLOW)).items():
        for step in steps(definition):
            assert "ci-resource-sampler" not in run_script(step), (
                f"{BENCHMARK_WORKFLOW}:{job_name} carries the resource "
                "sampler, whose periodic wake would disturb the measurement"
            )


def test_the_sampler_script_is_executable() -> None:
    """A step that invokes the script directly needs the execute bit."""
    assert SCRIPT.is_file(), f"{SCRIPT} must exist"
    assert os.access(SCRIPT, os.X_OK), f"{SCRIPT} must be executable"