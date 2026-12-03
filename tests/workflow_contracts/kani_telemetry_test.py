"""Contract-test the Kani gate's telemetry exemption.

The Kani job must stay intolerant so a failed proof cannot report a green
required context, while telemetry steps must run on ``always()`` and tolerate
failure. This module owns that boundary and the two human disk readings the
shape argument depends on. The rest of the Kani workflow contract stays in
``kani_pr_test``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
import yaml

from kani_pr_test import WORKFLOW_PATH, _kani_job, _steps


@pytest.fixture(scope="module")
def workflow() -> dict[str, object]:
    """Parse the Kani workflow once for the telemetry tests."""
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _normalised(condition: object) -> str | None:
    """Return a step condition with the expression wrapper removed."""
    if not isinstance(condition, str):
        return None
    return condition.strip().removeprefix("${{").removesuffix("}}").strip()


#: The complete scripts a Kani telemetry step may run. A step that also runs
#: an install or a proof command is not telemetry-only and stays under the
#: tolerance rule.
KANI_TELEMETRY_COMMANDS = frozenset(
    {
        "scripts/ci-telemetry.sh disk after-install",
        "scripts/ci-telemetry.sh disk after-suite",
        "scripts/ci-telemetry.sh finalize",
    }
)

#: The disk checkpoints the Kani lane records. Each must carry the tolerance
#: obligations `_is_telemetry_step` exempts it from.
KANI_DISK_COMMANDS = (
    "scripts/ci-telemetry.sh disk after-install",
    "scripts/ci-telemetry.sh disk after-suite",
)


def _is_telemetry_step(step: dict[str, object]) -> bool:
    """Return whether a step only records or uploads lane telemetry.

    Telemetry is required never to fail a lane, so its steps set
    `continue-on-error` and run on `always()`. That tolerance must not extend
    to a proof step or to a mixed setup step: the script must be exactly one
    permitted telemetry command, or the step must be the artefact upload.
    """
    run = step.get("run")
    if isinstance(run, str) and run.strip() in KANI_TELEMETRY_COMMANDS:
        return True
    return _is_telemetry_upload(step)


def _is_telemetry_upload(step: dict[str, object]) -> bool:
    """Return whether a step uploads the telemetry artefact."""
    uses = step.get("uses")
    if not isinstance(uses, str):
        return False
    if not uses.startswith("actions/upload-artifact@"):
        return False
    name = step.get("name")
    return isinstance(name, str) and "telemetry" in name.lower()


def test_a_mixed_setup_step_is_not_exempt() -> None:
    """A step that runs anything beside telemetry stays under the rule."""
    step = {"run": "make install\nscripts/ci-telemetry.sh finalize"}
    assert not _is_telemetry_step(step)


def test_the_kani_job_has_no_tolerance(workflow: dict[str, object]) -> None:
    """Neither the job nor a proof step carries a condition or a tolerance.

    An `if:` on the job or on setup, install or verification would let the run
    finish without verifying anything while the required context still
    reported a conclusion. The job is the check, so it runs whole.

    Telemetry steps are the one exemption: they must run on `always()` and
    tolerate failure so a broken measurement never fails the lane. The
    exemption is limited to steps that invoke the telemetry script or upload
    its artefact, which a proof step never does.
    """
    job = _kani_job(workflow)
    gated = [key for key in ("if", "continue-on-error") if key in job]
    assert not gated, (
        "jobs.kani must carry no condition and no tolerance, got "
        f"{ {key: job.get(key) for key in gated}!r}"
    )
    # `continue-on-error` marks the run's conclusion as success while the step
    # itself failed, which is a green required context over a broken proof.
    tolerant = [
        step.get("name")
        for step in _steps(workflow)
        if step.get("continue-on-error") is not None and not _is_telemetry_step(step)
    ]
    assert not tolerant, (
        "no proof step of the Kani gate may set continue-on-error; a failed "
        f"proof must fail the job. Found {tolerant!r}"
    )


def test_the_kani_job_closes_with_the_disk_reading(
    workflow: dict[str, object],
) -> None:
    """The closing disk reading is the only non-telemetry conditional step.

    `always()` is allowed on the disk reading that closes the job, so a failed
    suite still records its headroom, and on telemetry steps. Anywhere else it
    could run a step after an earlier failure or during cancellation.
    Identifying the step by position rather than by accepting any `always()`
    is what keeps checkout from acquiring one unnoticed.
    """
    steps = _steps(workflow)
    closing = len(steps) - 1
    assert closing >= 0 and steps[closing].get("run") == "df -h .", (
        "the job must end with the disk reading, got "
        f"{steps[closing].get('run') if closing >= 0 else None!r}"
    )
    conditional = [
        (step.get("name"), step.get("if"))
        for index, step in enumerate(steps)
        if "if" in step
        and not _is_telemetry_step(step)
        and (_normalised(step.get("if")) != "always()" or index != closing)
    ]
    assert not conditional, (
        "no setup, install or verification step may be conditional; the disk "
        "reading closing the job and the telemetry steps are the only "
        f"exceptions. Found {conditional!r}"
    )


@pytest.mark.parametrize("command", KANI_DISK_COMMANDS)
def test_a_telemetry_disk_checkpoint_is_tolerant(
    workflow: dict[str, object], command: str
) -> None:
    """A disk checkpoint runs on `always()` and tolerates failure.

    `_is_telemetry_step` exempts a disk step from the condition and tolerance
    rules, so without this test a disk step could lose both obligations and
    still pass the exclusion checks. A broken measurement must never decide
    the proof gate, and headroom must still be recorded after a failed step.
    """
    matches = [step for step in _steps(workflow) if step.get("run") == command]
    assert len(matches) == 1, f"expected one {command!r} step, got {matches!r}"
    step = matches[0]
    assert _normalised(step.get("if")) == "always()", (
        f"{command!r} must record headroom even after an earlier failure"
    )
    assert step.get("continue-on-error") is True, (
        f"{command!r} must never fail the Kani lane"
    )


def test_the_proof_step_stays_intolerant(workflow: dict[str, object]) -> None:
    """The telemetry exemption must never cover the command that proves.

    `_is_telemetry_step` is what widens the tolerance rule. This test pins
    the one step it must never match, so a future rename that makes the proof
    step look like telemetry fails here rather than silently weakening the
    required gate.
    """
    proof = [step for step in _steps(workflow) if step.get("run") == "make kani"]
    assert len(proof) == 1, f"expected one 'make kani' step, got {proof!r}"
    step = proof[0]
    assert "continue-on-error" not in step, (
        "the Kani proof step must not tolerate failure"
    )
    assert "if" not in step, "the Kani proof step must run unconditionally"
    assert not _is_telemetry_step(step), (
        "the telemetry exemption must not match the proof step"
    )


