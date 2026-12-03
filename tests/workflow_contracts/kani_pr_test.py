"""Contract tests for the pull-request Kani gate workflow.

The workflow is declarative configuration: it decides when the Kani gate
runs, what the checkout may do with the workflow token, which steps can be
skipped, and which Kani version verifies the proofs. These tests parse the
workflow with PyYAML and pin that contract, so drift (reintroducing a path
filter, making a step conditional, unpinning an action or the verifier,
widening permissions, or dropping the gating step) fails CI on the pull
request that introduces it.

The `kani` job is a required status check, so the first property is that it
reports at all: a `paths` filter would leave the context absent on a pull
request that changes what the proof build compiles without matching a listed
path, and a job-level or step-level condition could do the same.

These tests assert shapes and relationships, never specific pinned values.
Restating a pin in a test only duplicates the thing that changes, so a routine
bump fails the build for no defect. Accordingly: action pins are checked for
shape (a 40-hex commit SHA on the correct action path) and for cross-workflow
consistency in ``action_pins_test``; and the verifier version is checked only
for the workflow deriving it from ``tools/kani/VERSION`` -- the single source
of truth also read by the Makefile and by ``prover-tools kani install``.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "kani-pr.yml"
NIGHTLY_PATH = REPO_ROOT / ".github" / "workflows" / "nightly-kani.yml"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
#: Single source of truth for the pinned Kani verifier version.
KANI_VERSION_PATH = REPO_ROOT / "tools" / "kani" / "VERSION"
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
CHECKOUT_RE = re.compile(r"^actions/checkout@[0-9a-f]{40}$")
SETUP_RUST_RE = re.compile(
    r"^leynos/shared-actions/\.github/actions/setup-rust@[0-9a-f]{40}$"
)


@pytest.mark.parametrize("version", ("1.2", "1.2.3.4", "1..2", "1.2.x"))
def test_makefile_rejects_invalid_kani_versions(tmp_path: Path, version: str) -> None:
    """The Makefile must reject malformed pins before constructing Kani paths."""
    version_file = tmp_path / "VERSION"
    version_file.write_text(f"{version}\n", encoding="utf-8")

    completed = subprocess.run(
        [
            "make",
            "--no-print-directory",
            f"KANI_VERSION_FILE={version_file}",
            "KANI_VERSION=99.99.99",
            "help",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode != 0
    assert "KANI_VERSION must be MAJOR.MINOR.PATCH" in completed.stderr



@pytest.fixture(scope="module")
def workflow() -> dict[str, object]:
    """Parse the workflow file once for every contract test."""
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _triggers(workflow: dict[str, object]) -> dict[str, object]:
    """Return the ``on:`` mapping (PyYAML parses the bare key as True)."""
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), "the workflow must declare an on: mapping"
    return triggers


def _kani_job(workflow: dict[str, object]) -> dict[str, object]:
    """Return the single gating job."""
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict), "the workflow must declare a jobs mapping"
    assert list(jobs) == ["kani"], (
        f"expected a single job named 'kani', found {sorted(jobs)}"
    )
    return jobs["kani"]


def _steps(workflow: dict[str, object]) -> list[dict[str, object]]:
    """Return the gating job's step list."""
    steps = _kani_job(workflow).get("steps")
    assert isinstance(steps, list) and steps, "jobs.kani.steps is missing"
    return steps


def test_pull_request_trigger_is_unfiltered(workflow: dict[str, object]) -> None:
    """The gate fires on every main-targeted pull request, with no path filter.

    `kani` is a required status check, so the job must report on every pull
    request. A `paths` or `paths-ignore` filter would leave the context absent
    on changes that alter the compiled proof surface without touching a listed
    path, and an absent required check is not a passing one.
    """
    triggers = _triggers(workflow)
    pull_request = triggers.get("pull_request")
    assert isinstance(pull_request, dict), "on.pull_request is missing"
    assert pull_request.get("branches") == ["main"], (
        f"on.pull_request.branches must be ['main'], got "
        f"{pull_request.get('branches')!r}"
    )
    assert pull_request.get("types") == ["opened", "synchronize", "reopened"], (
        f"on.pull_request.types must cover opened/synchronize/reopened, got "
        f"{pull_request.get('types')!r}"
    )
    filters = sorted(set(pull_request) & {"paths", "paths-ignore"})
    assert not filters, (
        "on.pull_request must declare no path filter, because `kani` is a "
        f"required status; found {filters!r}"
    )
    assert "workflow_dispatch" in triggers, "on.workflow_dispatch is missing"


def _normalised(condition: object) -> str | None:
    """Return a step condition with the expression wrapper removed."""
    if not isinstance(condition, str):
        return None
    return condition.strip().removeprefix("${{").removesuffix("}}").strip()


def _is_telemetry_step(step: dict[str, object]) -> bool:
    """Return whether a step only records or uploads lane telemetry.

    Telemetry is required never to fail a lane, so its steps set
    `continue-on-error` and run on `always()`. That tolerance must not extend
    to a proof step: this predicate matches the telemetry script and its
    artefact upload, so `make kani` can never satisfy it.
    """
    run = step.get("run")
    if isinstance(run, str) and "scripts/ci-telemetry.sh" in run:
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


def test_workflow_permissions_are_read_only(workflow: dict[str, object]) -> None:
    """The workflow token grants contents: read and nothing broader."""
    permissions = workflow.get("permissions")
    assert permissions == {"contents": "read"}, (
        f"permissions must be exactly {{'contents': 'read'}}, got {permissions!r}"
    )


def test_concurrency_cancels_superseded_runs(workflow: dict[str, object]) -> None:
    """A newer pull-request push cancels the previous run for the same pull request.

    The group is the estate's, keyed on the pull-request number with the run
    identifier as its fallback, so each dispatch gets its own group and is
    never replaced while pending. Cancellation is conditioned on the event.
    """
    concurrency = workflow.get("concurrency")
    assert isinstance(concurrency, dict), "the workflow must declare concurrency"
    group = "${{ github.workflow }}-${{ github.event.pull_request.number || github.run_id }}"
    assert concurrency.get("group") == group, (
        f"concurrency.group must be {group!r}, got {concurrency.get('group')!r}"
    )
    expected = "${{ github.event_name == 'pull_request' }}"
    assert concurrency.get("cancel-in-progress") == expected, (
        f"concurrency.cancel-in-progress must be {expected!r}, got "
        f"{concurrency.get('cancel-in-progress')!r}"
    )


def test_job_timeout_is_tighter_than_the_nightly_budget(
    workflow: dict[str, object],
) -> None:
    """The PR gate is bounded, and strictly tighter than the nightly tier."""
    timeout = _kani_job(workflow).get("timeout-minutes")
    assert isinstance(timeout, int) and timeout > 0, (
        f"jobs.kani.timeout-minutes must be a positive integer, got {timeout!r}"
    )

    nightly = yaml.safe_load(NIGHTLY_PATH.read_text(encoding="utf-8"))
    nightly_jobs = nightly.get("jobs")
    assert isinstance(nightly_jobs, dict) and nightly_jobs, (
        "the nightly Kani workflow must declare a job to compare against"
    )
    nightly_timeout = next(iter(nightly_jobs.values())).get("timeout-minutes")
    assert isinstance(nightly_timeout, int), (
        f"the nightly job must declare timeout-minutes, got {nightly_timeout!r}"
    )
    assert timeout < nightly_timeout, (
        "the pull-request gate must be tighter than the nightly tier: "
        f"PR is {timeout} minutes, nightly is {nightly_timeout}"
    )


def test_checkout_is_pinned_and_does_not_persist_credentials(
    workflow: dict[str, object],
) -> None:
    """Checkout is SHA-pinned and drops the token before running PR code."""
    steps = _steps(workflow)
    checkout = steps[0]
    uses = checkout.get("uses")
    assert isinstance(uses, str) and CHECKOUT_RE.match(uses), (
        f"the first step must be actions/checkout pinned to a 40-hex commit "
        f"SHA, got {uses!r}"
    )
    with_block = checkout.get("with")
    assert isinstance(with_block, dict) and (
        with_block.get("persist-credentials") is False
    ), (
        "the checkout step must set persist-credentials: false so the "
        f"workflow token is not retained in Git configuration, got "
        f"{with_block!r}"
    )


def test_setup_rust_is_pinned_to_a_commit_sha(workflow: dict[str, object]) -> None:
    """The shared setup-rust action is referenced at a full commit SHA."""
    steps = _steps(workflow)
    uses_values = [step.get("uses") for step in steps if step.get("uses")]
    assert any(
        isinstance(uses, str) and SETUP_RUST_RE.match(uses) for uses in uses_values
    ), (
        "a step must use leynos/shared-actions setup-rust pinned to a "
        f"40-hex commit SHA, got {uses_values!r}"
    )


def test_pinned_kani_version_file_is_a_bare_semver() -> None:
    """The pin file holds one machine-readable version and nothing else."""
    assert KANI_VERSION_PATH.is_file(), (
        f"the pinned Kani version file is missing: {KANI_VERSION_PATH}"
    )
    raw = KANI_VERSION_PATH.read_text(encoding="utf-8")
    version = raw.strip()
    assert SEMVER_RE.match(version), (
        f"tools/kani/VERSION must contain a bare MAJOR.MINOR.PATCH version, "
        f"got {raw!r}"
    )


def test_gating_step_runs_the_practical_suite(workflow: dict[str, object]) -> None:
    """The gate runs make kani, the fast practical tier."""
    steps = _steps(workflow)
    run_steps = [step.get("run") for step in steps if isinstance(step.get("run"), str)]
    assert any(run.strip() == "make kani" for run in run_steps), (
        f"a step must run 'make kani' as the gating command, got {run_steps!r}"
    )


#: The disk reading itself. The contract matches the command rather than the
#: step's name, so renaming a step leaves it pinned and deleting the command
#: while keeping the step fails.
DISK_READING = "df -h ."


def _run_commands(workflow: dict[str, object]) -> list[str]:
    """Return every step's `run` script, in the order the job executes them."""
    return [
        step["run"].strip() if isinstance(step.get("run"), str) else str(step.get("uses"))
        for step in _steps(workflow)
    ]


def _index_of(commands: list[str], command: str) -> int:
    """Return the position of the one step running `command`."""
    matches = [index for index, run in enumerate(commands) if run == command]
    assert len(matches) == 1, (
        f"expected exactly one step running {command!r}, found {len(matches)} "
        f"in {commands!r}"
    )
    return matches[0]


def test_disk_headroom_is_read_around_the_suite(workflow: dict[str, object]) -> None:
    """Headroom is measured after the Kani install and again after the suite.

    The shape of this job is argued from headroom as well as wall time: the
    verifier bundle and its pinned nightly toolchain are the largest things it
    puts on the disk, and they are what a smaller runner could run out of room
    for. One reading either side of the suite is what makes that argument
    checkable, so the ordering is pinned rather than merely the presence of a
    `df`.
    """
    commands = _run_commands(workflow)
    readings = [index for index, run in enumerate(commands) if run == DISK_READING]
    assert len(readings) == 2, (
        f"expected two {DISK_READING!r} steps, one after the Kani install and "
        f"one after the suite, found {len(readings)} in {commands!r}"
    )

    install_action = "leynos/shared-actions/.github/actions/install-prover-tools@"
    installs = [i for i, run in enumerate(commands) if run.startswith(install_action)]
    assert len(installs) == 1, f"expected one shared install step, got {commands!r}"
    install = installs[0]
    suite = _index_of(commands, "make kani")
    after_install, after_suite = readings

    assert install < after_install < suite, (
        f"the first {DISK_READING!r} must fall between the Kani install at "
        f"{install} and the suite at {suite}, so it measures what the install "
        f"cost; it is at {after_install}"
    )
    assert suite < after_suite, (
        f"the second {DISK_READING!r} must follow the suite at {suite} so it "
        f"measures what the run cost; it is at {after_suite}"
    )


def test_the_closing_disk_reading_survives_a_failed_suite(
    workflow: dict[str, object],
) -> None:
    """The reading after the suite runs even when the suite fails.

    A verifier that exhausts the disk fails `make kani`, which is precisely
    the run whose headroom is worth knowing. Without `always()` the step is
    skipped on exactly that run and the measurement is missing when it
    matters most.
    """
    steps = _steps(workflow)
    readings = [
        step
        for step in steps
        if isinstance(step.get("run"), str) and step["run"].strip() == DISK_READING
    ]
    assert len(readings) == 2, (
        f"expected two {DISK_READING!r} steps, found {len(readings)}"
    )

    condition = readings[-1].get("if")
    # Matched whole rather than as a substring. `always() && false` contains
    # `always()` and skips the step, which is the state this test exists to
    # rule out, so a substring check would have accepted its own defect.
    normalized = (
        condition.strip().removeprefix("${{").removesuffix("}}").strip()
        if isinstance(condition, str)
        else None
    )
    assert normalized == "always()", (
        "the disk reading after the suite must be conditioned on exactly "
        "always(), so a failed suite still reports its headroom, got "
        f"{condition!r}"
    )
