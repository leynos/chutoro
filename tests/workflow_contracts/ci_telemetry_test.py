"""Contract-test the runner-placement telemetry inventory and lane wiring.

The inventory in ``tools/ci-telemetry/lanes.toml`` is the one list the lane
capture, the collector, and this contract share. These tests tie it to the
paid-job allowlist, to the telemetry steps in each lane, and to the artefact
names the collector reads. The collector's own shape is
``ci_telemetry_collector_test``'s question, and the shell-level record
boundary is ``ci_telemetry_script_test``'s.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

import pytest
from ci_telemetry_support import (
    LANE_COORDINATES,
    lane,
    normalised,
    telemetry_steps,
    telemetry_upload,
    workflows,
)
from runner_placement_test import PAID_JOBS
from workflow_support import job, load_workflow, run_script, steps

#: The cache evidence each inventory cache kind promises.
EXPECTED_CACHE_ENVIRONMENT: typ.Final[dict[str, tuple[str, ...]]] = {
    "sccache": (
        "TELEMETRY_CACHE_RESTORE_OUTCOME",
        "TELEMETRY_CACHE_HIT",
        "TELEMETRY_CACHE_MATCHED_KEY",
        "TELEMETRY_CACHE_PRIMARY_KEY",
        "TELEMETRY_CACHE_RESET_OUTCOME",
    ),
    "archive": (
        "TELEMETRY_CACHE_RESTORE_OUTCOME",
        "TELEMETRY_CACHE_HIT",
    ),
}

#: Every workflow file the inventory declares, once.
WORKFLOW_FILES = tuple(sorted({workflow_file for workflow_file, _ in LANE_COORDINATES}))

#: The identity and arm fields every finalizer must carry.
REQUIRED_ENVIRONMENT = (
    "TELEMETRY_WORKFLOW",
    "TELEMETRY_JOB",
    "TELEMETRY_MATRIX_AXIS",
    "TELEMETRY_MATRIX_VALUE",
    "TELEMETRY_EVENT_NAME",
    "TELEMETRY_PR_FORK",
    "TELEMETRY_PR_AUTHOR",
    "TELEMETRY_RUNNER_ENVIRONMENT",
    "TELEMETRY_RUN_ID",
    "TELEMETRY_RUN_ATTEMPT",
    "TELEMETRY_CACHE_KIND",
)


def test_the_inventory_matches_the_paid_job_allowlist() -> None:
    """The inventory names exactly the jobs the placement contract authorises."""
    assert set(LANE_COORDINATES) == set(PAID_JOBS), (
        "tools/ci-telemetry/lanes.toml must list exactly the paid jobs; "
        f"inventory={sorted(LANE_COORDINATES)}, allowlist={sorted(PAID_JOBS)}"
    )


@pytest.mark.parametrize("workflow_file", WORKFLOW_FILES)
def test_each_inventory_workflow_has_the_documented_name(workflow_file: str) -> None:
    """A workflow_run trigger matches the display name, not the file name."""
    workflow = workflows()[workflow_file]
    assert load_workflow(workflow_file).get("name") == workflow["name"], (
        f"{workflow_file} declares a different name from the inventory"
    )


@pytest.mark.parametrize(("workflow_file", "job_name"), LANE_COORDINATES)
def test_the_inventory_records_the_matrix_axis_the_workflow_declares(
    workflow_file: str, job_name: str
) -> None:
    """A matrix lane's axis must match the job's strategy, and no other may."""
    lane_definition = lane(workflow_file, job_name)
    definition = job(workflow_file, job_name)
    axis = lane_definition.get("matrix_axis")
    matrix = definition.get("strategy", {}).get("matrix")
    if axis is None:
        assert matrix is None, (
            f"{workflow_file}:{job_name} is not a matrix lane, so it must not "
            f"declare a strategy.matrix; found {matrix!r}"
        )
        return
    assert isinstance(matrix, dict), (
        f"{workflow_file}:{job_name} matrix must be a mapping, got {matrix!r}"
    )
    assert axis in matrix, (
        f"{workflow_file}:{job_name} records matrix axis {axis!r}, but the "
        f"job's matrix is {matrix!r}"
    )
    # A second axis makes GitHub report a comma-joined value, which the
    # normalizer cannot represent as one matrix value.
    modifiers = {"include", "exclude"}
    axes = set(matrix) - modifiers
    assert axes == {axis}, (
        f"{workflow_file}:{job_name} records matrix axis {axis!r}, but the "
        f"job declares axes {sorted(axes)!r}; the REST join rejects a "
        "combined value"
    )


def _assert_rest_display_name(
    job_name: str, axis: str | None, display_name: object
) -> None:
    """Reject a display name the REST matcher cannot split.

    GitHub reports a job's ``name:`` when it declares one, otherwise the job
    id. A non-matrix lane must therefore keep the job identifier, and a matrix
    lane's custom name must render exactly ``<id> (<value>)``; any other text
    is reported without the parenthesised value the matcher needs.
    """
    if display_name is None:
        return
    assert isinstance(display_name, str), (
        f"{job_name} name must be text, got {display_name!r}"
    )
    if axis is None:
        assert display_name == job_name, (
            f"{job_name} must not declare name: {display_name!r}; the REST "
            "job name would no longer match the inventory identifier"
        )
        return
    expected = f"{job_name} (${{{{ matrix.{axis} }}}})"
    assert display_name == expected, (
        f"{job_name} custom matrix name {display_name!r} must be exactly "
        f"{expected!r}; any other text makes the reported name unmatched"
    )


@pytest.mark.parametrize(("workflow_file", "job_name"), LANE_COORDINATES)
def test_the_rest_job_name_matches_the_lane_identifier(
    workflow_file: str, job_name: str
) -> None:
    """A display name would hide the lane from the REST join.

    An absent or skipped REST job is a separate, already-handled case; this
    contract pins the name a started job reports.
    """
    lane_definition = lane(workflow_file, job_name)
    definition = job(workflow_file, job_name)
    _assert_rest_display_name(
        job_name, lane_definition.get("matrix_axis"), definition.get("name")
    )


@pytest.mark.parametrize(
    "display_name",
    [
        "benchmark-smoke",
        "benchmark-smoke (${{ matrix.bench }}) extra",
        "smoke (${{ matrix.bench }})",
        "${{ matrix.bench }}",
    ],
)
def test_a_matrix_display_name_must_match_the_rest_shape(display_name: str) -> None:
    """Only the exact parenthesised axis name survives the REST matcher."""
    with pytest.raises(AssertionError):
        _assert_rest_display_name("benchmark-smoke", "bench", display_name)


def test_a_matrix_display_name_with_the_axis_is_accepted() -> None:
    """The generated parenthesised form is the accepted custom name."""
    _assert_rest_display_name(
        "benchmark-smoke", "bench", "benchmark-smoke (${{ matrix.bench }})"
    )


def _assert_telemetry_obligations(
    workflow_file: str, job_name: str, definition: dict[str, typ.Any]
) -> None:
    """Every telemetry script step must tolerate failure and stay cheap."""
    for step in telemetry_steps(definition):
        step_name = step.get("name")
        assert step.get("continue-on-error") is True, (
            f"{workflow_file}:{job_name} telemetry step {step_name!r} must "
            "tolerate failure"
        )
        step_timeout = step.get("timeout-minutes")
        assert isinstance(step_timeout, int), (
            f"{workflow_file}:{job_name} telemetry step {step_name!r} must "
            "declare an integer timeout"
        )
        assert 0 < step_timeout <= 2, (
            f"{workflow_file}:{job_name} telemetry step {step_name!r} timeout "
            f"must be small, got {step_timeout!r}"
        )


def _assert_upload_defaults(
    workflow_file: str, job_name: str, upload: dict[str, typ.Any]
) -> None:
    """The upload must run on failure and name one bounded artefact."""
    assert normalised(upload.get("if")) == "always()", (
        f"{workflow_file}:{job_name} must upload telemetry on always()"
    )
    assert upload.get("continue-on-error") is True, (
        f"{workflow_file}:{job_name} telemetry upload must tolerate failure"
    )
    with_block = upload.get("with", {})
    assert isinstance(with_block, dict), (
        f"{workflow_file}:{job_name} telemetry upload must declare its inputs"
    )
    name = str(with_block.get("name", ""))
    assert name.startswith("ci-telemetry-"), (
        f"{workflow_file}:{job_name} telemetry artefact must use the shared prefix"
    )
    assert "${{ github.run_attempt }}" in name, (
        f"{workflow_file}:{job_name} artefact name must include the attempt"
    )
    assert "${{ runner.temp }}/ci-telemetry" in str(with_block.get("path", "")), (
        f"{workflow_file}:{job_name} must upload the lane telemetry directory"
    )
    retention = with_block.get("retention-days")
    assert isinstance(retention, int), (
        f"{workflow_file}:{job_name} telemetry retention must be an integer"
    )
    assert 0 < retention <= 7, (
        f"{workflow_file}:{job_name} telemetry retention must be at most seven days"
    )


@pytest.mark.parametrize(("workflow_file", "job_name"), LANE_COORDINATES)
def test_each_paid_lane_finalizes_and_uploads_telemetry(
    workflow_file: str, job_name: str
) -> None:
    """Telemetry must run on failure and must not be able to fail the lane."""
    definition = job(workflow_file, job_name)
    finalizers = [
        step
        for step in telemetry_steps(definition)
        if "finalize" in run_script(step)
    ]
    assert len(finalizers) == 1, (
        f"{workflow_file}:{job_name} must run the telemetry finalizer once"
    )
    finalizer = finalizers[0]
    assert normalised(finalizer.get("if")) == "always()", (
        f"{workflow_file}:{job_name} must finalize telemetry on always()"
    )
    assert finalizer.get("continue-on-error") is True, (
        f"{workflow_file}:{job_name} telemetry must not fail the lane"
    )
    timeout = finalizer.get("timeout-minutes")
    assert isinstance(timeout, int), (
        f"{workflow_file}:{job_name} telemetry timeout must be an integer"
    )
    assert 0 < timeout <= 2, (
        f"{workflow_file}:{job_name} telemetry timeout must be small, got "
        f"{timeout!r}"
    )

    _assert_telemetry_obligations(workflow_file, job_name, definition)
    _assert_upload_defaults(workflow_file, job_name, telemetry_upload(definition))


@pytest.mark.parametrize(("workflow_file", "job_name"), LANE_COORDINATES)
def test_the_finalizer_identity_matches_the_inventory(
    workflow_file: str, job_name: str
) -> None:
    """A record that names another lane is worthless to the collector."""
    lane_definition = lane(workflow_file, job_name)
    finalizer = next(
        step
        for step in telemetry_steps(job(workflow_file, job_name))
        if "finalize" in run_script(step)
    )
    environment = finalizer.get("env", {})
    assert isinstance(environment, dict), (
        f"{workflow_file}:{job_name} finalizer must declare its environment"
    )
    for required in REQUIRED_ENVIRONMENT:
        assert required in environment, (
            f"{workflow_file}:{job_name} finalizer lacks {required}"
        )
    assert environment["TELEMETRY_WORKFLOW"] == workflow_file, (
        f"{workflow_file}:{job_name} finalizer names the wrong workflow"
    )
    assert environment["TELEMETRY_JOB"] == job_name, (
        f"{workflow_file}:{job_name} finalizer names the wrong job"
    )
    assert environment["TELEMETRY_MATRIX_AXIS"] == lane_definition.get(
        "matrix_axis", "none"
    ), f"{workflow_file}:{job_name} finalizer names the wrong matrix axis"
    expected_value = (
        f"${{{{ matrix.{lane_definition['matrix_axis']} }}}}"
        if "matrix_axis" in lane_definition
        else "none"
    )
    assert str(environment["TELEMETRY_MATRIX_VALUE"]) == expected_value, (
        f"{workflow_file}:{job_name} finalizer names the wrong matrix value"
    )

    cache_kind = lane_definition.get("cache", "none")
    assert environment["TELEMETRY_CACHE_KIND"] == cache_kind, (
        f"{workflow_file}:{job_name} finalizer names the wrong cache kind"
    )
    for required in EXPECTED_CACHE_ENVIRONMENT.get(cache_kind, ()):
        assert required in environment, (
            f"{workflow_file}:{job_name} {cache_kind} lane lacks {required}"
        )


@pytest.mark.parametrize(("workflow_file", "job_name"), LANE_COORDINATES)
def test_each_declared_disk_checkpoint_is_taken_once(
    workflow_file: str, job_name: str
) -> None:
    """A checkpoint the inventory promises must exist, exactly once."""
    checkpoints = lane(workflow_file, job_name).get("disk_checkpoints", [])
    commands = [run_script(step) for step in steps(job(workflow_file, job_name))]
    for checkpoint in checkpoints:
        occurrence = f"scripts/ci-telemetry.sh disk {checkpoint}"
        count = sum(command.count(occurrence) for command in commands)
        assert count == 1, (
            f"{workflow_file}:{job_name} must take disk checkpoint "
            f"{checkpoint!r} exactly once; found {count}"
        )


def test_the_kani_lane_keeps_exactly_two_human_disk_readings() -> None:
    """The issue's shape argument still relies on the two human `df` lines."""
    readings = [
        step
        for step in steps(job("kani-pr.yml", "kani"))
        if isinstance(step.get("run"), str) and step["run"].strip() == "df -h ."
    ]
    assert len(readings) == 2, (
        "kani-pr.yml must keep exactly two 'df -h .' commands; the byte "
        f"readings are additive. Found {len(readings)}"
    )


def test_telemetry_artifact_names_are_unique() -> None:
    """Two lanes with the same artefact name would overwrite one another."""
    names = []
    for workflow_file, job_name in LANE_COORDINATES:
        with_block = telemetry_upload(job(workflow_file, job_name)).get("with", {})
        names.append(str(with_block.get("name")))
    assert len(names) == len(set(names)), f"duplicate artefact names: {names!r}"