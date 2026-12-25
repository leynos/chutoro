"""Execute the consumer smoke script against a packaged candidate.

Before publication the script builds the documented examples against unpacked
candidate archives. These contracts drive it with the stand-ins of the registry
smoke contracts, and show that it redirects only the linked libraries, needs
nothing from the registry, and fails on an incomplete candidate. They also run
the ``package`` job's consumer step against a candidate where that job writes it,
and show that the step comes before the candidate is retained.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

import yaml
from release_consumer_smoke_test import (
    RELEASE_VERSION,
    REPOSITORY_ROOT,
    RUST_EXAMPLES,
    _run_smoke,
    _Smoke,
    _Step,
)

WORKFLOW = REPOSITORY_ROOT / ".github" / "workflows" / "release-package.yml"
LIBRARIES = ("chutoro-core", "chutoro-providers-dense", "chutoro-providers-text")


def _candidate(directory: Path, crates: tuple[str, ...]) -> Path:
    """Write an archive for each crate, laid out as Cargo packages it."""
    directory.mkdir()
    for crate in crates:
        stem = f"{crate}-{RELEASE_VERSION}"
        manifest = directory / "Cargo.toml"
        manifest.write_text("[package]\n", encoding="utf-8")
        with tarfile.open(directory / f"{stem}.crate", "w:gz") as archive:
            archive.add(manifest, arcname=f"{stem}/Cargo.toml")
    return directory


def _assert_built_from_candidate(result: _Smoke) -> None:
    """Every example ran with each library patched to its unpacked archive."""
    assert result.status == 0, result.output
    cargo = [call for call in result.calls if call.startswith("cargo ")]
    assert len(cargo) == len(RUST_EXAMPLES), cargo
    for call in cargo:
        for library in LIBRARIES:
            assert f"patch.crates-io.{library}.path=" in call, (
                f"{library} is not patched to its archive in: {call}"
            )
        assert "chutoro-cli" not in call, f"the CLI must not be patched: {call}"
    assert "built and ran from the packaged candidate" in result.output, result.output


def _package_steps() -> list[dict]:
    """Return the steps of the job that packages the candidate."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow["jobs"]["package"]["steps"]


def _consumer_step(steps: list[dict]) -> dict:
    """Return the one step that runs the consumer smoke script."""
    (step,) = (
        step
        for step in steps
        if "scripts/release/consumer-smoke.sh" in step.get("run", "")
    )
    return step


def test_a_candidate_is_built_without_the_registry_release(tmp_path: Path) -> None:
    """Every example runs with each library patched to its unpacked archive."""
    candidate = _candidate(tmp_path / "candidate", LIBRARIES)

    result = _run_smoke(tmp_path, RELEASE_VERSION, str(candidate))

    _assert_built_from_candidate(result)


def test_the_package_job_step_reaches_the_recorded_candidate(tmp_path: Path) -> None:
    """The step's own command finds the candidate where earlier steps wrote it."""
    step = _consumer_step(_package_steps())
    expression = step["env"]["RELEASE_VERSION"]
    assert expression == "${{ steps.survey.outputs.version }}", (
        f"the step must take the surveyed version, not: {expression}"
    )
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    _candidate(runner_temp / "release-candidate", LIBRARIES)
    environment = {
        "RELEASE_VERSION": RELEASE_VERSION,
        "RUNNER_TEMP": str(runner_temp),
    }

    result = _run_smoke(tmp_path, step=_Step(step["run"], environment))

    _assert_built_from_candidate(result)


def test_the_candidate_is_exercised_before_it_is_retained() -> None:
    """A candidate that fails as a consumer is never uploaded."""
    steps = _package_steps()
    (retain,) = (
        step
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
        and step["with"]["name"] == "release-candidate"
    )

    consumer_position = steps.index(_consumer_step(steps))
    retain_position = steps.index(retain)
    assert consumer_position < retain_position, (
        f"the consumer step (position {consumer_position}) must come before the "
        f"candidate is retained (position {retain_position})"
    )


def test_an_incomplete_candidate_fails_before_cargo_runs(tmp_path: Path) -> None:
    """A missing library archive cannot silently fall back to crates.io."""
    candidate = _candidate(tmp_path / "candidate", LIBRARIES[:-1])

    result = _run_smoke(tmp_path, RELEASE_VERSION, str(candidate))

    assert result.status != 0, result.output
    assert not any(call.startswith("cargo ") for call in result.calls), (
        f"Cargo ran for an incomplete candidate: {result.calls}"
    )
