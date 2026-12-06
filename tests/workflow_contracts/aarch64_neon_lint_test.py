"""Contract-test the AArch64 NEON Clippy lane.

``neon_simd.rs`` compiles only for ``arm`` or ``aarch64`` with the
``simd_neon`` feature, so the host-target workspace lint never measures it.
This contract pins the cross-target Clippy command on the pull-request lane
and on the compiler-cache writer that mirrors it, together with the toolchain
provisioning both need. The cache-shape contract in
``sccache_cache_entry_test`` compares whole commands; this module states what
those commands must mean.

A skip condition or ``continue-on-error`` would let the lane report green
without compiling the module, so both are refused here rather than left to
review.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

import pytest

from workflow_support import job, run_script, steps

CI_WORKFLOW = "ci.yml"
CI_JOB = "build-test"
COVERAGE_WORKFLOW = "coverage-main.yml"
COVERAGE_JOB = "coverage-upload"

#: The step whose command this contract owns.
LINT_STEP = "Dense AArch64 NEON lint"
#: The sibling step the lane must follow, so a reorder cannot detach it.
DENSE_STEP = "Dense stable SIMD gating"
#: The toolchain provision the lane needs on the pinned compiler.
TARGET_STEP = "Install the AArch64 Rust target"
#: The C compiler `zstd-sys` needs to build its target objects, and the
#: target libc headers that cross `gcc` only recommends on Ubuntu.
CROSS_STEP = "Install the AArch64 cross compiler"
CROSS_PACKAGES = ("gcc-aarch64-linux-gnu", "libc6-dev-arm64-cross")

TARGET = "aarch64-unknown-linux-gnu"
FEATURE = "simd_neon"
LINKER_FLAG = "-Clink-arg=-fuse-ld=mold"

#: The complete command the lane must run, with continuations collapsed. An
#: exact match is deliberate: appending `|| true` or another command preserves
#: every useful fragment while letting a Clippy failure pass unnoticed.
EXPECTED_COMMAND = (
    "cargo clippy --locked -p chutoro-providers-dense "
    "--lib "
    f"--target {TARGET} "
    "--no-default-features "
    f"--features {FEATURE} "
    "-- -D warnings"
)


def named_step(definition: dict[str, typ.Any], name: str) -> dict[str, typ.Any]:
    """Return the one step named *name*, requiring the name to be unambiguous."""
    matches = [step for step in steps(definition) if step.get("name") == name]
    assert len(matches) == 1, f"expected one {name!r} step, found {len(matches)}"
    return matches[0]


def normalised_script(step: dict[str, typ.Any]) -> str:
    """Return a step's script with line continuations and spacing collapsed."""
    return " ".join(run_script(step).replace("\\\n", " ").split())


def lint_step_problems(step: dict[str, typ.Any]) -> list[str]:
    """Return every reason *step* is not a usable AArch64 NEON lint gate."""
    problems: list[str] = []
    if "if" in step:
        problems.append("the lint step must run unconditionally")
    if step.get("continue-on-error") not in (None, False):
        problems.append("the lint step must not continue on error")
    script = normalised_script(step)
    if script != EXPECTED_COMMAND:
        problems.append(
            f"the command must be exactly {EXPECTED_COMMAND!r} so no shell "
            f"operator can mask a Clippy failure; found {script!r}"
        )
    env = step.get("env")
    rustflags = env.get("RUSTFLAGS") if isinstance(env, dict) else None
    if not isinstance(rustflags, str):
        problems.append("the lint step must assign RUSTFLAGS itself")
    else:
        if "-D warnings" not in rustflags:
            problems.append("RUSTFLAGS must deny warnings")
        if LINKER_FLAG not in rustflags:
            problems.append(f"RUSTFLAGS must carry {LINKER_FLAG!r}")
    return problems


def valid_step() -> dict[str, typ.Any]:
    """Return a minimal lint step the contract accepts."""
    return {
        "name": LINT_STEP,
        "env": {"RUSTFLAGS": f"-D warnings {LINKER_FLAG}"},
        "run": EXPECTED_COMMAND,
    }


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    (
        pytest.param(CI_WORKFLOW, CI_JOB, id="pull-request-reader"),
        pytest.param(COVERAGE_WORKFLOW, COVERAGE_JOB, id="cache-writer"),
    ),
)
def test_the_lane_provisions_its_cross_target(workflow_name: str, job_name: str) -> None:
    """A missing target or C compiler fails before Clippy judges the module.

    The Rust target supplies `std` for AArch64, and the cross compiler builds
    `zstd-sys`'s C objects for that target even though Clippy never links the
    crate.
    """
    definition = job(workflow_name, job_name)
    names = [step.get("name") for step in steps(definition)]
    assert normalised_script(named_step(definition, TARGET_STEP)) == (
        f"rustup target add {TARGET}"
    )
    cross_script = normalised_script(named_step(definition, CROSS_STEP))
    for package in CROSS_PACKAGES:
        assert package in cross_script, cross_script
    lint_index = names.index(LINT_STEP)
    for provision in (TARGET_STEP, CROSS_STEP):
        assert names.index(provision) < lint_index, (
            f"{provision!r} must run before {LINT_STEP!r}"
        )


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    (
        pytest.param(CI_WORKFLOW, CI_JOB, id="pull-request-reader"),
        pytest.param(COVERAGE_WORKFLOW, COVERAGE_JOB, id="cache-writer"),
    ),
)
def test_the_lane_lints_the_neon_module_with_warnings_denied(
    workflow_name: str, job_name: str
) -> None:
    """The command must compile the NEON feature set and fail on any warning."""
    definition = job(workflow_name, job_name)
    names = [step.get("name") for step in steps(definition)]
    assert names.index(DENSE_STEP) < names.index(LINT_STEP), (
        "the AArch64 lane must follow the host-target dense SIMD gate"
    )
    step = named_step(definition, LINT_STEP)
    assert lint_step_problems(step) == []


def test_the_cache_writer_runs_the_reader_command_unchanged() -> None:
    """sccache keys whole commands, so the writer must build the reader's shape.

    `sccache_cache_entry_test` owns the general superset relation. This is the
    lane-specific half: a writer that quietly narrows the command leaves only
    the writer's objects, and every pull request then misses.
    """
    reader = named_step(job(CI_WORKFLOW, CI_JOB), LINT_STEP)
    writer = named_step(job(COVERAGE_WORKFLOW, COVERAGE_JOB), LINT_STEP)
    assert normalised_script(reader) == normalised_script(writer)
    assert reader.get("env") == writer.get("env")


def test_a_lane_without_the_cross_target_is_refused() -> None:
    """The host target would compile the module out and pass vacuously."""
    step = valid_step()
    step["run"] = step["run"].replace(f"--target {TARGET} ", "")
    assert any("aarch64-unknown-linux-gnu" in item for item in lint_step_problems(step))


def test_a_lane_without_the_neon_feature_is_refused() -> None:
    """Without `simd_neon` the module is absent, so nothing is measured."""
    step = valid_step()
    step["run"] = step["run"].replace(f"--features {FEATURE}", "--features simd_avx2")
    assert any("simd_neon" in item for item in lint_step_problems(step))


def test_a_lane_without_the_warning_deny_is_refused() -> None:
    """A warning-only lane would let the drift return unnoticed."""
    step = valid_step()
    step["run"] = step["run"].replace(" -- -D warnings", "")
    assert any("-D warnings" in item for item in lint_step_problems(step))


def test_a_lane_that_swallows_failure_is_refused() -> None:
    """A trailing `|| true` keeps every fragment but hides a Clippy failure."""
    step = valid_step()
    step["run"] = f"{step['run']} || true"
    assert any("exactly" in item for item in lint_step_problems(step))


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param({"if": "false"}, id="skip-condition"),
        pytest.param({"continue-on-error": True}, id="continue-on-error"),
    ),
)
def test_a_disabled_lane_is_refused(mutation: dict[str, typ.Any]) -> None:
    """A skipped or soft-failed lane reports success without judging the code."""
    step = valid_step() | mutation
    assert lint_step_problems(step)
