"""Contract-test the AArch64 NEON lint and emulated runtime lanes.

``neon_simd.rs`` compiles only for ``arm`` or ``aarch64`` with the
``simd_neon`` feature, so the host-target workspace lint never measures it.
This contract pins the cross-target Clippy command and the qemu-backed
runtime command on the pull-request lane, and on the compiler-cache writer
that mirrors both, together with the toolchain provisioning they need. The
cache-shape contract in ``sccache_cache_entry_test`` compares whole commands;
this module states what those commands must mean.

A skip condition or ``continue-on-error`` would let either lane report green
without compiling or running the module, so both are refused here rather than
left to review.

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

#: The step whose compile-only command this contract owns.
LINT_STEP = "Dense AArch64 NEON lint"
#: The step that executes the cross-built NEON tests under qemu.
RUNTIME_STEP = "Dense AArch64 NEON runtime"
#: The sibling step the lane must follow, so a reorder cannot detach it.
DENSE_STEP = "Dense stable SIMD gating"
#: The toolchain provision the lane needs on the pinned compiler.
TARGET_STEP = "Install the AArch64 Rust target"
#: The C compiler `zstd-sys` needs, the target libc headers that cross `gcc`
#: only recommends on Ubuntu, and the emulator that runs the test binary.
CROSS_STEP = "Install the AArch64 cross toolchain"
CROSS_PACKAGES = (
    "gcc-aarch64-linux-gnu",
    "libc6-dev-arm64-cross",
    "qemu-user",
)

TARGET = "aarch64-unknown-linux-gnu"
FEATURE = "simd_neon"
LINKER_FLAG = "-Clink-arg=-fuse-ld=mold"
RUNTIME_LINKER = "aarch64-linux-gnu-gcc"
RUNTIME_RUNNER = "qemu-aarch64 -L /usr/aarch64-linux-gnu"


def cargo_test(filter_name: str) -> str:
    """Return one locked AArch64 dense library test command."""
    return (
        "cargo test --locked -p chutoro-providers-dense "
        "--lib "
        f"--target {TARGET} "
        "--no-default-features "
        f"--features {FEATURE} "
        f"-- {filter_name}"
    )


#: The complete compile-only command the lint lane must run. An exact match is
#: deliberate: appending `|| true` or another command preserves every useful
#: fragment while letting a Clippy failure pass unnoticed.
EXPECTED_LINT_COMMANDS = (
    "cargo clippy --locked -p chutoro-providers-dense "
    "--lib "
    f"--target {TARGET} "
    "--no-default-features "
    f"--features {FEATURE} "
    "-- -D warnings",
)

#: The two runtime commands, in order and one per line: the deterministic
#: partial-lane cases, then the parity property comparing NEON with the oracle.
EXPECTED_RUNTIME_COMMANDS = (
    cargo_test("partial_final_blocks"),
    cargo_test("query_point_backends_match_scalar_oracle"),
)

#: The cross linker supplies the target linker. Mold is a host linker and
#: Ubuntu's cross GCC cannot resolve it with `-fuse-ld=mold`, so the runtime
#: step carries the deny and the parallel frontend without the linker flag.
RUNTIME_ENV = {
    "RUSTFLAGS": "-D warnings -Zthreads=8",
    "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER": RUNTIME_LINKER,
    "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER": RUNTIME_RUNNER,
}


def named_step(definition: dict[str, typ.Any], name: str) -> dict[str, typ.Any]:
    """Return the one step named *name*, requiring the name to be unambiguous."""
    matches = [step for step in steps(definition) if step.get("name") == name]
    assert len(matches) == 1, f"expected one {name!r} step, found {len(matches)}"
    return matches[0]


def normalised_script(step: dict[str, typ.Any]) -> str:
    """Return a step's script with line continuations and spacing collapsed."""
    return " ".join(run_script(step).replace("\\\n", " ").split())


def command_lines(step: dict[str, typ.Any]) -> list[str]:
    """Return a step's commands after joining only escaped continuations.

    Each surviving line is normalised in place, so two commands remain two
    entries even when the contract compares them by value.
    """
    joined = run_script(step).replace("\\\n", " ")
    return [" ".join(line.split()) for line in joined.splitlines() if line.strip()]


def command_problems(
    step: dict[str, typ.Any], expected: tuple[str, ...], label: str
) -> list[str]:
    """Return the run-condition and exact-command complaints about *step*."""
    problems: list[str] = []
    if "if" in step:
        problems.append(f"the {label} step must run unconditionally")
    if step.get("continue-on-error") not in (None, False):
        problems.append(f"the {label} step must not continue on error")
    actual = tuple(command_lines(step))
    if actual != expected:
        problems.append(
            f"the {label} commands must be exactly {expected!r} in order, one "
            f"per line, so no shell operator can merge or mask them; found {actual!r}"
        )
    return problems


def rustflags_problems(
    step: dict[str, typ.Any], label: str, *, require_linker: bool
) -> list[str]:
    """Return the complaints about a step's own `RUSTFLAGS` assignment."""
    env = step.get("env")
    rustflags = env.get("RUSTFLAGS") if isinstance(env, dict) else None
    if not isinstance(rustflags, str):
        return [f"the {label} step must assign RUSTFLAGS itself"]
    problems: list[str] = []
    if "-D warnings" not in rustflags:
        problems.append(f"the {label} RUSTFLAGS must deny warnings")
    if require_linker and LINKER_FLAG not in rustflags:
        problems.append(f"the {label} RUSTFLAGS must carry {LINKER_FLAG!r}")
    return problems


def lint_step_problems(step: dict[str, typ.Any]) -> list[str]:
    """Return every reason *step* is not a usable AArch64 NEON lint gate."""
    return command_problems(
        step, EXPECTED_LINT_COMMANDS, "lint"
    ) + rustflags_problems(step, "lint", require_linker=True)


def runtime_step_problems(step: dict[str, typ.Any]) -> list[str]:
    """Return every reason *step* is not a usable AArch64 NEON runtime gate."""
    problems = command_problems(step, EXPECTED_RUNTIME_COMMANDS, "runtime")
    problems.extend(rustflags_problems(step, "runtime", require_linker=False))
    env = step.get("env")
    for key, wanted in RUNTIME_ENV.items():
        actual = env.get(key) if isinstance(env, dict) else None
        if actual != wanted:
            problems.append(f"the runtime env {key!r} must be {wanted!r}")
    return problems


def valid_lint_step() -> dict[str, typ.Any]:
    """Return a minimal lint step the contract accepts."""
    return {
        "name": LINT_STEP,
        "env": {"RUSTFLAGS": f"-D warnings {LINKER_FLAG}"},
        "run": EXPECTED_LINT_COMMANDS[0],
    }


def valid_runtime_step() -> dict[str, typ.Any]:
    """Return a minimal runtime step the contract accepts."""
    return {
        "name": RUNTIME_STEP,
        "env": dict(RUNTIME_ENV),
        "run": "\n".join(EXPECTED_RUNTIME_COMMANDS),
    }


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    (
        pytest.param(CI_WORKFLOW, CI_JOB, id="pull-request-reader"),
        pytest.param(COVERAGE_WORKFLOW, COVERAGE_JOB, id="cache-writer"),
    ),
)
def test_the_lane_provisions_its_cross_toolchain(
    workflow_name: str, job_name: str
) -> None:
    """A missing target, compiler, headers or emulator fails before the gates.

    The Rust target supplies `std` for AArch64, the cross compiler builds
    `zstd-sys`'s C objects, the libc headers make those objects possible, and
    qemu executes the cross-built test binary.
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
    assert names.index(LINT_STEP) < names.index(RUNTIME_STEP), (
        "the runtime lane must follow the compile-only lint lane"
    )


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    (
        pytest.param(CI_WORKFLOW, CI_JOB, id="pull-request-reader"),
        pytest.param(COVERAGE_WORKFLOW, COVERAGE_JOB, id="cache-writer"),
    ),
)
def test_the_lint_step_compiles_the_neon_module_with_warnings_denied(
    workflow_name: str, job_name: str
) -> None:
    """The command must compile the NEON feature set and fail on any warning."""
    definition = job(workflow_name, job_name)
    names = [step.get("name") for step in steps(definition)]
    assert names.index(DENSE_STEP) < names.index(LINT_STEP), (
        "the AArch64 lane must follow the host-target dense SIMD gate"
    )
    assert lint_step_problems(named_step(definition, LINT_STEP)) == []


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    (
        pytest.param(CI_WORKFLOW, CI_JOB, id="pull-request-reader"),
        pytest.param(COVERAGE_WORKFLOW, COVERAGE_JOB, id="cache-writer"),
    ),
)
def test_the_runtime_step_executes_the_neon_tests_under_qemu(
    workflow_name: str, job_name: str
) -> None:
    """The runtime step must run both the partial-lane and parity commands."""
    definition = job(workflow_name, job_name)
    step = named_step(definition, RUNTIME_STEP)
    assert runtime_step_problems(step) == []


@pytest.mark.parametrize(
    "step_name",
    (pytest.param(LINT_STEP, id="lint"), pytest.param(RUNTIME_STEP, id="runtime")),
)
def test_the_cache_writer_runs_the_reader_step_unchanged(step_name: str) -> None:
    """sccache keys whole commands, so the writer must build the reader's shape.

    `sccache_cache_entry_test` owns the general superset relation. This is the
    lane-specific half: a writer that quietly narrows a command leaves only
    the writer's objects, and every pull request then misses.
    """
    reader = named_step(job(CI_WORKFLOW, CI_JOB), step_name)
    writer = named_step(job(COVERAGE_WORKFLOW, COVERAGE_JOB), step_name)
    assert normalised_script(reader) == normalised_script(writer)
    assert reader.get("env") == writer.get("env")


def test_a_lint_step_without_the_cross_target_is_refused() -> None:
    """The host target would compile the module out and pass vacuously."""
    step = valid_lint_step()
    step["run"] = step["run"].replace(f"--target {TARGET} ", "")
    assert any("aarch64-unknown-linux-gnu" in item for item in lint_step_problems(step))


def test_a_lint_step_without_the_neon_feature_is_refused() -> None:
    """Without `simd_neon` the module is absent, so nothing is measured."""
    step = valid_lint_step()
    step["run"] = step["run"].replace(f"--features {FEATURE}", "--features simd_avx2")
    assert any("simd_neon" in item for item in lint_step_problems(step))


def test_a_lint_step_without_the_warning_deny_is_refused() -> None:
    """A warning-only lane would let the drift return unnoticed."""
    step = valid_lint_step()
    step["run"] = step["run"].replace(" -- -D warnings", "")
    assert any("-D warnings" in item for item in lint_step_problems(step))


def test_a_lint_step_that_swallows_failure_is_refused() -> None:
    """A trailing `|| true` keeps every fragment but hides a Clippy failure."""
    step = valid_lint_step()
    step["run"] = f"{step['run']} || true"
    assert any("exactly" in item for item in lint_step_problems(step))


def test_a_runtime_step_that_swallows_failure_is_refused() -> None:
    """A trailing `|| true` would turn a failed NEON test into a green lane."""
    step = valid_runtime_step()
    step["run"] = f"{step['run']} || true"
    assert any("exactly" in item for item in runtime_step_problems(step))


def test_a_runtime_step_without_the_emulator_is_refused() -> None:
    """Without qemu the cross-built binary cannot execute on the x86 runner."""
    step = valid_runtime_step()
    step["env"] = dict(RUNTIME_ENV) | {
        "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER": ""
    }
    assert any("RUNNER" in item for item in runtime_step_problems(step))


def test_a_runtime_step_without_the_cross_linker_is_refused() -> None:
    """The host linker cannot produce an AArch64 test binary."""
    step = valid_runtime_step()
    step["env"] = dict(RUNTIME_ENV) | {
        "CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER": ""
    }
    assert any("LINKER" in item for item in runtime_step_problems(step))


def test_a_merged_runtime_command_is_refused() -> None:
    """One line would pass both `cargo test` arguments to a single invocation."""
    step = valid_runtime_step()
    step["run"] = " ".join(EXPECTED_RUNTIME_COMMANDS)
    assert any("one per line" in item for item in runtime_step_problems(step))


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param({"if": "false"}, id="skip-condition"),
        pytest.param({"continue-on-error": True}, id="continue-on-error"),
    ),
)
def test_a_disabled_lint_step_is_refused(mutation: dict[str, typ.Any]) -> None:
    """A skipped or soft-failed lane reports success without judging the code."""
    step = valid_lint_step() | mutation
    assert lint_step_problems(step)


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param({"if": "false"}, id="skip-condition"),
        pytest.param({"continue-on-error": True}, id="continue-on-error"),
    ),
)
def test_a_disabled_runtime_step_is_refused(mutation: dict[str, typ.Any]) -> None:
    """A skipped or soft-failed runtime lane reports success without running."""
    step = valid_runtime_step() | mutation
    assert runtime_step_problems(step)
