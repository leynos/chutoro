"""Contract-test the lanes that hold the dense provider's unsafe boundary.

ADR 0021 needs two things from CI that the ordinary gates do not give: a build
and test of ``chutoro-providers-dense`` with its native SIMD features off, and a
Miri run of the SIMD tests for each backend Miri can interpret. The 32-bit Arm
run also shows that ``simd_neon`` has no effect there. Each Miri step
names the backend it expects, and the dense test
``the_selected_backend_is_the_one_the_build_names`` fails if another is chosen,
so these contracts pin the flag and the name together.

A skip condition, ``continue-on-error`` or an appended ``|| true`` would let
either lane report success without judging the code, so all three are refused.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

import pytest
from aarch64_neon_lint_test import command_problems, named_step
from workflow_support import ROOT, job, run_script, steps

CI = ("ci.yml", "build-test")
WRITER = ("coverage-main.yml", "coverage-upload")
MIRI = ("ci.yml", "dense-miri")

SAFE_STEP = "Dense safe-kernel gating"
CRATE = "-p chutoro-providers-dense"
NO_SIMD = "--no-default-features"
PORTABLE = f"{NO_SIMD} --features nightly_portable_simd"
SAFE_COMMANDS = (
    f"cargo clippy {CRATE} --all-targets {NO_SIMD} -- -D warnings",
    f"cargo test {CRATE} {NO_SIMD}",
    f"cargo clippy {CRATE} --all-targets {PORTABLE} -- -D warnings",
    f"cargo test {CRATE} {PORTABLE}",
)

#: The one test that needs its normal case count, so Miri skips it.
SKIPPED_TEST = "simd::tests::config_tests::the_parity_config_scales_its_reject_budget"

#: Step label to expected backend, features, target and extra compiler flag.
MIRI_LANES = {
    "scalar": ("scalar", "", "", ""),
    "AVX2": ("avx2", " --features simd_avx2", "", " -Ctarget-feature=+avx2"),
    "AVX-512": (
        "avx512",
        " --features simd_avx512",
        "",
        " -Ctarget-feature=+avx512f",
    ),
    "AArch64 NEON": (
        "neon",
        " --features simd_neon",
        " --target aarch64-unknown-linux-gnu",
        "",
    ),
    "32-bit Arm": (
        "scalar",
        " --features simd_neon",
        " --target armv7-unknown-linux-gnueabihf",
        "",
    ),
}


def miri_command(features: str, target: str) -> str:
    """Return the one command a Miri step runs."""
    return (
        f"cargo miri test --locked {CRATE} --lib{target} {NO_SIMD}{features} "
        f"-- simd::tests --skip {SKIPPED_TEST}"
    )


def miri_env(backend: str, flag: str) -> dict[str, str]:
    """Return the environment a Miri step must set, and nothing else."""
    return {
        "RUSTFLAGS": f"-D warnings -Clink-arg=-fuse-ld=mold{flag}",
        "MIRIFLAGS": "-Zmiri-disable-isolation",
        "PROPTEST_CASES": "4",
        "CHUTORO_EXPECTED_SIMD_BACKEND": backend,
    }


def miri_problems(step: dict[str, typ.Any], label: str) -> list[str]:
    """Return every reason *step* is not the Miri lane for *label*."""
    backend, features, target, flag = MIRI_LANES[label]
    problems = command_problems(step, (miri_command(features, target),), label)
    if step.get("env") != miri_env(backend, flag):
        problems.append(f"the {label} env must be {miri_env(backend, flag)!r}")
    return problems


@pytest.mark.parametrize(
    "lane", (pytest.param(CI, id="reader"), pytest.param(WRITER, id="writer"))
)
def test_the_safe_kernels_are_built_and_tested(lane: tuple[str, str]) -> None:
    """Both portable-SIMD states must compile and run without native kernels."""
    step = named_step(job(*lane), SAFE_STEP)
    problems = command_problems(step, SAFE_COMMANDS, "safe-kernel")
    assert not problems, f"{lane[0]} does not run the safe kernels: {problems}"


def test_the_cache_writer_builds_the_safe_kernels_the_same_way() -> None:
    """sccache keys whole commands, so writer and reader must not diverge."""
    reader = named_step(job(*CI), SAFE_STEP)
    writer = named_step(job(*WRITER), SAFE_STEP)
    assert run_script(reader) == run_script(writer), (
        f"{CI[0]} and {WRITER[0]} must run the same safe-kernel commands"
    )
    assert reader.get("env") == writer.get("env"), (
        f"{CI[0]} and {WRITER[0]} must build the safe kernels in the same env"
    )


@pytest.mark.parametrize("label", MIRI_LANES)
def test_each_backend_runs_under_miri(label: str) -> None:
    """Every interpretable backend has its own flag, name and command."""
    step = named_step(job(*MIRI), f"Miri {label} dense SIMD tests")
    problems = miri_problems(step, label)
    assert not problems, f"the Miri {label} lane is wrong: {problems}"


def test_the_miri_job_always_runs_with_miri_installed() -> None:
    """A conditional job, or a late component install, would test nothing."""
    definition = job(*MIRI)
    assert "if" not in definition, "the Miri job must have no skip condition"
    assert definition.get("continue-on-error") in (None, False), (
        "a Miri failure must fail the job"
    )
    names = [step.get("name") for step in steps(definition)]
    install = named_step(definition, "Install Miri")
    assert run_script(install).strip() == "rustup component add miri rust-src", (
        "the install step must add Miri and the standard library source"
    )
    first = min(i for i, name in enumerate(names) if str(name).startswith("Miri "))
    assert names.index("Install Miri") < first, (
        f"Miri must be installed before the first lane runs: {names}"
    )


def test_the_skipped_test_and_the_named_assertion_exist() -> None:
    """A rename would silently skip nothing, or assert nothing."""
    tests = ROOT / "chutoro-providers/dense/src/simd/tests"
    skipped = SKIPPED_TEST.rsplit("::", 1)[1]
    assert f"fn {skipped}(" in (tests / "config_tests.rs").read_text("utf-8"), (
        f"the skipped test {skipped} no longer exists"
    )
    named = (tests / "named_backend.rs").read_text("utf-8")
    assert 'env!(\n    "CHUTORO_EXPECTED_SIMD_BACKEND"' in named, (
        "the dense test no longer reads the backend each lane names"
    )


@pytest.mark.parametrize(
    "mutation",
    (
        pytest.param({"if": "false"}, id="skip-condition"),
        pytest.param({"continue-on-error": True}, id="continue-on-error"),
        pytest.param({"env": miri_env("avx512", "")}, id="lost-target-feature"),
        pytest.param({"run": "true"}, id="replaced-command"),
    ),
)
def test_a_weakened_miri_step_is_refused(mutation: dict[str, typ.Any]) -> None:
    """Each mutation would report success without covering AVX-512."""
    step = named_step(job(*MIRI), "Miri AVX-512 dense SIMD tests") | mutation
    assert miri_problems(step, "AVX-512"), f"accepted the mutation {mutation}"
