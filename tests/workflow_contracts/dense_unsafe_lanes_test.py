"""Contract-test the lane that holds the dense provider's safe kernels.

ADR 0021 needs a build and test of ``chutoro-providers-dense`` with its native
SIMD features off, which the ordinary gates do not give. A skip condition,
``continue-on-error`` or an appended ``|| true`` would let the lane report
success without judging the code.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
from aarch64_neon_lint_test import command_problems, named_step
from workflow_support import job, run_script

CI = ("ci.yml", "build-test")
WRITER = ("coverage-main.yml", "coverage-upload")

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


@pytest.mark.parametrize(
    "lane", (pytest.param(CI, id="reader"), pytest.param(WRITER, id="writer"))
)
def test_the_safe_kernels_are_built_and_tested(lane: tuple[str, str]) -> None:
    """Both portable-SIMD states must compile and run without native kernels."""
    step = named_step(job(*lane), SAFE_STEP)
    assert command_problems(step, SAFE_COMMANDS, "safe-kernel") == []


def test_the_cache_writer_builds_the_safe_kernels_the_same_way() -> None:
    """sccache keys whole commands, so writer and reader must not diverge."""
    reader = named_step(job(*CI), SAFE_STEP)
    writer = named_step(job(*WRITER), SAFE_STEP)
    assert run_script(reader) == run_script(writer)
    assert reader.get("env") == writer.get("env")
