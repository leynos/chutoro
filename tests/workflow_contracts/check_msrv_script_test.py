"""Contract-test the MSRV check script against stub ``rustup`` and ``cargo``.

``scripts/check-msrv.sh`` proves that the ``rust-version`` the workspace
declares still compiles the published crates. A regression there would let the
check pass without checking: the wrong version, a flag a stable compiler
rejects, or a published crate left out. Each case runs the real script, copied
into a throwaway repository, with stand-ins for the two tools on ``PATH``, so
nothing is installed and nothing is compiled.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # noqa: S404 - the contract runs the real script
import typing as typ
from pathlib import Path

import pytest

REPO_ROOT: typ.Final[Path] = Path(__file__).resolve().parents[2]
SCRIPT_PATH: typ.Final[Path] = REPO_ROOT / "scripts" / "check-msrv.sh"
PUBLISHED: typ.Final[tuple[str, ...]] = (
    "chutoro-core",
    "chutoro-providers-dense",
    "chutoro-providers-text",
    "chutoro",
    "chutoro-cli",
)

STUB: typ.Final[str] = """#!/usr/bin/env bash
{
    printf 'tool=%s\\n' "$(basename "$0")"
    printf 'args=%s\\n' "$*"
    printf 'rustflags=[%s]\\n' "${RUSTFLAGS-unset}"
    printf 'encoded=%s\\n' "${CARGO_ENCODED_RUSTFLAGS-unset}"
    printf 'target=%s\\n' "${CARGO_TARGET_DIR-unset}"
} >> "$STUB_LOG"
if [[ -n ${STUB_FAIL_ON-} && " $* " == *" $STUB_FAIL_ON "* ]]; then
    exit 101
fi
"""


class Outcome(typ.NamedTuple):
    """The result of one script run: the process and what the stubs saw."""

    process: subprocess.CompletedProcess[str]
    calls: dict[str, list[dict[str, str]]]
    root: Path


def _run(
    tmp_path: Path,
    manifest: str,
    extra_env: dict[str, str] | None = None,
) -> Outcome:
    """Run the script in a throwaway repository with stub tools on ``PATH``."""
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT_PATH, root / "scripts" / "check-msrv.sh")
    (root / "Cargo.toml").write_text(manifest, encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("rustup", "cargo"):
        stub = bin_dir / tool
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(0o755)
    log = tmp_path / "stub.log"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "STUB_LOG": str(log),
        **(extra_env or {}),
    }
    process = subprocess.run(  # noqa: S603 - fixed script, stub tools
        ["/bin/bash", str(root / "scripts" / "check-msrv.sh")],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        env=env,
        cwd=tmp_path,
    )
    return Outcome(process, _read_calls(log), root)


def _output(outcome: Outcome) -> str:
    """Render the script's output for an assertion message."""
    return (
        f"stdout:\n{outcome.process.stdout}\nstderr:\n{outcome.process.stderr}"
    )


def _read_calls(log: Path) -> dict[str, list[dict[str, str]]]:
    """Group the stub log into one ``key -> value`` record per tool run."""
    calls: dict[str, list[dict[str, str]]] = {}
    if not log.exists():
        return calls
    current: dict[str, str] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key == "tool":
            current = {}
            calls.setdefault(value, []).append(current)
        else:
            current[key] = value
    return calls


MANIFEST: typ.Final[str] = '[workspace.package]\nrust-version = "1.89.0"\n'


def test_the_script_is_executable() -> None:
    """The Makefile and the workflow invoke the script directly."""
    assert SCRIPT_PATH.stat().st_mode & 0o111, "check-msrv.sh must be executable"


def test_a_manifest_without_rust_version_fails_before_any_tool_runs(
    tmp_path: Path,
) -> None:
    """With no declared floor there is nothing to check, so the script stops."""
    outcome = _run(tmp_path, "[workspace]\n")
    assert outcome.process.returncode != 0, (
        f"a manifest without rust-version must fail the script\n{_output(outcome)}"
    )
    assert "declares no rust-version" in outcome.process.stderr, (
        f"the failure must name the missing rust-version\n{_output(outcome)}"
    )
    assert outcome.calls == {}, "no tool may run without a declared version"


def test_the_declared_version_is_installed_and_selected(tmp_path: Path) -> None:
    """``rustup`` installs, and ``cargo`` runs under, the declared version."""
    outcome = _run(tmp_path, MANIFEST)
    assert outcome.process.returncode == 0, outcome.process.stderr
    assert "toolchain install 1.89.0" in outcome.calls["rustup"][0]["args"], (
        f"rustup must install the declared version\n{_output(outcome)}"
    )
    for call in outcome.calls["cargo"]:
        assert call["args"].startswith("+1.89.0 check "), (
            f"`cargo {call['args']}` must check under 1.89.0\n{_output(outcome)}"
        )
        assert "--locked" in call["args"].split(), (
            f"`cargo {call['args']}` must use the lock file\n{_output(outcome)}"
        )


def test_every_published_crate_is_checked(tmp_path: Path) -> None:
    """The ``-p`` set equals the five published crates, so omitting one fails."""
    outcome = _run(tmp_path, MANIFEST)
    packages = set()
    for call in outcome.calls["cargo"]:
        words = call["args"].split()
        packages |= {words[i + 1] for i, word in enumerate(words) if word == "-p"}
    assert packages == set(PUBLISHED), (
        f"the checks must cover every published crate\n{_output(outcome)}"
    )


def _invocation(args: str) -> frozenset[str]:
    """Read one Cargo invocation as a set, joining each option to its value."""
    words = iter(args.split())
    return frozenset(
        f"{word} {next(words)}" if word in {"-p", "--features"} else word
        for word in words
    )


def test_the_checks_are_exactly_the_published_builds(tmp_path: Path) -> None:
    """One combined check, then the facade alone under each feature selection."""
    outcome = _run(tmp_path, MANIFEST)
    combined = (
        "+1.89.0 check --locked --lib --bins "
        + " ".join(f"-p {crate}" for crate in PUBLISHED)
        + " --features chutoro/dense,chutoro/text"
    )
    facade = "+1.89.0 check --locked --lib -p chutoro"
    selections = (
        "",
        "--no-default-features",
        "--features dense",
        "--features text",
        "--all-features",
    )
    expected = {_invocation(combined)} | {
        _invocation(f"{facade} {selection}") for selection in selections
    }
    found = {_invocation(call["args"]) for call in outcome.calls["cargo"]}
    assert found == expected, (
        f"unexpected Cargo invocations: {found ^ expected}\n{_output(outcome)}"
    )


@pytest.mark.parametrize(
    "failing",
    ["chutoro/dense,chutoro/text", "--no-default-features", "--all-features"],
)
def test_a_failing_check_fails_the_script(tmp_path: Path, failing: str) -> None:
    """No check's failure is masked by the checks around it."""
    outcome = _run(tmp_path, MANIFEST, {"STUB_FAIL_ON": failing})
    assert outcome.process.returncode != 0, (
        f"a failing check must fail the script\n{_output(outcome)}"
    )
    assert "compiles the published crates" not in outcome.process.stdout, (
        f"the success line must not follow a failure\n{_output(outcome)}"
    )


def test_the_nightly_flags_never_reach_the_stable_compiler(tmp_path: Path) -> None:
    """``RUSTFLAGS`` is blank and an exported encoded value is removed."""
    outcome = _run(
        tmp_path,
        MANIFEST,
        {
            "RUSTFLAGS": "-Zthreads=8",
            "CARGO_ENCODED_RUSTFLAGS": "-Zthreads=8",
        },
    )
    for seen in outcome.calls["cargo"]:
        assert seen["rustflags"].strip("[] ") == "", (
            f"`cargo {seen['args']}` saw RUSTFLAGS {seen['rustflags']}\n"
            f"{_output(outcome)}"
        )
        assert seen["encoded"] == "unset", (
            f"`cargo {seen['args']}` saw CARGO_ENCODED_RUSTFLAGS\n{_output(outcome)}"
        )


def test_the_target_directory_defaults_to_a_separate_tree(tmp_path: Path) -> None:
    """Artefacts land in ``target/msrv``, apart from the pinned nightly's."""
    outcome = _run(tmp_path, MANIFEST)
    targets = {call["target"] for call in outcome.calls["cargo"]}
    assert targets == {str(outcome.root / "target" / "msrv")}, (
        f"every check must use target/msrv, not {targets}\n{_output(outcome)}"
    )


def test_a_caller_may_override_the_target_directory(tmp_path: Path) -> None:
    """An exported ``CARGO_TARGET_DIR`` wins over the default."""
    custom = str(tmp_path / "elsewhere")
    outcome = _run(tmp_path, MANIFEST, {"CARGO_TARGET_DIR": custom})
    targets = {call["target"] for call in outcome.calls["cargo"]}
    assert targets == {custom}, (
        f"every check must use {custom}, not {targets}\n{_output(outcome)}"
    )
