"""Execute the registry consumer smoke script against stand-ins.

The smoke script runs outside the checkout. These contracts drive it with a
``cargo`` stand-in that records its calls and serves synthetic metadata, and a
fake installed CLI that prints the documented output for its input file. They
prove the script builds every selected example, installs the exact CLI from
crates.io, compares the documented output, and fails when either step does.
They also prove the examples and the CLI are checked again on the declared
minimum Rust version, and that a failure there fails the script.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
import typing as typ
from pathlib import Path

import pytest
from release_stand_ins import RECORD_PATCHES, stand_in

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "release"))
from release_consumer import RUST_EXAMPLES

SMOKE = REPOSITORY_ROOT / "scripts" / "release" / "consumer-smoke.sh"


class _Harness(typ.NamedTuple):
    """Paths the smoke script reads or writes during one run."""

    bin_directory: Path
    expected: Path
    cli: Path
    metadata: Path
    log: Path
    leaked_home: Path
    leaked_xdg: Path
    leaked_xdg_dirs: Path


class _Behaviour(typ.NamedTuple):
    """How the stand-ins misbehave during one smoke run."""

    cargo_run_exit: int = 0
    cli_mismatch: bool = False
    floor_failure: str = ""


_WELL_BEHAVED = _Behaviour()


class _Step(typ.NamedTuple):
    """A workflow step's ``run`` command and the environment it adds."""

    run: str
    env: dict[str, str]


class _Smoke(typ.NamedTuple):
    """The outcome of one smoke run and the stand-in calls it made."""

    status: int
    output: str
    calls: list[str]


RELEASE_VERSION = "0.1.0-alpha2"
FLOOR = tomllib.loads(
    (REPOSITORY_ROOT / "Cargo.toml").read_text(encoding="utf-8")
)["workspace"]["package"]["rust-version"]
METADATA = {
    "packages": [
        {
            "name": name,
            "version": RELEASE_VERSION,
            "source": "registry+https://github.com/rust-lang/crates.io-index",
        }
        for name in (
            "chutoro-core",
            "chutoro-providers-dense",
            "chutoro-providers-text",
            "chutoro",
            "chutoro-cli",
        )
    ]
}


def _expected_outputs(directory: Path) -> None:
    """Write the documented text-cluster outputs the fake CLI prints."""
    from release_consumer import load_examples

    examples = load_examples(REPOSITORY_ROOT)
    (directory / "words.txt").write_text(
        examples["readme-cli-output"].body, encoding="utf-8"
    )
    (directory / "fruit.txt").write_text(
        examples["guide-cli-text-output"].body, encoding="utf-8"
    )


def _fake_cli(directory: Path) -> Path:
    """Write a stand-in chutoro-cli that replays the documented output."""
    cli = directory / "fake-cli"
    cli.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ -n ${ENV_LOG:-} ]]; then\n'
        '  {\n'
        '    echo "HOME=${HOME:-}"\n'
        '    echo "XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-}"\n'
        '    echo "XDG_CONFIG_DIRS=${XDG_CONFIG_DIRS:-}"\n'
        '    echo "CHUTORO_CMDS_TEXT_NAME=${CHUTORO_CMDS_TEXT_NAME:-}"\n'
        '    echo "CHUTORO_CMDS_PARQUET_NAME=${CHUTORO_CMDS_PARQUET_NAME:-}"\n'
        '    echo "CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE=${CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE:-}"\n'
        '    echo "CHUTORO_CMDS_RUN_MAX_BYTES=${CHUTORO_CMDS_RUN_MAX_BYTES:-}"\n'
        '  } >>"$ENV_LOG"\n'
        '  echo "---" >>"$ENV_LOG"\n'
        'fi\n'
        'if [[ ${1:-} == --help ]]; then echo usage; exit 0; fi\n'
        'if [[ ${FAKE_CLI_MISMATCH:-0} == 1 ]]; then echo wrong; exit 0; fi\n'
        'cat "$EXPECTED_DIR/$(basename "${!#}")"\n',
        encoding="utf-8",
    )
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    return cli


def _install_cargo_stand_in(bin_directory: Path, log: Path) -> None:
    """Write a cargo stand-in that records calls, serves metadata, installs."""
    stand_in(
        bin_directory,
        "cargo",
        log,
        'argv=("$@"); if [[ ${argv[0]:-} == +* ]]; then argv=("${argv[@]:1}"); fi\n'
        f"{RECORD_PATCHES}"
        'if [[ ${argv[0]:-} == check ]]; then\n'
        '  name=$(basename "$PWD")\n'
        '  cp Cargo.toml "$MANIFESTS/$name.toml"\n'
        '  echo "$name $CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS" >>"$MANIFESTS/policy"\n'
        '  [[ ${FAKE_FLOOR_FAILURE:-} != "$name" ]] || exit 101\n'
        'fi\n'
        'if [[ ${argv[0]:-} == install && ${1:-} == "+$FAKE_FLOOR" ]]; then\n'
        '  [[ ${FAKE_FLOOR_FAILURE:-} != install ]] || exit 101\n'
        'fi\n'
        'case "${argv[0]:-}" in\n'
        '  run) exit "${FAKE_CARGO_RUN_EXIT:-0}" ;;\n'
        '  metadata) cat "$FAKE_METADATA" ;;\n'
        "  install)\n"
        '    root=""; previous=""\n'
        '    for argument in "${argv[@]}"; do\n'
        '      if [[ $previous == --root ]]; then root=$argument; fi\n'
        '      previous=$argument\n'
        "    done\n"
        '    mkdir -p "$root/bin" && cp "$FAKE_CLI" "$root/bin/chutoro-cli"\n'
        '    chmod +x "$root/bin/chutoro-cli" ;;\n'
        "esac",
    )


def _smoke_environment(
    harness: _Harness,
    behaviour: _Behaviour,
) -> dict[str, str]:
    """Build the caller environment, including the leaked configuration inputs."""
    return {
        **os.environ,
        "PATH": f"{harness.bin_directory}{os.pathsep}{os.environ['PATH']}",
        "EXPECTED_DIR": str(harness.expected),
        "FAKE_CLI": str(harness.cli),
        "FAKE_METADATA": str(harness.metadata),
        "FAKE_CARGO_RUN_EXIT": str(behaviour.cargo_run_exit),
        "FAKE_CLI_MISMATCH": "1" if behaviour.cli_mismatch else "0",
        "FAKE_FLOOR": FLOOR,
        "FAKE_FLOOR_FAILURE": behaviour.floor_failure,
        "MANIFESTS": str(harness.log.parent / "manifests"),
        "ENV_LOG": str(harness.log),
        "HOME": str(harness.leaked_home),
        "RUSTUP_HOME": os.environ.get("RUSTUP_HOME", str(Path.home() / ".rustup")),
        "XDG_CONFIG_HOME": str(harness.leaked_xdg),
        "XDG_CONFIG_DIRS": str(harness.leaked_xdg_dirs),
        "CHUTORO_CMDS_TEXT_NAME": "leaked-text",
        "CHUTORO_CMDS_PARQUET_NAME": "leaked-parquet",
        "CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE": "99",
        "CHUTORO_CMDS_RUN_MAX_BYTES": "99G",
    }


def _run_smoke(
    tmp_path: Path,
    *arguments: str,
    behaviour: _Behaviour = _WELL_BEHAVED,
    step: _Step | None = None,
) -> _Smoke:
    """Run the smoke script with stand-ins for cargo, rustup, and the CLI.

    ``uv`` delegates to the real tool so the consumer helper runs, while
    ``cargo`` records its calls, serves synthetic metadata, and installs the
    stand-in CLI. The fake CLI prints the documented output for the input file
    it is given. A ``step`` replaces the direct script call with that command,
    run from the repository root as the workflow runs it.
    """
    bin_directory = tmp_path / "bin"
    bin_directory.mkdir()
    log = tmp_path / "calls"
    log.touch()
    expected = tmp_path / "expected"
    expected.mkdir()
    _expected_outputs(expected)
    cli = _fake_cli(tmp_path)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps(METADATA), encoding="utf-8")
    uv = shutil.which("uv")
    assert uv is not None, "running this workflow contract requires uv"
    stand_in(bin_directory, "uv", log, f'exec {shlex.quote(uv)} "$@"')
    stand_in(
        bin_directory,
        "rustup",
        log,
        'if [[ ${1:-} == show ]]; then echo "stand-in-toolchain (default)"; fi',
    )
    (tmp_path / "manifests").mkdir()
    _install_cargo_stand_in(bin_directory, log)
    harness = _Harness(
        bin_directory=bin_directory,
        expected=expected,
        cli=cli,
        metadata=metadata,
        log=tmp_path / "cli-env.log",
        leaked_home=tmp_path / "leaked-home",
        leaked_xdg=tmp_path / "leaked-xdg",
        leaked_xdg_dirs=tmp_path / "leaked-xdg-dirs",
    )
    completed = subprocess.run(
        ["bash", "-e", "-c", step.run] if step else [str(SMOKE), *arguments],
        cwd=REPOSITORY_ROOT if step else None,
        env={**_smoke_environment(harness, behaviour), **(step.env if step else {})},
        capture_output=True,
        text=True,
        check=False,
    )
    return _Smoke(
        completed.returncode,
        completed.stdout + completed.stderr,
        log.read_text(encoding="utf-8").splitlines(),
    )


def test_the_smoke_needs_exactly_one_version(tmp_path: Path) -> None:
    """A missing version is a usage error, before any toolchain is touched."""
    result = _run_smoke(tmp_path)
    assert result.status == 2
    assert "usage" in result.output
    assert result.calls == []


def test_the_smoke_pins_the_repository_toolchain() -> None:
    """Cargo run outside the checkout must use the repository's toolchain."""
    script = SMOKE.read_text(encoding="utf-8")

    assert 'toolchain=$(cd "$repo_root" && rustup show active-toolchain)' in script
    assert script.count('cargo "+$toolchain"') == 3


def test_the_smoke_builds_each_example_and_installs_the_exact_cli(
    tmp_path: Path,
) -> None:
    """Every selected example runs, and the CLI is installed from crates.io."""
    result = _run_smoke(tmp_path, RELEASE_VERSION)

    assert result.status == 0, result.output
    runs = [call for call in result.calls if call.startswith("cargo ") and " run " in call]
    assert len(runs) == len(RUST_EXAMPLES), runs
    install, floor_install = [
        call
        for call in result.calls
        if call.startswith("cargo ") and " install " in call
    ]
    assert floor_install.startswith(f"cargo +{FLOOR} install ")
    assert f"--version ={RELEASE_VERSION} --locked" in floor_install
    assert f"--version ={RELEASE_VERSION}" in install
    assert "--locked" in install
    assert "--registry crates-io" in install
    assert install.endswith(" chutoro-cli")
    assert any(call.startswith("cargo ") and " metadata " in call for call in result.calls)
    assert result.output.count("printed the documented output") == 2
    assert "built and ran from crates.io alone" in result.output


def test_the_smoke_fails_when_an_example_does_not_build(tmp_path: Path) -> None:
    """A failing consumer build fails the smoke before the CLI is installed."""
    result = _run_smoke(tmp_path, RELEASE_VERSION, behaviour=_Behaviour(cargo_run_exit=101))

    assert result.status == 101
    assert not any(
        call.startswith("cargo ") and " install " in call for call in result.calls
    )
    assert "built and ran from crates.io alone" not in result.output


def test_the_smoke_fails_when_the_cli_output_differs(tmp_path: Path) -> None:
    """Documented output is compared, not merely printed."""
    result = _run_smoke(tmp_path, RELEASE_VERSION, behaviour=_Behaviour(cli_mismatch=True))

    assert result.status != 0
    assert "printed the documented output" not in result.output


def test_the_smoke_isolates_cli_configuration_from_the_runner(
    tmp_path: Path,
) -> None:
    """Every released CLI call receives an isolated configuration environment."""
    result = _run_smoke(tmp_path, RELEASE_VERSION)

    assert result.status == 0, result.output
    log = (tmp_path / "cli-env.log").read_text(encoding="utf-8")
    blocks = [block for block in log.split("---\n") if block.strip()]
    assert len(blocks) == 3, f"expected help plus two cases, got {len(blocks)}"
    inherited_home = str(tmp_path / "leaked-home")
    inherited_xdg = str(tmp_path / "leaked-xdg")
    inherited_xdg_dirs = str(tmp_path / "leaked-xdg-dirs")
    for block in blocks:
        values = dict(
            line.split("=", 1) for line in block.splitlines() if "=" in line
        )
        for key in (
            "CHUTORO_CMDS_TEXT_NAME",
            "CHUTORO_CMDS_PARQUET_NAME",
            "CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE",
            "CHUTORO_CMDS_RUN_MAX_BYTES",
        ):
            assert values[key] == "", f"{key} must be unset for the CLI"
        assert values["HOME"] not in ("", inherited_home)
        assert values["XDG_CONFIG_HOME"] not in ("", inherited_xdg)
        assert values["XDG_CONFIG_DIRS"] not in ("", inherited_xdg_dirs)


def test_the_smoke_checks_every_example_on_the_declared_floor(
    tmp_path: Path,
) -> None:
    """The floor is installed, then used under both resolvers."""
    result = _run_smoke(tmp_path, RELEASE_VERSION)

    assert result.status == 0, result.output
    install = f"rustup toolchain install {FLOOR} --profile minimal --no-self-update"
    checks = [call for call in result.calls if " check " in call]
    assert checks == [f"cargo +{FLOOR} check --bins"] * 2
    assert result.calls.index(install) < result.calls.index(checks[0])
    manifests = tmp_path / "manifests"
    for resolver in ("3", "2"):
        manifest = tomllib.loads(
            (manifests / f"floor-resolver{resolver}.toml").read_text(encoding="utf-8")
        )
        assert manifest["package"]["rust-version"] == FLOOR
        assert manifest["workspace"]["resolver"] == resolver
    assert (manifests / "policy").read_text(encoding="utf-8").splitlines() == [
        "floor-resolver3 fallback",
        "floor-resolver2 allow",
    ]
    assert f"Rust {FLOOR} examples with resolver 2: passed" in result.output
    assert f"Rust {FLOOR} examples with resolver 3: passed" in result.output


@pytest.mark.parametrize(
    ("failure", "label"),
    [
        ("floor-resolver3", "examples with resolver 3"),
        ("floor-resolver2", "examples with resolver 2"),
        ("install", f"install of chutoro-cli {RELEASE_VERSION}"),
    ],
)
def test_a_floor_failure_fails_the_smoke_after_every_floor_check(
    tmp_path: Path, failure: str, label: str
) -> None:
    """One floor failure is fatal, and the other outcomes are still recorded."""
    result = _run_smoke(
        tmp_path, RELEASE_VERSION, behaviour=_Behaviour(floor_failure=failure)
    )

    assert result.status == 1, result.output
    assert f"Rust {FLOOR} {label}: FAILED" in result.output
    assert result.output.count(": passed") == 2
    assert "built and ran from crates.io alone" not in result.output
