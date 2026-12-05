"""Run the release workflow's steps against stand-ins, not just read them.

The workflow contracts pin which step runs where. These tests execute the
steps themselves, so a step that always succeeds, or checks the wrong thing,
fails here rather than on release day: the ancestry check against a real
repository, the consumer smoke build against stand-in ``cargo`` and a fake
installed CLI, and the tool installation through ``make --dry-run``.

Run these tests with ``make test-workflow-contracts``.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import typing as typ
from pathlib import Path

import pytest
import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RELEASE = REPOSITORY_ROOT / ".github" / "workflows" / "release.yml"
SMOKE = REPOSITORY_ROOT / "scripts" / "release" / "consumer-smoke.sh"
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "Release Test",
    "GIT_AUTHOR_EMAIL": "release-test@example.invalid",
    "GIT_COMMITTER_NAME": "Release Test",
    "GIT_COMMITTER_EMAIL": "release-test@example.invalid",
}


def _step_command(name: str) -> str:
    """Return the command of one named ``require-main`` step."""
    job = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))["jobs"]["require-main"]
    (command,) = [step["run"] for step in job["steps"] if step.get("name") == name]
    return command


def _ancestry_command() -> str:
    """Return the command the ``require-main`` job runs."""
    return _step_command("Require a commit that is on main")


def _tag_command() -> str:
    """Return the command that checks the tag's commit."""
    return _step_command("Require the tag to name this commit")


def _git(cwd: Path, *arguments: str) -> str:
    """Run one Git command with a fixed identity and return its output."""
    environment = {"PATH": os.environ["PATH"], "HOME": str(cwd), **GIT_IDENTITY}
    return subprocess.run(
        ["git", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


class _Clone(typ.NamedTuple):
    """A clone whose ``origin/main`` is known, with one commit off it."""

    path: Path
    on_main: str
    off_main: str


@pytest.fixture
def clone(tmp_path: Path) -> _Clone:
    """Build an origin with two commits on ``main`` and a clone of it.

    The off-main commit branches from the first commit, as a release tagged on
    an unmerged branch would.
    """
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "--quiet", "--initial-branch=main")
    _git(origin, "commit", "--quiet", "--allow-empty", "-m", "first")
    first = _git(origin, "rev-parse", "HEAD")
    _git(origin, "commit", "--quiet", "--allow-empty", "-m", "second")
    on_main = _git(origin, "rev-parse", "HEAD")
    _git(origin, "switch", "--quiet", "--create", "feature", first)
    _git(origin, "commit", "--quiet", "--allow-empty", "-m", "unmerged")
    off_main = _git(origin, "rev-parse", "HEAD")
    _git(origin, "switch", "--quiet", "main")
    copy = tmp_path / "clone"
    _git(tmp_path, "clone", "--quiet", "--no-local", str(origin), str(copy))
    _git(copy, "fetch", "--quiet", "origin", "feature")
    return _Clone(copy, on_main, off_main)


@pytest.mark.parametrize(("commit", "expected"), [("on_main", 0), ("off_main", 1)])
def test_the_ancestry_step_accepts_only_a_commit_on_main(
    clone: _Clone, commit: str, expected: int
) -> None:
    """The step succeeds for a commit on ``main`` and fails for any other."""
    completed = subprocess.run(
        ["bash", "-c", _ancestry_command()],
        cwd=clone.path,
        env={"PATH": os.environ["PATH"], "GITHUB_SHA": getattr(clone, commit)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == expected, completed.stderr


@pytest.mark.parametrize(
    ("tag", "commit", "expected"),
    [
        pytest.param("v1.0.0", "on_main", 0, id="tag-names-commit"),
        pytest.param("v1.0.0", "off_main", 1, id="tag-names-another-commit"),
        pytest.param("v2.0.0", "on_main", 1, id="missing-tag"),
    ],
)
def test_the_tag_step_accepts_only_a_tag_that_names_the_release_commit(
    clone: _Clone, tag: str, commit: str, expected: int
) -> None:
    """The step succeeds for the tag's own commit and fails for any other."""
    _git(clone.path, "tag", "v1.0.0", clone.on_main)
    completed = subprocess.run(
        ["bash", "-c", _tag_command()],
        cwd=clone.path,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_SHA": getattr(clone, commit),
            "GITHUB_REF_NAME": tag,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == expected, completed.stderr


class _Smoke(typ.NamedTuple):
    """The outcome of one smoke run and the stand-in calls it made."""

    status: int
    output: str
    calls: list[str]


RELEASE_VERSION = "0.1.0-beta1"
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
            "chutoro-cli",
        )
    ]
}


def _stand_in(directory: Path, name: str, log: Path, body: str = "") -> None:
    """Write an executable that records its arguments, then runs ``body``."""
    script = directory / name
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s %s\\n" "{name}" "$*" >>"{log}"\n'
        f"{body}\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


def _expected_outputs(directory: Path) -> None:
    """Write the documented text-cluster outputs the fake CLI prints."""
    sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "release"))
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
        'if [[ ${1:-} == --help ]]; then echo usage; exit 0; fi\n'
        'if [[ ${FAKE_CLI_MISMATCH:-0} == 1 ]]; then echo wrong; exit 0; fi\n'
        'cat "$EXPECTED_DIR/$(basename "${!#}")"\n',
        encoding="utf-8",
    )
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    return cli


def _run_smoke(
    tmp_path: Path,
    *arguments: str,
    cargo_run_exit: int = 0,
    cli_mismatch: bool = False,
) -> _Smoke:
    """Run the smoke script with stand-ins for cargo and the installed CLI.

    ``uv`` delegates to the real tool so the consumer helper runs, while
    ``cargo`` records its calls, serves synthetic metadata, and installs the
    stand-in CLI. The fake CLI prints the documented output for the input file
    it is given.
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
    _stand_in(bin_directory, "uv", log, f'exec {shlex.quote(uv)} "$@"')
    _stand_in(
        bin_directory,
        "cargo",
        log,
        'case "${1:-}" in\n'
        '  run) exit "${FAKE_CARGO_RUN_EXIT:-0}" ;;\n'
        '  metadata) cat "$FAKE_METADATA" ;;\n'
        "  install)\n"
        '    root=""; previous=""\n'
        '    for argument in "$@"; do\n'
        '      if [[ $previous == --root ]]; then root=$argument; fi\n'
        '      previous=$argument\n'
        "    done\n"
        '    mkdir -p "$root/bin" && cp "$FAKE_CLI" "$root/bin/chutoro-cli"\n'
        '    chmod +x "$root/bin/chutoro-cli" ;;\n'
        "esac",
    )
    completed = subprocess.run(
        [str(SMOKE), *arguments],
        env={
            **os.environ,
            "PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}",
            "EXPECTED_DIR": str(expected),
            "FAKE_CLI": str(cli),
            "FAKE_METADATA": str(metadata),
            "FAKE_CARGO_RUN_EXIT": str(cargo_run_exit),
            "FAKE_CLI_MISMATCH": "1" if cli_mismatch else "0",
        },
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


def test_the_smoke_no_longer_reads_a_minimum_rust_version() -> None:
    """The consumer uses the runner's pinned toolchain, not a manifest field."""
    script = SMOKE.read_text(encoding="utf-8")
    assert "rust-version" not in script
    assert "rustup" not in script


def test_the_smoke_builds_each_example_and_installs_the_exact_cli(
    tmp_path: Path,
) -> None:
    """Every selected example runs, and the CLI is installed from crates.io."""
    result = _run_smoke(tmp_path, RELEASE_VERSION)

    assert result.status == 0, result.output
    runs = [call for call in result.calls if call.startswith("cargo run ")]
    assert len(runs) == 6, runs
    (install,) = [call for call in result.calls if call.startswith("cargo install ")]
    assert f"--version ={RELEASE_VERSION}" in install
    assert "--locked" in install
    assert install.endswith(" chutoro-cli")
    assert any(call.startswith("cargo metadata ") for call in result.calls)
    assert result.output.count("printed the documented output") == 2
    assert "built and ran from crates.io alone" in result.output


def test_the_smoke_fails_when_an_example_does_not_build(tmp_path: Path) -> None:
    """A failing consumer build fails the smoke before the CLI is installed."""
    result = _run_smoke(tmp_path, RELEASE_VERSION, cargo_run_exit=101)

    assert result.status == 101
    assert not any(call.startswith("cargo install ") for call in result.calls)
    assert "built and ran from crates.io alone" not in result.output


def test_the_smoke_fails_when_the_cli_output_differs(tmp_path: Path) -> None:
    """Documented output is compared, not merely printed."""
    result = _run_smoke(tmp_path, RELEASE_VERSION, cli_mismatch=True)

    assert result.status != 0
    assert "printed the documented output" not in result.output


def _dry_run(target: str, *variables: str) -> str:
    """Return the commands ``target`` would run with ``variables`` set."""
    return subprocess.run(
        ["make", "--no-print-directory", "--dry-run", target, *variables],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def test_the_tool_is_installed_from_the_lock_without_running_it() -> None:
    """``install-lading`` syncs the locked project and runs nothing else."""
    (command,) = _dry_run("install-lading").splitlines()
    assert "sync --python 3.14 --project tools/lading --locked" in command
    assert " run " not in command


def test_the_upload_runs_only_what_was_installed() -> None:
    """``publish-crates`` cannot sync, while ``publish-check`` stays locked."""
    upload = _dry_run("publish-crates", "EXPECTED_DIGESTS=/candidate/digests")
    assert "--project tools/lading --no-sync lading publish" in upload
    assert "--locked lading" not in upload
    rehearsal = _dry_run("publish-check")
    assert "--project tools/lading --locked lading publish" in rehearsal


@pytest.mark.parametrize(
    ("lading_status", "companion", "expected_error"),
    [
        pytest.param(0, "verified", "", id="verified"),
        pytest.param(7, "verified", "digest mismatch", id="lading-refuses-digest"),
        pytest.param(0, "mismatch", "rehearsal did not verify", id="report-refused"),
    ],
)
def test_the_rehearsal_checks_exit_status_and_report(
    tmp_path: Path, lading_status: int, companion: str, expected_error: str
) -> None:
    """A mismatch from lading or from its printed report fails CI."""
    workflow = RELEASE.with_name("release-package.yml")
    steps = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["package"]["steps"]
    (command,) = (step["run"] for step in steps if "make publish-check" in step.get("run", ""))

    candidate = tmp_path / "release-candidate"
    candidate.mkdir()
    crates = ["wireframe", "wireframe_testing"]
    record = {
        "commit": "a" * 40,
        "tag": "",
        "crates": [
            {"name": name, "version": "1.0.0", "sha256": byte * 64}
            for name, byte in zip(crates, "ab", strict=True)
        ],
    }
    (candidate / "candidate.json").write_text(json.dumps(record), encoding="utf-8")

    calls = tmp_path / "calls"
    # Keep uv's interpreter selection. The workflow contracts can run on
    # Python 3.13 while the release commands request Python 3.14.
    uv = shutil.which("uv")
    assert uv is not None, "running this workflow contract requires uv"
    _stand_in(tmp_path, "uv", calls, f'exec {shlex.quote(uv)} "$@"')
    first = "- wireframe 1.0.0: verified (dry-run publish archive matches)"
    second = f"- wireframe_testing 1.0.0: {companion} (dry-run publish archive matches)"
    report = ("Archive checks against expected-digests:", first, second)
    print_report = "printf '%s\\n' " + " ".join(shlex.quote(line) for line in report)
    _stand_in(
        tmp_path,
        "make",
        calls,
        f"{print_report}\nprintf '%s\\n' 'digest mismatch' >&2\nexit {lading_status}"
        if lading_status
        else print_report,
    )

    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=REPOSITORY_ROOT,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    if expected_error:
        assert completed.returncode != 0
        assert expected_error in completed.stderr
    else:
        assert completed.returncode == 0, completed.stderr
