"""Exercise the release announcement script against a stand-in ``gh``."""

from __future__ import annotations

import os
import stat
import subprocess
import typing as typ
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPOSITORY_ROOT / "scripts" / "release"


class _Gh(typ.NamedTuple):
    """Describe one scripted ``gh`` and what it recorded."""

    status: int
    calls: list[str]


def _run_github_release(tmp_path: Path, tag: str, view: str) -> _Gh:
    """Run the release script against a stand-in ``gh``.

    ``view`` is the stand-in's answer to ``gh release view``.
    """
    log = tmp_path / "calls"
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$*" >>"{log}"\n'
        f'if [[ "$1 $2" == "release view" ]]; then {view}; fi\n',
        encoding="utf-8",
    )
    gh.chmod(gh.stat().st_mode | stat.S_IXUSR)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "wireframe-1.0.0.crate").write_bytes(b"crate")
    completed = subprocess.run(
        [str(SCRIPTS / "github-release.sh"), tag, str(candidate)],
        env={"PATH": f"{gh.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    return _Gh(completed.returncode, log.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize(
    ("tag", "prerelease"), [("v1.0.0", False), ("v1.0.0-alpha1", True)]
)
def test_a_new_release_stays_a_draft_until_its_assets_are_attached(
    tmp_path: Path, tag: str, prerelease: bool
) -> None:
    """Create, upload, then publish, marking a pre-release as one."""
    result = _run_github_release(tmp_path, tag, "exit 1")
    assert result.status == 0
    verbs = [" ".join(call.split()[:2]) for call in result.calls]
    assert verbs == ["release view", "release create", "release upload", "release edit"]
    create, upload = result.calls[1], result.calls[2]
    assert "--draft" in create and "--verify-tag" in create
    assert ("--prerelease" in create) is prerelease
    assert "wireframe-1.0.0.crate" in upload and "SHA256SUMS" in upload
    expected_edit = f"release edit {tag} --draft=false"
    if prerelease:
        expected_edit += " --prerelease"
    assert result.calls[3] == expected_edit


def test_an_interrupted_beta_draft_gains_the_prerelease_flag(
    tmp_path: Path,
) -> None:
    """A draft created without the flag is marked as a prerelease on promotion."""
    result = _run_github_release(tmp_path, "v1.0.0-beta1", "echo true")
    assert result.status == 0
    assert result.calls[2] == "release edit v1.0.0-beta1 --draft=false --prerelease"


def test_an_interrupted_draft_is_completed(tmp_path: Path) -> None:
    """A draft left by a failed run is filled and published, not recreated."""
    result = _run_github_release(tmp_path, "v1.0.0", "echo true")
    assert result.status == 0
    assert [call.split()[1] for call in result.calls] == ["view", "upload", "edit"]


def test_a_public_release_is_left_alone(tmp_path: Path) -> None:
    """Published assets are never replaced."""
    result = _run_github_release(tmp_path, "v1.0.0", "echo false")
    assert result.status == 0
    assert [call.split()[1] for call in result.calls] == ["view"]
