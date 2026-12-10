"""Unit and end-to-end tests for dense benchmark build provenance.

Cargo's artifact records name the executable, features and profile of one
build. The companion build record ties that binary digest to the source
worktree, the applied instrument, the build flags and any uncommitted or
untracked changes, so a decision run can be reproduced.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pytest

import bench_dense_distance_test_support as support
import bench_dense_distance_provenance as provenance


def _git_repo(root: Path, marker: str) -> None:
    """Create a one-commit Git worktree carrying *marker*."""
    (root / "chutoro-benches").mkdir(parents=True)
    (root / "chutoro-benches" / "Cargo.toml").write_text(
        "[package]\nname = \"fixture\"\n", encoding="utf-8"
    )
    (root / "marker.txt").write_text(marker, encoding="utf-8")
    subprocess.run(["/usr/bin/git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["/usr/bin/git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "/usr/bin/git",
            "-C",
            str(root),
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "user.name=Fixture",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )


def _arm_artifacts(
    path: Path, executable: Path, root: Path, features: list[str]
) -> Path:
    """Write one arm's Cargo artifact record and return its path."""
    record = {
        "reason": "compiler-artifact",
        "target": {"name": "dense_distance", "kind": ["bench"]},
        "executable": str(executable),
        "manifest_path": str(root / "chutoro-benches" / "Cargo.toml"),
        "features": features,
        "profile": {"opt_level": "3"},
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def _executable(path: Path) -> Path:
    """Write a placeholder executable file and return it."""
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    return path


def test_build_record_distinguishes_the_two_arms(
    tmp_path: Path, monkeypatch
) -> None:
    """Each arm's record names its own worktree, commit, features and flags."""
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    _git_repo(baseline_root, "baseline")
    _git_repo(candidate_root, "candidate")
    baseline_exe = _executable(tmp_path / "baseline-exe")
    candidate_exe = _executable(tmp_path / "candidate-exe")
    baseline_artifacts = _arm_artifacts(
        tmp_path / "baseline.json", baseline_exe, baseline_root, ["default"]
    )
    candidate_artifacts = _arm_artifacts(
        tmp_path / "candidate.json",
        candidate_exe,
        candidate_root,
        ["default", "simd_avx2"],
    )
    monkeypatch.setenv("RUSTFLAGS", "-D warnings")

    baseline = provenance.build_record(baseline_artifacts)
    candidate = provenance.build_record(candidate_artifacts)

    assert baseline["source_root"] == str(baseline_root.resolve()), baseline
    assert baseline["source_sha"] != candidate["source_sha"], (baseline, candidate)
    assert baseline["source_dirty"] is False, baseline
    assert baseline["features"] == ["default"], baseline
    assert candidate["features"] == ["default", "simd_avx2"], candidate
    assert baseline["rustflags"] == "-D warnings", baseline
    assert baseline["binary_sha256"] == provenance.digest(baseline_exe), baseline
    assert len(str(baseline["worktree_diff_sha256"])) == 64, baseline


@pytest.mark.parametrize(
    "modified",
    [
        pytest.param(b"modified\r\n", id="tracked-crlf-text"),
        pytest.param(b"modified\x00\xff\r\n", id="tracked-binary"),
    ],
)
def test_build_record_covers_untracked_sources(
    tmp_path: Path, modified: bytes
) -> None:
    """Dirty sources, including binary and CRLF changes, restore byte-for-byte."""
    root = tmp_path / "arm"
    _git_repo(root, "committed")
    executable = _executable(tmp_path / "exe")
    artifacts = _arm_artifacts(tmp_path / "artifacts.json", executable, root, [])
    clean = provenance.build_record(artifacts)
    untracked = b"fn added() {}\r\n"

    (root / "marker.txt").write_bytes(modified)
    (root / "untracked_source.rs").write_bytes(untracked)
    dirty = provenance.build_record(artifacts)

    assert clean["source_dirty"] is False, clean
    assert dirty["source_dirty"] is True, dirty
    assert dirty["untracked_files"] == ["untracked_source.rs"], dirty
    assert dirty["worktree_diff_sha256"] != clean["worktree_diff_sha256"], (
        clean,
        dirty,
    )
    assert dirty["patch_retained"] is True, dirty
    assert dirty["patch_encoding"] == "base64", dirty
    assert dirty["untracked_encoding"] == "base64", dirty
    patch = base64.b64decode(dirty["worktree_patch"])
    encoded = dirty["untracked_sources"]
    assert base64.b64decode(encoded["untracked_source.rs"]) == untracked, dirty

    subprocess.run(["/usr/bin/git", "-C", str(root), "checkout", "--", "."], check=True)
    (root / "untracked_source.rs").unlink()
    applied = subprocess.run(
        ["/usr/bin/git", "-C", str(root), "apply", "--binary", "-"],
        input=patch,
        check=False,
        capture_output=True,
    )
    assert applied.returncode == 0, applied.stderr
    for entry, data in encoded.items():
        (root / entry).write_bytes(base64.b64decode(data))
    assert (root / "marker.txt").read_bytes() == modified
    assert (root / "untracked_source.rs").read_bytes() == untracked


def test_build_record_rejects_an_absent_instrument_commit(tmp_path: Path) -> None:
    """An instrument reference must exist in the arm's source repository."""
    root = tmp_path / "arm"
    _git_repo(root, "committed")
    executable = _executable(tmp_path / "exe")
    artifacts = _arm_artifacts(tmp_path / "artifacts.json", executable, root, [])

    with pytest.raises(RuntimeError, match="absent"):
        provenance.build_record(artifacts, "0" * 40)


def _checked_record(executable: Path, **overrides: object) -> dict[str, object]:
    """Return a complete record for the provenance-check tests."""
    record = {
        "binary_sha256": provenance.digest(executable),
        "source_sha": "a" * 40,
        "source_dirty": False,
        "worktree_diff_sha256": "c" * 64,
        "patch_retained": True,
        "instrument_commit": "b" * 40,
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"source_sha": None}, "source_sha", id="missing-source-sha"),
        pytest.param(
            {"source_dirty": True, "patch_retained": False},
            "retained patch",
            id="dirty-unretained",
        ),
    ],
)
def test_checked_build_record_rejects_incomplete_provenance(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    """A decision run refuses a record it cannot reproduce."""
    cli = support.cli_module()
    executable = _executable(tmp_path / "exe")
    path = tmp_path / "build.json"
    path.write_text(json.dumps(_checked_record(executable, **overrides)))

    with pytest.raises(SystemExit, match=message):
        cli._checked_build_record(path, executable, require_instrument=True)


def test_checked_build_record_allows_clean_aa_without_instrument(
    tmp_path: Path,
) -> None:
    """An A/A record needs no instrument commit, unlike a comparison baseline."""
    cli = support.cli_module()
    executable = _executable(tmp_path / "exe")
    path = tmp_path / "build.json"
    path.write_text(json.dumps(_checked_record(executable, instrument_commit=None)))

    checked = cli._checked_build_record(
        path, executable, require_instrument=False
    )
    assert checked is not None, "the clean A/A record must be accepted"
    with pytest.raises(SystemExit, match="instrument_commit"):
        cli._checked_build_record(path, executable, require_instrument=True)


def test_cli_record_build_writes_an_arm_record(tmp_path: Path) -> None:
    """The record-build mode writes the artifact's provenance and exits."""
    cli = support.cli_module()
    executable = _executable(tmp_path / "stub-bench")
    artifacts = _arm_artifacts(
        tmp_path / "artifacts.json",
        executable,
        support.ROOT,
        ["default", "simd_avx2"],
    )
    output = tmp_path / "build.json"

    exit_code = cli.main(
        [
            "--record-build",
            "--artifacts",
            str(artifacts),
            "--output",
            str(output),
        ]
    )

    written = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0, written
    assert written["features"] == ["default", "simd_avx2"], written
    assert written["binary_sha256"] == provenance.digest(executable), written
    assert written["source_sha"] is not None, written
    checked = cli._checked_build_record(
        output, executable, require_instrument=False
    )
    assert checked is not None, "the A/A sequence must accept this record"