"""Cargo artefact resolution and per-arm build provenance for the dense benchmark.

The comparison driver needs the exact binary Cargo built and the source and
build conditions behind it. This module reads Cargo's JSON compiler-artifact
records, resolves the dense benchmark executable, and writes the companion
build record that ties a binary digest to its source commit, uncommitted and
untracked changes, Cargo features and profile, build flags and the applied
instrument commit.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Final

#: Cargo target name of the benchmark binary.
TARGET_NAME: Final = "dense_distance"

#: Repository root of the control checkout, used for its own provenance.
ROOT: Final = Path(__file__).resolve().parent.parent


def _git_in(root: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Git in *root* and return the completed process."""
    return subprocess.run(
        ["/usr/bin/git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


def _git_bytes_in(
    root: Path, *arguments: str
) -> subprocess.CompletedProcess[bytes]:
    """Run Git in *root* and capture its output as exact bytes."""
    return subprocess.run(
        ["/usr/bin/git", "-C", str(root), *arguments],
        check=False,
        capture_output=True,
    )


def source_sha_in(root: Path | None) -> str | None:
    """Return *root*'s HEAD commit, or None when it is not a Git checkout."""
    if root is None:
        return None
    completed = _git_in(root, "rev-parse", "HEAD")
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def source_dirty_in(root: Path | None) -> bool | None:
    """Return whether *root* has tracked or untracked changes, if known."""
    if root is None:
        return None
    completed = _git_in(root, "status", "--porcelain")
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


#: Largest retained patch and untracked text one build record may carry.
MAX_RETAINED_BYTES: Final = 1 << 20


def _empty_changes() -> dict[str, object]:
    """Return the change record when Git cannot describe the worktree."""
    return {
        "worktree_diff_sha256": None,
        "untracked_files": None,
        "worktree_patch": None,
        "patch_encoding": None,
        "untracked_sources": None,
        "untracked_encoding": None,
        "patch_retained": False,
    }


def _untracked_bytes(root: Path, entries: list[str]) -> dict[str, bytes] | None:
    """Return each untracked file's exact bytes, or None when unreadable."""
    contents: dict[str, bytes] = {}
    for entry in entries:
        try:
            contents[entry] = (root / entry).read_bytes()
        except OSError:
            return None
    return contents


def _retained_changes(
    patch: bytes, untracked_sources: dict[str, bytes] | None
) -> dict[str, object]:
    """Return the patch and sources base64-encoded within the retention bound."""
    if untracked_sources is None:
        return {
            "worktree_patch": None,
            "patch_encoding": None,
            "untracked_sources": None,
            "untracked_encoding": None,
            "patch_retained": False,
        }
    encoded_patch = base64.b64encode(patch).decode("ascii")
    encoded = {
        entry: base64.b64encode(data).decode("ascii")
        for entry, data in untracked_sources.items()
    }
    size = len(encoded_patch) + sum(
        len(text.encode("ascii")) for text in encoded.values()
    )
    if size > MAX_RETAINED_BYTES:
        return {
            "worktree_patch": None,
            "patch_encoding": None,
            "untracked_sources": None,
            "untracked_encoding": None,
            "patch_retained": False,
        }
    return {
        "worktree_patch": encoded_patch,
        "patch_encoding": "base64",
        "untracked_sources": encoded,
        "untracked_encoding": "base64",
        "patch_retained": True,
    }


def worktree_changes(root: Path | None) -> dict[str, object]:
    """Return a digest, listing and retained contents of source changes.

    Parameters
    ----------
    root
        Built worktree, or None when the artifact named no source root.

    Returns
    -------
    dict[str, object]
        ``worktree_diff_sha256`` over tracked changes plus every untracked,
        non-ignored file's path and bytes; ``untracked_files`` listing those
        paths; and, when the changes are text within the retention bound,
        ``worktree_patch``, ``untracked_sources`` and ``patch_retained``.
        A dirty tree that cannot be retained is marked so a decision run can
        reject it.
    """
    if root is None:
        return _empty_changes()
    tracked = _git_bytes_in(root, "diff", "--binary", "HEAD")
    untracked = _git_in(root, "ls-files", "--others", "--exclude-standard", "-z")
    if tracked.returncode != 0 or untracked.returncode != 0:
        return _empty_changes()
    entries = sorted(entry for entry in untracked.stdout.split("\0") if entry)
    hasher = hashlib.sha256()
    hasher.update(tracked.stdout)
    for entry in entries:
        hasher.update(entry.encode("utf-8"))
        hasher.update(b"\0")
        path = root / entry
        if path.is_file():
            hasher.update(path.read_bytes())
    return {
        "worktree_diff_sha256": hasher.hexdigest(),
        "untracked_files": entries,
        **_retained_changes(tracked.stdout, _untracked_bytes(root, entries)),
    }


def source_sha() -> str | None:
    """Return the control checkout's HEAD commit, or None when unknown."""
    return source_sha_in(ROOT)


def source_dirty() -> bool | None:
    """Return whether the control checkout has changes, if known."""
    return source_dirty_in(ROOT)


def bench_executable(record: dict[str, object]) -> Path | None:
    """Return the executable named by one Cargo artifact record, if any."""
    if record.get("reason") != "compiler-artifact":
        return None
    target = record.get("target")
    if not isinstance(target, dict):
        return None
    if target.get("name") != TARGET_NAME:
        return None
    kind = target.get("kind")
    if not isinstance(kind, list) or "bench" not in kind:
        return None
    executable = record.get("executable")
    return Path(str(executable)).resolve() if executable else None


def dense_artifact(artifacts: Path) -> dict[str, object] | None:
    """Return the compiler-artifact record naming the dense benchmark."""
    for line in artifacts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if bench_executable(record) is not None:
            return record
    return None


def resolve_executable(artifacts: Path) -> Path:
    """Resolve the benchmark executable from Cargo's JSON artifact records.

    Parameters
    ----------
    artifacts
        File written by ``cargo bench --no-run --message-format=json``.

    Returns
    -------
    Path
        The single executable Cargo reported for the dense benchmark.

    Raises
    ------
    SystemExit
        If no record or more than one distinct record names the binary.
    """
    matches: set[Path] = set()
    for line in artifacts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        executable = bench_executable(json.loads(line))
        if executable is not None:
            matches.add(executable)
    if len(matches) != 1:
        raise SystemExit(
            f"{artifacts}: expected exactly one {TARGET_NAME} executable, "
            f"found {sorted(str(path) for path in matches)}"
        )
    return matches.pop()


def digest(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_root(record: dict[str, object]) -> Path | None:
    """Return the worktree root named by an artifact's manifest path."""
    manifest = record.get("manifest_path")
    if not manifest:
        return None
    return Path(str(manifest)).resolve().parent.parent


def _check_instrument(root: Path | None, instrument_commit: str | None) -> None:
    """Raise when an instrument commit cannot be found in the source repo."""
    if instrument_commit is None:
        return
    if root is None:
        raise RuntimeError("an instrument commit requires a source root")
    found = _git_in(root, "cat-file", "-e", f"{instrument_commit}^{{commit}}")
    if found.returncode != 0:
        raise RuntimeError(
            f"instrument commit {instrument_commit} is absent from {root}"
        )


def _artifact_identity(record: dict[str, object]) -> dict[str, object]:
    """Return the features and profile recorded for one artifact."""
    features = record.get("features")
    profile = record.get("profile")
    return {
        "features": [str(feature) for feature in features]
        if isinstance(features, list)
        else None,
        "profile": str(profile) if profile is not None else None,
    }


def build_record(
    artifacts: Path, instrument_commit: str | None = None
) -> dict[str, object]:
    """Return the provenance of one built benchmark binary.

    Run this in the build environment immediately after `cargo bench --no-run`,
    so `RUSTFLAGS` and the worktree state describe that build rather than a
    later driver invocation.

    Parameters
    ----------
    artifacts
        File written by `cargo bench --no-run --message-format=json`.
    instrument_commit
        Commit whose paths were checked out into this worktree to apply the
        benchmark instrument, when the arm is the recorded base.

    Returns
    -------
    dict[str, object]
        Binary digest, source root and commit, dirty state, a digest and
        listing of applied changes, Cargo features and profile, the build's
        `RUSTFLAGS`, and the instrument commit.

    Raises
    ------
    RuntimeError
        If the artifact names no dense executable, or an instrument commit
        that is not present in the source repository.
    """
    record = dense_artifact(artifacts)
    executable = bench_executable(record) if record is not None else None
    if record is None or executable is None:
        raise RuntimeError(f"{artifacts}: no {TARGET_NAME} executable record")
    root = _source_root(record)
    _check_instrument(root, instrument_commit)
    changes = worktree_changes(root)
    identity = _artifact_identity(record)
    return {
        "executable": str(executable),
        "binary_sha256": digest(executable),
        "source_root": str(root) if root is not None else None,
        "source_sha": source_sha_in(root),
        "source_dirty": source_dirty_in(root),
        "worktree_diff_sha256": changes["worktree_diff_sha256"],
        "untracked_files": changes["untracked_files"],
        "worktree_patch": changes["worktree_patch"],
        "patch_encoding": changes["patch_encoding"],
        "untracked_sources": changes["untracked_sources"],
        "untracked_encoding": changes["untracked_encoding"],
        "patch_retained": changes["patch_retained"],
        "features": identity["features"],
        "profile": identity["profile"],
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "instrument_commit": instrument_commit,
    }