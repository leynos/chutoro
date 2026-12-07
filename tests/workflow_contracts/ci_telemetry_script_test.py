"""Contract-test the lane capture script's trust boundary.

The Rust join treats the lane record as hostile; this module holds the script
that produces it to the two properties a long-lived branch depends on: a cache
key is never written, and the event arm is derived from the pull request's
author and fork fields rather than ``github.actor``. The record is exercised
by running the real script with a controlled environment.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import subprocess
import sys
import typing as typ
import zipfile
from pathlib import Path

import pytest
from ci_telemetry_support import EXTRACT_PATH, RECORD_LINE, SCRIPT_PATH, run_finalize


class ArmCase(typ.NamedTuple):
    """One event-arm case: the pull request fields and the expected arm."""

    fork: str
    author: str
    actor: str
    expected: str


def test_the_lane_script_is_executable() -> None:
    """The lane steps invoke the script directly, so Git must mark it so."""
    mode = SCRIPT_PATH.stat().st_mode
    assert mode & 0o111, "scripts/ci-telemetry.sh must be executable in Git"


def _extract(
    tmp_path: Path, entries: list[tuple[str, bytes]]
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Write one archive and run the bounded extractor on it."""
    archive = tmp_path / "artefact.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, data in entries:
            bundle.writestr(name, data)
    destination = tmp_path / "out"
    completed = subprocess.run(
        [sys.executable, str(EXTRACT_PATH), str(archive), str(destination)],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed, destination


def test_a_bounded_artefact_extracts(tmp_path: Path) -> None:
    """A small archive with a safe entry extracts."""
    completed, destination = _extract(tmp_path, [("record.kv", b"x")])
    assert completed.returncode == 0, completed.stderr
    assert (destination / "record.kv").read_bytes() == b"x"


def test_an_empty_archive_leaves_an_existing_destination(tmp_path: Path) -> None:
    """A valid ZIP with no entries must not abort the collector's measurement."""
    completed, destination = _extract(tmp_path, [])
    assert completed.returncode == 0, completed.stderr
    assert destination.is_dir(), "a successful extraction must create its destination"
    assert not list(destination.iterdir())


def test_an_artefact_over_the_entry_bound_is_rejected(tmp_path: Path) -> None:
    """An archive with too many entries is refused before writing."""
    entries = [(f"entry-{index}.kv", b"x") for index in range(65)]
    completed, destination = _extract(tmp_path, entries)
    assert completed.returncode == 1
    assert "bounds" in completed.stderr
    assert not destination.exists(), "a rejected archive must write nothing"


def test_an_artefact_over_the_expanded_bound_is_rejected(tmp_path: Path) -> None:
    """An archive whose expanded size is too large is refused."""
    entries = [("record.kv", b"x" * (33 * 1024 * 1024))]
    completed, destination = _extract(tmp_path, entries)
    assert completed.returncode == 1
    assert not destination.exists(), "a rejected archive must write nothing"


def test_an_artefact_with_a_traversal_path_is_rejected(tmp_path: Path) -> None:
    """An entry that escapes the destination is refused."""
    completed, destination = _extract(tmp_path, [("../escape", b"x")])
    assert completed.returncode == 1
    assert not (tmp_path / "escape").exists()
    assert not destination.exists()


def test_the_lane_record_never_contains_a_cache_key(tmp_path: Path) -> None:
    """A long-lived branch must not receive the keys used to classify a hit."""
    completed, record_path = run_finalize(
        tmp_path,
        TELEMETRY_CACHE_KIND="sccache",
        TELEMETRY_CACHE_RESTORE_OUTCOME="success",
        TELEMETRY_CACHE_HIT="false",
        TELEMETRY_CACHE_MATCHED_KEY="sentinel-matched-key",
        TELEMETRY_CACHE_PRIMARY_KEY="sentinel-primary-key",
        TELEMETRY_CACHE_RESET_OUTCOME="success",
    )
    assert completed.returncode == 0, completed.stderr
    record = record_path.read_text(encoding="utf-8")
    assert "sentinel" not in record, "a cache key leaked into the record"
    assert "cache_restore=prefix-hit" in record, (
        "the restore must be classified as a prefix hit"
    )
    for line in record.splitlines():
        assert RECORD_LINE.match(line), f"unbounded record line: {line!r}"


@pytest.mark.parametrize(
    "case",
    [
        ArmCase("false", "someone", "dependabot[bot]", "pull-request"),
        ArmCase("false", "dependabot[bot]", "someone", "dependabot-fallback"),
        ArmCase("true", "dependabot[bot]", "someone", "fork-fallback"),
    ],
)
def test_the_event_arm_ignores_the_actor(tmp_path: Path, case: ArmCase) -> None:
    """The actor changes when someone pushes; the author does not."""
    completed, record_path = run_finalize(
        tmp_path,
        TELEMETRY_PR_FORK=case.fork,
        TELEMETRY_PR_AUTHOR=case.author,
        GITHUB_ACTOR=case.actor,
    )
    assert completed.returncode == 0, completed.stderr
    assert f"event_arm={case.expected}" in record_path.read_text(encoding="utf-8"), (
        f"the record must carry the {case.expected!r} arm"
    )


def test_a_missing_event_is_refused(tmp_path: Path) -> None:
    """An unrecognised event must not produce a record with a guessed arm."""
    completed, record_path = run_finalize(
        tmp_path, TELEMETRY_EVENT_NAME="repository_dispatch"
    )
    assert completed.returncode != 0, "an unrecognised event must be refused"
    assert not record_path.exists(), "a refused event must not write a record"


def test_a_partial_checkpoint_does_not_reuse_the_previous_file(
    tmp_path: Path,
) -> None:
    """A later checkpoint missing a field must not inherit it from the first."""
    directory = tmp_path / "ci-telemetry"
    directory.mkdir()
    (directory / "disk-after-install.kv").write_text(
        "disk_label=after-install\n"
        "disk_total_bytes=100\n"
        "disk_available_bytes=60\n",
        encoding="utf-8",
    )
    (directory / "disk-after-suite.kv").write_text(
        "disk_label=after-suite\ndisk_total_bytes=100\n",
        encoding="utf-8",
    )
    completed, record_path = run_finalize(tmp_path)
    assert completed.returncode != 0, "a partial checkpoint must be refused"
    assert "disk reading is incomplete" in completed.stderr, (
        "the refusal must name the incomplete reading"
    )
    assert not record_path.exists(), "a refused reading must not write a record"