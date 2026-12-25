"""Hold every tree sweep to the same treatment of transient directories.

Test workers run concurrently, so a directory can vanish between a sweep
queuing it and listing it. Each sweep that walks the tree is driven here over
one that does.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import collections.abc as cabc
import shutil
from pathlib import Path

import pytest
from cargo_packages_reading import _manifests
from kani_source_sweep import _source_files
from rust_test_discovery import discovered_tests

_TEST_SOURCE = "#[test]\nfn builds() { let c = trybuild::TestCases::new(); }\n"


def _found_manifests(root: Path) -> list[str]:
    """Return the manifests the package sweep finds below `root`."""
    return [path.relative_to(root).as_posix() for path in _manifests(root)]


def _found_sources(root: Path) -> list[str]:
    """Return the Rust sources the Kani sweep finds below `root`."""
    return sorted(path.relative_to(root).as_posix() for path in _source_files(root))


def _found_tests(root: Path) -> list[str]:
    """Return the files the compile-contract sweep reads below `root`."""
    return sorted(discovered_tests(root).values())


_SWEEPS = [
    pytest.param(_found_manifests, "Cargo.toml", id="manifests"),
    pytest.param(_found_sources, "lib.rs", id="kani-sources"),
    pytest.param(_found_tests, "tests/harness.rs", id="compile-contracts"),
]


def _plant(directory: Path, relative: str) -> None:
    """Write a file every sweep would report at `relative` in `directory`."""
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_TEST_SOURCE, encoding="utf-8")


@pytest.mark.parametrize(("sweep", "relative"), _SWEEPS)
def test_a_directory_removed_before_listing_is_skipped(
    sweep: cabc.Callable[[Path], list[str]],
    relative: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sweep reports everything else when a queued directory vanishes."""
    _plant(tmp_path / "kept", relative)
    doomed = tmp_path / "doomed"
    doomed.mkdir()
    real_iterdir = Path.iterdir

    def vanishing_iterdir(path: Path) -> cabc.Iterator[Path]:
        """Remove the doomed directory just before it is listed."""
        if path.name == doomed.name:
            shutil.rmtree(path)
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", vanishing_iterdir)

    assert sweep(tmp_path) == [f"kept/{relative}"], "the other files must remain"
    assert not doomed.exists(), "the sweep must have reached the removed directory"


@pytest.mark.parametrize(("sweep", "relative"), _SWEEPS)
def test_the_hypothesis_database_is_not_entered(
    sweep: cabc.Callable[[Path], list[str]],
    relative: str,
    tmp_path: Path,
) -> None:
    """Nothing below `.hypothesis` is source, whatever it is called."""
    _plant(tmp_path / "kept", relative)
    _plant(tmp_path / ".hypothesis", relative)

    assert sweep(tmp_path) == [f"kept/{relative}"], "`.hypothesis` must be pruned"
