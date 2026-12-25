"""Execute the consumer smoke script against a packaged candidate.

Before publication the script builds the documented examples against unpacked
candidate archives. These contracts drive it with the stand-ins of the registry
smoke contracts, and show that it redirects only the linked libraries, needs
nothing from the registry, and fails on an incomplete candidate.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

from release_consumer_smoke_test import RELEASE_VERSION, RUST_EXAMPLES, _run_smoke

LIBRARIES = ("chutoro-core", "chutoro-providers-dense", "chutoro-providers-text")


def _candidate(directory: Path, crates: tuple[str, ...]) -> Path:
    """Write an archive for each crate, laid out as Cargo packages it."""
    directory.mkdir()
    for crate in crates:
        stem = f"{crate}-{RELEASE_VERSION}"
        manifest = directory / "Cargo.toml"
        manifest.write_text("[package]\n", encoding="utf-8")
        with tarfile.open(directory / f"{stem}.crate", "w:gz") as archive:
            archive.add(manifest, arcname=f"{stem}/Cargo.toml")
    return directory


def test_a_candidate_is_built_without_the_registry_release(tmp_path: Path) -> None:
    """Every example runs with each library patched to its unpacked archive."""
    candidate = _candidate(tmp_path / "candidate", LIBRARIES)

    result = _run_smoke(tmp_path, RELEASE_VERSION, str(candidate))

    assert result.status == 0, result.output
    cargo = [call for call in result.calls if call.startswith("cargo ")]
    assert len(cargo) == len(RUST_EXAMPLES), cargo
    for call in cargo:
        for library in LIBRARIES:
            assert f"patch.crates-io.{library}.path=" in call, (
                f"{library} is not patched to its archive in: {call}"
            )
        assert "chutoro-cli" not in call, f"the CLI must not be patched: {call}"
    assert "built and ran from the packaged candidate" in result.output, result.output


def test_an_incomplete_candidate_fails_before_cargo_runs(tmp_path: Path) -> None:
    """A missing library archive cannot silently fall back to crates.io."""
    candidate = _candidate(tmp_path / "candidate", LIBRARIES[:-1])

    result = _run_smoke(tmp_path, RELEASE_VERSION, str(candidate))

    assert result.status != 0, result.output
    assert not any(call.startswith("cargo ") for call in result.calls), (
        f"Cargo ran for an incomplete candidate: {result.calls}"
    )
