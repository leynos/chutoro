"""Specify how the scheduled check finds the newest published release."""

import json
import pathlib
import urllib.error

import pytest
from crates_io_transport_support import FakeOpener, FakeResponse, missing_response
from release_published_survey import main

CRATES = ("alpha", "beta")
URL = "https://crates.io/api/v1/crates/alpha"


def _history(*versions: str, yanked: tuple[str, ...] = ()) -> FakeResponse:
    """Return the registry's answer for a crate holding ``versions``."""
    records = [
        {"num": num, "checksum": "ab", "yanked": num in yanked} for num in versions
    ]
    body = {"crate": {"num_versions": len(records)}, "versions": records}
    return FakeResponse(200, json.dumps(body).encode())


def _survey(
    root: pathlib.Path, *outcomes: FakeResponse | BaseException
) -> tuple[int, str]:
    """Survey a scripted registry, returning the exit code and outputs."""
    order = ", ".join(f'"{name}"' for name in CRATES)
    (root / "lading.toml").write_text(f"[publish]\norder = [{order}]\n")
    output = root / "github-output"
    arguments = ["--workspace-root", str(root), "--github-output", str(output)]
    status = main(arguments, opener=FakeOpener(*outcomes))
    return status, output.read_text(encoding="utf-8") if output.exists() else ""


def test_nothing_published_is_an_explicit_skip(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Absence of every crate succeeds, says so, and names no version."""
    absent = (missing_response(URL), missing_response(URL))

    assert _survey(tmp_path, *absent) == (0, "version=\n")
    assert "Fresh consumer skipped" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("versions", "newest"),
    [
        pytest.param(("0.1.0", "0.2.0", "0.1.1"), "0.2.0", id="core"),
        pytest.param(("1.0.0-rc.1", "1.0.0"), "1.0.0", id="release-over-prerelease"),
        pytest.param(("1.0.0-rc.10", "1.0.0-rc.9"), "1.0.0-rc.10", id="numeric"),
        pytest.param(("0.9.0", "1.0.0-alpha1"), "1.0.0-alpha1", id="newer-prerelease"),
    ],
)
def test_the_newest_version_follows_semantic_precedence(
    tmp_path: pathlib.Path, versions: tuple[str, ...], newest: str
) -> None:
    """The registry's listing order does not decide which release is checked."""
    outcomes = (_history(*versions), _history(*versions))

    assert _survey(tmp_path, *outcomes) == (0, f"version={newest}\n")


def test_a_yanked_version_is_not_checked(tmp_path: pathlib.Path) -> None:
    """A reader cannot resolve a yanked version, so neither does the check."""
    answer = ("0.1.0", "0.2.0")
    outcomes = (
        _history(*answer, yanked=("0.2.0",)),
        _history(*answer, yanked=("0.2.0",)),
    )

    assert _survey(tmp_path, *outcomes) == (0, "version=0.1.0\n")


def test_a_release_only_some_crates_hold_is_still_checked(
    tmp_path: pathlib.Path,
) -> None:
    """An incomplete release must reach the consumer check and fail there."""
    outcomes = (_history("0.2.0"), missing_response(URL))

    assert _survey(tmp_path, *outcomes) == (0, "version=0.2.0\n")


@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(FakeResponse(503, b"busy"), id="server-error"),
        pytest.param(FakeResponse(200, b"[]"), id="wrong-shape"),
        pytest.param(FakeResponse(200, b"<html>"), id="not-json"),
        pytest.param(urllib.error.URLError("offline"), id="offline"),
        pytest.param(_history("1.0.0+build"), id="unexpected-version"),
    ],
)
def test_an_unreadable_registry_is_a_failure_not_a_skip(
    tmp_path: pathlib.Path,
    outcome: FakeResponse | BaseException,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Uncertainty must never read as "nothing is published"."""
    assert _survey(tmp_path, outcome, missing_response(URL)) == (1, "")
    assert "::error" in capsys.readouterr().err
