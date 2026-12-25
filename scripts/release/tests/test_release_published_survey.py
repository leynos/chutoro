"""Specify how the scheduled check finds the newest published release."""

import json
import pathlib
import urllib.error
import urllib.request

import pytest
from crates_io_transport_support import FakeOpener, FakeResponse, missing_response
from hypothesis import given, settings
from hypothesis import strategies as st
from release_published_survey import _precedence, latest_published, main

CRATES = ("alpha", "beta")
URL = "https://crates.io/api/v1/crates/alpha"
PROPERTY_CRATES = ("alpha", "beta", "gamma")

#: A Semantic Versioning number: no leading zeros, often several digits.
_NUMBER = r"(0|[1-9][0-9]{0,3})"
#: A prerelease identifier, numeric or holding at least one non-digit.
_IDENTIFIER = rf"({_NUMBER}|[0-9]{{0,2}}[A-Za-z-][0-9A-Za-z-]{{0,4}})"
_CORES = st.from_regex(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}", fullmatch=True)
_PRERELEASES = st.from_regex(rf"{_IDENTIFIER}(\.{_IDENTIFIER}){{0,3}}", fullmatch=True)


def _history(*versions: str, yanked: tuple[str, ...] = ()) -> FakeResponse:
    """Return the registry's answer for a crate holding ``versions``."""
    records = [
        {"num": num, "checksum": "ab", "yanked": num in yanked} for num in versions
    ]
    body = {"crate": {"num_versions": len(records)}, "versions": records}
    return FakeResponse(200, json.dumps(body).encode())


def _survey(
    root: pathlib.Path,
    *outcomes: FakeResponse | BaseException,
    order: tuple[str, ...] = CRATES,
) -> tuple[int, str]:
    """Survey a scripted registry, returning the exit code and outputs."""
    names = ", ".join(f'"{name}"' for name in order)
    (root / "lading.toml").write_text(f"[publish]\norder = [{names}]\n")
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
@pytest.mark.parametrize(
    "order",
    [pytest.param(CRATES, id="as-listed"), pytest.param(CRATES[::-1], id="reversed")],
)
def test_the_newest_version_follows_semantic_precedence(
    tmp_path: pathlib.Path,
    versions: tuple[str, ...],
    newest: str,
    order: tuple[str, ...],
) -> None:
    """Neither the listing order nor the crate order decides what is checked."""
    # One crate holds only the first version; the other holds the whole case.
    histories = {"alpha": versions[:1], "beta": versions[::-1]}
    outcomes = (_history(*histories[name]) for name in order)

    assert _survey(tmp_path, *outcomes, order=order) == (0, f"version={newest}\n")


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


@pytest.mark.parametrize(
    "manifest",
    [
        pytest.param(None, id="missing-lading-toml"),
        pytest.param("[publish\n", id="invalid-toml"),
        pytest.param("[publish]\norder = []\n", id="no-publish-order"),
    ],
)
def test_an_unreadable_workspace_is_a_failure_not_a_skip(
    tmp_path: pathlib.Path,
    manifest: str | None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without a release order there is no answer, so no version is written."""
    if manifest is not None:
        (tmp_path / "lading.toml").write_text(manifest)
    output = tmp_path / "github-output"
    arguments = ["--workspace-root", str(tmp_path), "--github-output", str(output)]

    assert main(arguments, opener=FakeOpener()) == 1
    assert not output.exists() or "version=" not in output.read_text(encoding="utf-8")
    assert "::error" in capsys.readouterr().err


@st.composite
def _histories(draw: st.DrawFn) -> dict[str, tuple[list[str], tuple[str, ...]]]:
    """Generate each crate's listed versions and the ones it has yanked.

    Crates draw from one pool built on a few cores, so versions repeat within
    and between histories, and releases meet their own prereleases.
    """
    cores = draw(st.lists(_CORES, min_size=1, max_size=3))
    version = st.builds(
        lambda core, prerelease: f"{core}-{prerelease}" if prerelease else core,
        st.sampled_from(cores),
        st.none() | _PRERELEASES,
    )
    pool = st.sampled_from(draw(st.lists(version, min_size=1, max_size=8)))
    histories = {}
    for crate in PROPERTY_CRATES:
        listed = draw(st.lists(pool, max_size=6))
        yanked = draw(st.lists(st.sampled_from(listed), unique=True)) if listed else []
        histories[crate] = (listed, tuple(yanked))
    return histories


def _latest(
    histories: dict[str, tuple[list[str], tuple[str, ...]]], crates: tuple[str, ...]
) -> str | None:
    """Ask for the newest version, answering each request by the crate it names."""

    def opener(request: urllib.request.Request, *, timeout: float) -> FakeResponse:
        """Return the named crate's history."""
        listed, yanked = histories[request.full_url.rsplit("/", 1)[-1]]
        return _history(*listed, yanked=yanked)

    return latest_published(opener, crates)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(histories=_histories())
def test_the_selected_version_is_maximal_among_the_unyanked(
    histories: dict[str, tuple[list[str], tuple[str, ...]]],
) -> None:
    """Any crate's unyanked version counts, and none outranks the one chosen."""
    served = {
        version
        for listed, yanked in histories.values()
        for version in listed
        if version not in yanked
    }

    selected = _latest(histories, PROPERTY_CRATES)

    if not served:
        assert selected is None
        return
    assert selected in served
    assert all(_precedence(other) <= _precedence(selected) for other in served)


@settings(max_examples=200, deadline=None, derandomize=True)
@given(histories=_histories(), data=st.data())
def test_crate_order_and_duplicates_do_not_change_the_selection(
    histories: dict[str, tuple[list[str], tuple[str, ...]]], data: st.DataObject
) -> None:
    """Reordering or repeating crates and records leaves the answer unchanged."""
    crates = data.draw(st.permutations(PROPERTY_CRATES), label="crate order")
    repeated = data.draw(
        st.lists(st.sampled_from(PROPERTY_CRATES), max_size=3), label="repeated crates"
    )
    shuffled = {
        crate: (data.draw(st.permutations(listed + listed)), yanked)
        for crate, (listed, yanked) in histories.items()
    }

    assert _latest(shuffled, (*crates, *repeated)) == _latest(
        histories, PROPERTY_CRATES
    )


@settings(max_examples=200, deadline=None, derandomize=True)
@given(core=_CORES, prerelease=_PRERELEASES)
def test_a_release_outranks_its_own_prerelease(core: str, prerelease: str) -> None:
    """The final release is always newer than any candidate for it."""
    assert _precedence(f"{core}-{prerelease}") < _precedence(core)
