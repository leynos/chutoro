"""Contract tests for the README copies that crates.io shows.

`chutoro` and `chutoro-core` publish the repository `README.md` as their
crates.io page. crates.io resolves a relative link from the crate's own
directory in the repository, so the repository README's `docs/users-guide.md`
would point at `chutoro/docs/users-guide.md`, which does not exist. Each crate
therefore carries a copy of the repository README with its relative links
rewritten to resolve from the crate directory, as `lading bump` adopts it, and
names that copy with `readme = "README.md"`. The crate must not inherit the
workspace README: `cargo publish` sends the text of the file the local manifest
names, so an inherited `../README.md` would reach crates.io with the original
links even though the archive holds the copy.

These tests pin that arrangement: each crate names its own copy, each copy says what the
repository README says, and every relative link in a copy names a file that
exists. A copy is compared with its whitespace and link targets set aside,
because `make fmt` rewraps the copy after the prefixed links lengthen its lines.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

#: Crates whose crates.io page is an adopted copy of the repository README.
README_CRATES = ("chutoro", "chutoro-core")

_LINK_TARGET = re.compile(r"(\]\()([^)\s]+)(\))")
_SAFE = re.compile(r"^([a-z][a-z0-9+.-]*:|/|#)", re.IGNORECASE)


def prose(text: str) -> str:
    """Return ``text`` with link targets blanked and whitespace collapsed.

    >>> prose("See the\\n[guide](docs/a.md).") == prose("See the [guide](../docs/a.md).")
    True
    """
    return " ".join(_LINK_TARGET.sub(r"\1\3", text).split())


def relative_targets(text: str) -> list[str]:
    """Return the relative link targets in ``text``, without any fragment.

    >>> relative_targets("[a](docs/x.md#top) [b](#top) [c](https://e.org)")
    ['docs/x.md']
    """
    targets = (match.group(2) for match in _LINK_TARGET.finditer(text))
    return [target.split("#", 1)[0] for target in targets if not _SAFE.match(target)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("[g](../docs/g.md)", ["../docs/g.md"], id="relative"),
        pytest.param("[g](../docs/g.md#part)", ["../docs/g.md"], id="fragment-dropped"),
        pytest.param("[top](#quick-start)", [], id="anchor"),
        pytest.param("[site](https://example.org/a.md)", [], id="absolute"),
        pytest.param("[mail](mailto:a@example.org)", [], id="scheme"),
    ],
)
def test_relative_targets_selects_what_resolves_against_the_crate(
    text: str, expected: list[str]
) -> None:
    """Only targets resolved against a directory are returned."""
    assert relative_targets(text) == expected


def test_prose_notices_a_changed_word() -> None:
    """A stale copy differs from the README in its words, not just its links."""
    assert prose("[guide](docs/a.md) explains") != prose("[guide](docs/a.md) describes")


@pytest.mark.parametrize("crate", README_CRATES)
def test_the_crate_publishes_its_own_copy(crate: str) -> None:
    """Each crate names its own copy, which is what `cargo publish` sends."""
    manifest = tomllib.loads((ROOT / crate / "Cargo.toml").read_text(encoding="utf-8"))
    assert manifest["package"]["readme"] == "README.md"


@pytest.mark.parametrize("crate", README_CRATES)
def test_the_copy_matches_the_repository_readme(crate: str) -> None:
    """The copy says what the repository README says, apart from its links."""
    copy = (ROOT / crate / "README.md").read_text(encoding="utf-8")
    assert prose(copy) == prose(README.read_text(encoding="utf-8"))


@pytest.mark.parametrize("crate", README_CRATES)
def test_every_relative_link_in_the_copy_resolves(crate: str) -> None:
    """A relative link names a repository file when read from the crate."""
    directory = ROOT / crate
    copy = (directory / "README.md").read_text(encoding="utf-8")
    targets = relative_targets(copy)
    assert targets, "the copy should link into the repository"
    missing = [target for target in targets if not (directory / target).is_file()]
    assert missing == []
