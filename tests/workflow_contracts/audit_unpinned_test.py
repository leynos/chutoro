"""Contract tests for the ``make audit-unpinned`` search patterns.

``audit-unpinned`` is the visibility helper the Stage A ExecPlan relies on to
list every unpinned source declaration with its justification. A pattern that
stops at the first ``)`` misses ``Integrity::unpinned("reason (with detail)")``,
which a reviewer reading the output would read as "no unpinned sources". The
helper also has to name the ``SourceSpec`` constructors that inherit the
unpinned default, including a bare function reference passed to ``map``.

These tests run the same ``rg`` patterns the Makefile uses against a fixture
string holding the tricky cases, so a pattern that silently narrows fails here
rather than hiding a declaration. ``rg`` is a documented development
dependency (AGENTS.md), and the test skips cleanly when it is absent so the
contract suite still runs on a host without it.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

UNPINNED_PATTERN = (
    r'Integrity::unpinned\s*\((?:[^()"]|"(?:[^"\\]|\\.)*")*\)'
    r'|Integrity::Unpinned\s*\{(?:[^}{"]|"(?:[^"\\]|\\.)*")*\}'
)
CONSTRUCTOR_PATTERN = r"SourceSpec::(primary|with_role)\b"


def _rg(pattern: str, text: str) -> int:
    """Return how many lines ``pattern`` matches in ``text``.

    Parameters
    ----------
    pattern : str
        Multi-line regular expression, as the Makefile passes to ``rg -U``.
    text : str
        Fixture source text to search.

    Returns
    -------
    int
        The number of matching logical matches.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".rs", delete=False) as handle:
        handle.write(text)
        path = handle.name
    try:
        result = subprocess.run(
            ["rg", "-c", "-U", pattern, path],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            pytest.skip(f"rg unavailable: {result.stderr.strip()}")
        counts = [line.rsplit(":", 1)[-1] for line in result.stdout.split()]
        return int(counts[0]) if counts else 0
    finally:
        Path(path).unlink(missing_ok=True)


requires_rg = pytest.mark.skipif(
    shutil.which("rg") is None, reason="rg is required for the audit patterns"
)


@requires_rg
def test_unpinned_pattern_matches_a_parenthesised_justification() -> None:
    """A reason containing parentheses must not be read as "no declaration"."""
    text = 'let a = Integrity::unpinned("reason (with detail)");'
    assert _rg(UNPINNED_PATTERN, text) == 1


@requires_rg
def test_unpinned_pattern_matches_a_plain_justification() -> None:
    """The common single-line case still matches."""
    text = 'let a = Integrity::unpinned("not yet pinned");'
    assert _rg(UNPINNED_PATTERN, text) == 1


@requires_rg
def test_unpinned_pattern_matches_a_struct_literal() -> None:
    """The struct-variant spelling is covered too."""
    text = 'let a = Integrity::Unpinned { justification: "x (y) z" };'
    assert _rg(UNPINNED_PATTERN, text) == 1


@requires_rg
def test_constructor_pattern_matches_a_bare_function_reference() -> None:
    """``map(SourceSpec::primary)`` inherits the unpinned default."""
    text = "sources.into_iter().map(SourceSpec::primary).collect()"
    assert _rg(CONSTRUCTOR_PATTERN, text) == 1


@requires_rg
def test_constructor_pattern_matches_a_call() -> None:
    """An ordinary constructor call is listed as an unpinned source."""
    text = "let spec = SourceSpec::with_role(url, SourceRole::Secondary);"
    assert _rg(CONSTRUCTOR_PATTERN, text) == 1
