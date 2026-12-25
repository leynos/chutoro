"""Read whether a nextest filterset selects one named test of one package.

This is deliberately not a filterset evaluator: it answers yes only for a
positive naming that no other conjunct narrows away, and fails closed on
anything it would have to evaluate.

Re-use policy: import from :mod:`trybuild_override_test` only.
"""

from __future__ import annotations

import pathlib
import re

import tomllib

#: One predicate, with a `/regex/` matcher or a plain one. A matcher holding
#: parentheses outside a regex is not read.
_PREDICATE = re.compile(
    r"\s*(?P<kind>\w+)\(\s*(?P<matcher>/(?:\\.|[^/\\])*/|[^()/]*?)\s*\)\s*"
)

#: What may join two predicates. Every other operator, grouping and negation is
#: left unread, because `not test(/costly/)` and `all() - test(/costly/)` both
#: name `costly` and both exclude it.
_JOINER = re.compile(r"[&|+]|(?:and|or)\b")

#: The joiners that start a new branch of a union; the rest bind tighter.
_UNION_JOINERS = frozenset({"|", "+", "or"})


def _branches(filter_text: str) -> list[list[tuple[str, str]]] | None:
    """Split a filter into the conjunctions its union joins.

    Returns ``None`` for any filter that is not predicates joined by unions and
    intersections.

    Examples
    --------
    >>> _branches("package(a) & test(/b|c/) | test(d)")
    [[('package', 'a'), ('test', '/b|c/')], [('test', 'd')]]
    >>> _branches("not test(d)") is None
    True
    """
    branches: list[list[tuple[str, str]]] = [[]]
    position = 0
    while (found := _PREDICATE.match(filter_text, position)) is not None:
        branches[-1].append((found["kind"], found["matcher"]))
        if found.end() == len(filter_text):
            return branches
        joiner = _JOINER.match(filter_text, found.end())
        if joiner is None:
            break
        if joiner[0] in _UNION_JOINERS:
            branches.append([])
        position = joiner.end()
    return None


def _admits(predicate: tuple[str, str], name: str, package: str) -> bool:
    """Return whether one conjunct is known to keep the named test selected.

    Examples
    --------
    >>> _admits(("package", "=a-b"), "c", "a-b")
    True
    >>> _admits(("test", "/^unrelated$/"), "c", "a-b")
    False
    >>> _admits(("binary", "c"), "c", "a-b")
    False
    """
    kind, matcher = predicate
    if kind == "package":
        return matcher.removeprefix("=") == package
    boundary = rf"(?<![0-9A-Za-z_]){re.escape(name)}(?![0-9A-Za-z_])"
    return kind == "test" and re.search(boundary, matcher) is not None


def _selects_by_name(branch: list[tuple[str, str]], name: str, package: str) -> bool:
    """Return whether a conjunction names the test and nothing narrows it away."""
    return any(kind == "test" for kind, _ in branch) and all(
        _admits(predicate, name, package) for predicate in branch
    )


def _package_name(source: pathlib.Path) -> str:
    """Return the name of the package whose manifest lies nearest ``source``.

    Raises
    ------
    FileNotFoundError
        If no directory above ``source`` holds a ``Cargo.toml``.
    """
    for directory in source.parents:
        manifest = directory / "Cargo.toml"
        if manifest.is_file():
            document = tomllib.loads(manifest.read_text(encoding="utf-8"))
            return document["package"]["name"]
    message = f"no package manifest lies above {source}"
    raise FileNotFoundError(message)


def _names_test(filter_text: str, name: str, package: str) -> bool:
    """Return whether a filter names this test rather than one containing it.

    One branch of the filter's union must be an intersection in which every
    conjunct is either a `package(...)` naming the owning package or a
    `test(...)` carrying the name, with at least one of the latter.

    A substring test is not enough. `dataset_recipe` is a substring of
    `dataset_recipe_phase_order`, so a filter naming the longer test would
    report the shorter one as covered and leave it on the base allowance.
    Identifier boundaries are required on both sides.

    Anything else names nothing here. Evaluating a filterset is nextest's work,
    and a reader that guessed at set arithmetic would be the same defect one
    layer down; failing closed costs an override that must be written as a
    positive union, and says so.

    Examples
    --------
    >>> _names_test("test(/a_b_c|d_e/)", "a_b_c", "p")
    True
    >>> _names_test("test(/a_b_c/)", "a_b", "p")
    False
    >>> _names_test("test(/a_b_c/) & test(/^other$/)", "a_b_c", "p")
    False
    >>> _names_test("not test(/a_b_c/)", "a_b_c", "p")
    False
    """
    return any(
        _selects_by_name(branch, name, package)
        for branch in _branches(filter_text) or []
    )
