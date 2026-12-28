"""Read whether a nextest filterset selects one named test of one package.

This is deliberately not a filterset evaluator: it evaluates each `test(...)`
matcher against one name, answers yes only where no other conjunct narrows the
selection away, and fails closed on all other syntax.

Re-use policy: import from :mod:`trybuild_override_test` only.
"""

from __future__ import annotations

import fnmatch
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

#: A matcher that is not a regex: `=` is equality, `#` a glob, and `~` or no
#: prefix containment. Escapes, braces and classes are left unread.
_PLAIN = re.compile(r"(?P<operator>[=~#]?)(?P<text>[0-9A-Za-z_:*?-]+)")

#: Regex syntax that Rust's `regex` and Python's `re` read alike. An allow-list,
#: because the two read some spellings differently (`a*+`, `[[:alpha:]]`), and
#: Python accepts lookaround and backreferences, which Rust rejects.
_SHARED_REGEX = re.compile(
    r"""(?: [0-9A-Za-z_:-]
          | \\[dDwWsSbB/.-]
          | \[ \^? (?: [0-9A-Za-z]-[0-9A-Za-z] | [0-9A-Za-z_:] )+ \]
          | \( (?:\?:)? (?![?*+{])
          | [).^$|]
          | (?: [*+?] | \{\d+(?:,\d*)?\} ) \?? (?![*+?{])
        )*""",
    re.VERBOSE,
)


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


def _regex_selects(source: str, name: str) -> bool:
    """Return whether a `/regex/` matcher's body is readable and finds ``name``.

    Examples
    --------
    >>> _regex_selects("^a_b", "a_b_c")
    True
    >>> _regex_selects("a(?!x)", "a_b_c")
    False
    """
    if _SHARED_REGEX.fullmatch(source) is None:
        return False
    try:
        return re.search(source, name) is not None
    except re.error:
        return False


def _matcher_selects(matcher: str, name: str) -> bool:
    """Return whether nextest's `test(matcher)` would select ``name``.

    Examples
    --------
    >>> _matcher_selects("a_b", "a_b_c")
    True
    >>> _matcher_selects("=a_b", "a_b_c")
    False
    >>> _matcher_selects("#a_*", "a_b_c")
    True
    >>> _matcher_selects("/a_b_c-other/", "a_b_c")
    False
    """
    if matcher.startswith("/"):
        return _regex_selects(matcher[1:-1], name)
    found = _PLAIN.fullmatch(matcher)
    if found is None:
        return False
    if found["operator"] == "=":
        return found["text"] == name
    if found["operator"] == "#":
        return fnmatch.fnmatchcase(name, found["text"])
    return found["text"] in name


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
    return kind == "test" and _matcher_selects(matcher, name)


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
    """Return whether a filter is known to select this test.

    One branch of the filter's union must be an intersection in which every
    conjunct is either a `package(...)` naming the owning package or a
    `test(...)` whose matcher selects the name, with at least one of the latter.

    ``name`` is the bare function name, which is the whole name nextest matches
    only for a test outside every module.

    Anything else names nothing here. Evaluating a filterset is nextest's work,
    and a reader that guessed at set arithmetic would be the same defect one
    layer down; failing closed costs an override that must be written as a
    positive union, and says so.

    Examples
    --------
    >>> _names_test("test(/a_b_c|d_e/)", "a_b_c", "p")
    True
    >>> _names_test("test(/a_b_c-other/)", "a_b_c", "p")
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
