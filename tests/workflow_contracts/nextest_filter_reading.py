"""Read whether a nextest filterset selects one named test of one package.

This is deliberately not a filterset evaluator: it answers yes only for a
positive naming that no package predicate contradicts, and fails closed on
anything it would have to evaluate.

Re-use policy: import from :mod:`trybuild_override_test` only.
"""

from __future__ import annotations

import pathlib
import re

import tomllib

#: An operator that removes tests from a filterset rather than adding them.
#: `not test(/costly/)` and `all() - test(/costly/)` both name `costly` and
#: both exclude it, so a reader that looks for the name in the text reports
#: coverage exactly where nextest applies none.
_EXCLUDING_OPERATOR = re.compile(r"(?:^|[^\w])(?:not\b|!|-)")


#: A `package(...)` predicate, capturing its matcher. A matcher this cannot
#: read whole, such as a regex holding parentheses, is captured in part and so
#: equals no package name.
_PACKAGE_PREDICATE = re.compile(r"\bpackage\(([^)]*)\)")


def _selects_package(filter_text: str, package: str) -> bool:
    """Return whether every package constraint in a filter admits ``package``.

    A union of differently constrained branches fails closed, like the
    excluding operators below.

    Examples
    --------
    >>> _selects_package("package(=a-b) & test(/c/)", "a-b")
    True
    >>> _selects_package("package(a) & test(/c/)", "a-b")
    False
    >>> _selects_package("test(/c/)", "a-b")
    True
    """
    return all(
        matcher.strip().removeprefix("=") == package
        for matcher in _PACKAGE_PREDICATE.findall(filter_text)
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

    A `package(...)` predicate naming another package selects nothing of this
    one, however well the test's name matches.

    A substring test is not enough. `dataset_recipe` is a substring of
    `dataset_recipe_phase_order`, so a filter naming the longer test would
    report the shorter one as covered and leave it on the base allowance.
    Identifier boundaries are required on both sides.

    A filter carrying an excluding operator names nothing here. Evaluating a
    filterset is nextest's work, and a reader that guessed at set arithmetic
    would be the same defect one layer down; failing closed costs an override
    that must be written as a positive union, and says so.

    Examples
    --------
    >>> _names_test("test(/a_b_c|d_e/)", "a_b_c", "p")
    True
    >>> _names_test("test(/a_b_c/)", "a_b", "p")
    False
    >>> _names_test("not test(/a_b_c/)", "a_b_c", "p")
    False
    >>> _names_test("all() - test(/a_b_c/)", "a_b_c", "p")
    False
    """
    if _EXCLUDING_OPERATOR.search(filter_text):
        return False
    if not _selects_package(filter_text, package):
        return False
    return (
        re.search(rf"(?<![0-9A-Za-z_]){re.escape(name)}(?![0-9A-Za-z_])", filter_text)
        is not None
    )
