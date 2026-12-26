"""Discover the tests that pay a nested build's cost.

A ``trybuild`` harness or a spawned nested ``cargo`` costs what a cold build
costs, so those tests need an allowance of their own. Finding them is a
per-test reading rather than a per-file one: the defect this contract exists to
catch is a sibling left on the base allowance, not a whole file that missed the
list. The sweep also maps each test to its file, which is what the override
contract compares.

Re-use policy: import from :mod:`trybuild_override_test` only.
"""

from __future__ import annotations

import pathlib
import re
import typing as typ

from rust_call_graph import (
    _Function,
    _costly_declarations,
    _module_spans,
    _scope_at,
)
from rust_scanning import (
    _Region,
    _blank,
    _brace_depths,
    _literal_spans,
    _matching_brace,
    _regions,
)
from rust_source_reading import (
    COST_MARKERS,
    _ANY_FUNCTION,
    _ATTRIBUTE_PATH,
    _TEST_ATTRIBUTES,
    _body_span,
    _declarations,
    _normalised,
)
from tree_walking import IGNORED_DIRECTORIES, listed
from workflow_support import ROOT as REPO_ROOT


#: The opening of an ``impl`` or ``trait`` block, whose functions a bare call
#: cannot name. Anchored at the line's start, so ``impl Trait`` in a signature
#: is not read as a block.
_MEMBER_BLOCK = re.compile(
    r"^[ \t]*(?:pub(?:\s*\([^)]*\))?[ \t]+)?(?:unsafe[ \t]+)?(?:impl|trait)\b[^{]*\{",
    re.MULTILINE,
)


def _is_attribute(stripped: str) -> bool:
    """Report whether a line is an attribute's opening line.

    Rust writes `#` and `[` as separate tokens, so `# [tokio::test]` opens an
    attribute exactly as `#[tokio::test]` does. Testing for the adjacent pair
    would stop the walk at a spaced attribute and lose the test it decorates.
    """
    return stripped.startswith("#[") or stripped.startswith("# [")


def _attributes_before(text: str) -> list[str]:
    """Return the lines before a signature, innermost first, attributes joined.

    An attribute may span lines. `#[tokio::test(\n    flavor = "multi_thread"\n)]`
    and an `#[case(...)]` with a long value are both ordinary Rust, and a
    line-wise walk meets `)]` first: it is not an attribute opening, so the walk
    stopped there and the test above it was never found. That under-reports,
    which is the direction nothing else catches, because the test simply drops
    out of discovery rather than failing anything.

    A continuation is joined to the `#[` that opened it. The join is driven by
    that opening rather than by counting brackets, because the caller keeps
    string literals intact and a bracket inside one would throw a count off.
    """
    joined: list[str] = []
    pending: list[str] = []
    for line in reversed(text.rstrip().split("\n")):
        stripped = line.strip()
        if pending:
            pending.insert(0, stripped)
            if _is_attribute(stripped):
                joined.append(" ".join(pending))
                pending = []
            continue
        if stripped.endswith("]") and not _is_attribute(stripped):
            pending = [stripped]
            continue
        joined.append(stripped)
    # An unterminated run is not an attribute; its lines are returned as they
    # were so the walk sees code and stops, rather than silently swallowing
    # everything above the signature.
    joined.extend(pending)
    return joined


def _is_test(text: str, start: int) -> bool:
    """Return whether the declaration at `start` is attributed as a test.

    Attributes are read backwards from the signature, because `#[cfg(...)]`
    and doc comments may sit between the two.

    Returns
    -------
    bool
        True when one of the preceding attributes names a test attribute.
    """
    for line in _attributes_before(text[:start]):
        stripped = line
        # The caller walks the comment-blanked source, so a comment between the
        # attribute and the signature arrives here as a line of spaces. Nothing
        # tests for a comment prefix, because none survives the blanking; the
        # walk steps over the blank instead. A walk that stopped at it found no
        # attribute at all, and the test it was reading paid a nested build's
        # cost with nothing naming an allowance for it.
        if not stripped:
            continue
        # Rust permits spacing around `::`, so `#[tokio :: test]` is the same
        # attribute as `#[tokio::test]`. Normalising first keeps the attribute
        # set and the recognition of it from disagreeing over whitespace.
        found = _ATTRIBUTE_PATH.match(_normalised(stripped))
        if found is not None and found["path"] in _TEST_ATTRIBUTES:
            return True
        if not _is_attribute(stripped):
            return False
    return False


def _declared_functions(text: str) -> list[_Function]:
    """Return every function the source declares, in declaration order.

    Markers are sought with literals kept, because one of them contains a
    string. Calls are sought in ``code``, with literals blanked too, so that a
    helper's name quoted in a message is not read as a call.

    A function declared inside another is read as its own declaration and
    blanked from the enclosing one, whose body does not run it.
    """
    regions = _regions(text)
    # Comments blanked and literals kept, so every index below is the source's
    # own. Normalising the whole source first would change its length and the
    # spans would no longer line up.
    source = _blank(text, (region for region in regions if region.is_comment))
    code = _blank(text, regions)
    literals = _literal_spans(regions)
    members = _member_offsets(code)
    declarations = [
        (match, _body_span(source, literals, match.end()))
        for match in _declarations(source, literals, _ANY_FUNCTION)
    ]
    extents = [_extent(match, span) for match, span in declarations]
    # Modules and function bodies both limit where a declaration is visible.
    scopes = sorted(_module_spans(code) + [span for _, span in declarations if span])
    functions: list[_Function] = []
    for match, span in declarations:
        if span is None:
            continue
        texts = _without_nested((source, code), span, extents)
        function = _read_function(match, texts, span)
        offset = match.start("name")
        functions.append(
            function._replace(
                is_member=offset in members, scope=_scope_at(offset, scopes)
            )
        )
    return functions


def _extent(match: re.Match[str], span: tuple[int, int] | None) -> _Region:
    """Return a declaration's whole extent, signature and any body.

    A bodyless declaration, as in an `extern` block, extends to its match.
    """
    end = match.end() if span is None else span[1]
    return _Region(match.start(), end, is_comment=False)


def _without_nested(
    texts: tuple[str, str], span: tuple[int, int], extents: list[_Region]
) -> tuple[str, str]:
    """Blank from both texts the declarations starting inside ``span``."""
    nested = [e for e in extents if span[0] <= e.start < span[1]]
    source, code = texts
    return _blank(source, nested), _blank(code, nested)


def _member_offsets(code: str) -> set[int]:
    """Return the offsets lying directly inside an ``impl`` or ``trait`` block.

    A function nested in a method's body sits one level deeper, so it stays a
    free function.
    """
    depths = _brace_depths(code)
    offsets: set[int] = set()
    for header in _MEMBER_BLOCK.finditer(code):
        opening = header.end() - 1
        closing = _matching_brace(code, depths, opening)
        offsets.update(
            offset
            for offset in range(opening + 1, closing or len(code))
            if depths[offset] == depths[opening] + 1
        )
    return offsets


def _read_function(
    match: re.Match[str], texts: tuple[str, str], span: tuple[int, int]
) -> _Function:
    """Read one declared function whose body lies at ``span``.

    ``texts`` holds the source with literals kept and the source with literals
    blanked, both index-aligned with the original.
    """
    source, code = texts
    body = _normalised(source[span[0] : span[1]])
    return _Function(
        match["name"],
        _is_test(source, match.start()),
        any(marker in body for marker in COST_MARKERS),
        _normalised(code[span[0] : span[1]]),
        is_member=False,
        scope=(),
        body=span[0],
    )


def compile_contract_tests(text: str) -> list[str]:
    """Return every test in the source that pays a nested build's cost.

    A test pays it by constructing a `trybuild::TestCases` harness, which
    compiles a scratch crate against this workspace's dependency graph, or by
    spawning a nested `cargo`, which builds a fixture workspace. Both cost what
    a cold build costs and both overrun the base allowance. A test also pays it
    by calling a free function declared in the same file that pays it, however
    many calls deep, resolved by module scope as :mod:`rust_call_graph`
    describes. Methods, paths and helpers declared in another file are not
    followed.

    The reading is per test function rather than per file, because the defect
    this contract exists to catch is a sibling: one test of a pair named in an
    override and the other left on the base allowance.

    Comments are excluded and literals are not. A marker in a comment is a
    mention, and this repository has a module whose documentation explains at
    length why a trybuild harness was removed; a marker inside a literal is
    part of a call, because one of the markers contains a string.

    Parameters
    ----------
    text
        The contents of one Rust source file.

    Examples
    --------
    >>> compile_contract_tests(
    ...     "#[test]\\nfn a() { let c = trybuild::TestCases::new(); }"
    ... )
    ['a']
    >>> compile_contract_tests("#[test]\\nfn b() { assert!(true); }")
    []
    >>> compile_contract_tests("fn c() { let c = TestCases::new(); }")
    []
    >>> compile_contract_tests(
    ...     "#[rstest]\\nfn d() { let c = trybuild::TestCases::new(); }"
    ... )
    ['d']

    Returns
    -------
    list[str]
        The name of each test that constructs a trybuild harness or spawns a
        nested cargo, itself or through a local helper, in declaration order.
    """
    functions = _declared_functions(text)
    # The closure already holds every declaration that spawns a build itself or
    # reaches one through local calls, so a test pays the cost exactly when it
    # is in it.
    costly = _costly_declarations(functions)
    return [
        function.name
        for index, function in enumerate(functions)
        if function.is_test and index in costly
    ]


def _is_sweepable(path: pathlib.Path) -> bool:
    """Return whether `path` is a directory the sweep may enter.

    Directory symlinks are not followed, so no tree is read twice.
    """
    return (
        path.is_dir()
        and not path.is_symlink()
        and path.name not in IGNORED_DIRECTORIES
    )


def _test_sources(root: pathlib.Path) -> typ.Iterator[pathlib.Path]:
    """Yield each Rust file below a `tests` directory under `root`.

    Only the path relative to `root` is consulted, because a checkout that
    itself sits under a directory named `tests` or `target` would otherwise
    gain or lose every file. Every `.rs` entry is yielded, readable or not, so
    that one which cannot be read fails the sweep instead of dropping out of it.
    """
    pending = [root]
    while pending:
        entries = listed(pending.pop())
        pending.extend(entry for entry in entries if _is_sweepable(entry))
        yield from (
            entry
            for entry in entries
            if entry.suffix == ".rs"
            and "tests" in entry.relative_to(root).parts[:-1]
        )


def discovered_tests(root: pathlib.Path = REPO_ROOT) -> dict[str, str]:
    """Return each compile-contract test, mapped to the file declaring it.

    Parameters
    ----------
    root : pathlib.Path
        The tree to read. Defaults to this repository, which is what every
        caller here wants; it is a parameter so the sweep can be driven over a
        tree built for the purpose. Parameterized over this repository's own
        sources the sweep agrees with itself whatever it does, because the
        answer it gives is the answer the assertion is written from.

    Returns
    -------
    dict[str, str]
        Test name to the path of its source file, relative to `root`.

    Notes
    -----
    An unreadable or undecodable source raises rather than being skipped. A
    sweep that swallowed the error would report a smaller set, and a smaller
    set is exactly how a costly test goes missing from the override list
    without anything failing. Raising names the file.
    """
    return {
        name: path.relative_to(root).as_posix()
        for path in sorted(_test_sources(root))
        for name in compile_contract_tests(path.read_text(encoding="utf-8"))
    }
