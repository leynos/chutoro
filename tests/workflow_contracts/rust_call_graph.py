"""Follow a source file's bare calls from a test to the build it spawns.

:mod:`rust_test_discovery` reads each declaration's own cost; this module
decides which declarations a bare call can reach, and so which callers pay
that cost too. A call resolves among the functions declared in the caller's own
body, falling back outwards through the enclosing functions and ``mod`` blocks,
so a helper in one scope does not lend its cost to a namesake elsewhere in the
file.

``use`` and ``super::`` paths are not followed. The outward fallback covers
the usual ``use super::*`` in a test module, but a helper imported from a
child or sibling module is missed, and so is a call written as a path.

Re-use policy: import from :mod:`rust_test_discovery` only.
"""

from __future__ import annotations

import re
import typing as typ

from rust_scanning import _brace_depths, _matching_brace

#: The opening of an inline ``mod`` block. A ``mod name;`` item opens nothing.
_MODULE_OPENING = re.compile(r"(?<![\w.:])mod\s+(?:r#)?\w+\s*\{")


class _Function(typ.NamedTuple):
    """One declared function, read for its own cost and its calls."""

    name: str
    is_test: bool
    spawns: bool
    code: str
    is_member: bool
    #: The opening offsets of the enclosing ``mod`` blocks and function
    #: bodies, outermost first.
    scope: tuple[int, ...]
    #: The offset at which this function's own body opens.
    body: int


def _module_spans(code: str) -> list[tuple[int, int]]:
    """Return the extent of each inline module's braces, in source order.

    ``code`` must have its comments and literals blanked, so that neither a
    quoted ``mod`` nor a quoted brace moves a boundary.

    Examples
    --------
    >>> _module_spans("mod a { mod b {} }")
    [(6, 17), (14, 15)]
    """
    depths = _brace_depths(code)
    openings = (found.end() - 1 for found in _MODULE_OPENING.finditer(code))
    return [
        (opening, _matching_brace(code, depths, opening) or len(code))
        for opening in openings
    ]


def _scope_at(offset: int, spans: list[tuple[int, int]]) -> tuple[int, ...]:
    """Return the openings of the scopes enclosing ``offset``, outermost first."""
    return tuple(opening for opening, closing in spans if opening < offset < closing)


#: What moves the depth of a generic argument list. `->` is matched first, so
#: the `>` of a return type closes nothing.
_ANGLE_TOKEN = re.compile(r"->|[<>]")
_ANGLE_DELTA: typ.Final[dict[str, int]] = {"<": 1, ">": -1}


def _after_generics(code: str, opening: int) -> int | None:
    """Return the offset following the list whose `<` lies at ``opening``.

    Examples
    --------
    >>> _after_generics("<Vec<()>>()", 0)
    9
    >>> _after_generics("<fn() -> u8", 0) is None
    True
    """
    depth = 0
    for token in _ANGLE_TOKEN.finditer(code, opening):
        depth += _ANGLE_DELTA.get(token[0], 0)
        if depth == 0:
            return token.end()
    return None


#: Whitespace, line breaks included, after the dot of a member access. The
#: second dot of a `..` range is not one.
_SPACED_MEMBER_DOT = re.compile(r"(?<!\.)\.\s+")

#: What may not precede a bare call's name: an identifier, a path separator or
#: a member dot. A dot preceded by another ends a `..` range instead.
_NOT_BARE: typ.Final[str] = r"(?<![\w:])(?<!(?<!\.)\.)"


def _calls(code: str, name: str) -> bool:
    """Report whether the code calls ``name`` bare, with or without turbofish.

    Examples
    --------
    >>> _calls("check::<(u8,)>();", "check")
    True
    >>> _calls("value.check::<()>(); other::check();", "check")
    False
    >>> _calls("value. check();", "check")
    False
    >>> _calls("let _ = ..check();", "check")
    True
    """
    code = _SPACED_MEMBER_DOT.sub(".", code)
    for found in re.finditer(rf"{_NOT_BARE}{re.escape(name)}(?!\w)", code):
        end = found.end()
        if code.startswith("::<", end):
            end = _after_generics(code, end + 2)
        if end is not None and code.startswith("(", end):
            return True
    return False


type _Free = dict[tuple[str, tuple[int, ...]], set[int]]


def _free_declarations(functions: list[_Function]) -> _Free:
    """Return the free functions' indices, keyed by name and module scope."""
    free: _Free = {}
    for index, function in enumerate(functions):
        if not function.is_member:
            free.setdefault((function.name, function.scope), set()).add(index)
    return free


def _resolved(name: str, scope: tuple[int, ...], free: _Free) -> set[int]:
    """Return the declarations a bare call of ``name`` in ``scope`` reaches.

    The nearest enclosing scope that declares the name wins. Declarations that
    share a scope, such as ``cfg`` alternatives, are all returned.
    """
    for length in range(len(scope), -1, -1):
        found = free.get((name, scope[:length]))
        if found:
            return found
    return set()


def _reaches_costly(
    caller: _Function, names: set[str], free: _Free, costly: set[int]
) -> bool:
    """Report whether a bare call in ``caller`` reaches a costly declaration.

    ``names`` holds the names worth looking for; each call is then resolved in
    the caller's body, since another declaration may share the name.
    """
    scope = (*caller.scope, caller.body)
    return any(
        _calls(caller.code, name)
        and not costly.isdisjoint(_resolved(name, scope, free))
        for name in names
    )


def _costly_declarations(functions: list[_Function]) -> set[int]:
    """Return the indices of the declarations that spawn a build, however deep.

    Cost belongs to a declaration, not to a name. A bare call can only reach a
    free function, so a costly method never makes a same-named function, or
    its caller, costly. A method or a path such as ``value.check()`` or
    ``other::check()`` is not a call of the local ``check``.
    """
    free = _free_declarations(functions)
    costly = {index for index, function in enumerate(functions) if function.spawns}
    while True:
        names = {functions[index].name for index in costly}
        callers = {
            index
            for index, function in enumerate(functions)
            if index not in costly and _reaches_costly(function, names, free, costly)
        }
        if not callers:
            return costly
        costly |= callers
