"""Name the external crates a documented Rust example refers to.

The consumer manifest must declare every third-party crate an example names.
This module reads those names from the example's source, lexically: it blanks
comments and literals, then takes the roots of ``use`` declarations and ``::``
paths. It depends only on the standard library.

Behavioural coverage lives in
``scripts/release/tests/test_release_consumer_scanning.py``, with properties in
``scripts/release/tests/test_release_consumer_scanning_properties.py``.
"""

import dataclasses
import re
import typing as typ

#: Where a comment or a literal, whose text is not code, starts. A line comment
#: or a literal is matched whole; a block comment only by its opening. A raw
#: string may be a byte or C string, and its prefix must not end an identifier.
_NOT_CODE: typ.Final[re.Pattern[str]] = re.compile(
    r"""//[^\n]*|/\*|(?<!\w)[bc]?r(\#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""",
    re.DOTALL,
)
#: The prefix of a raw identifier, such as ``r#rayon``. It is no part of the
#: name. Raw strings, which share it, are literals and already blanked.
_RAW_PREFIX: typ.Final[re.Pattern[str]] = re.compile(r"\br#(?=\w)")
#: The tokens that change how deeply block comments are nested.
_BLOCK_DELIMITER: typ.Final[re.Pattern[str]] = re.compile(r"/\*|\*/")
#: One ``use`` declaration: any leading ``::``, its first segment, then
#: everything it imports.
_USE: typ.Final[re.Pattern[str]] = re.compile(r"\buse\s+(::)?\s*(\w+)([^;]*);")
#: Any leading ``::`` and the first segment of a path, excluding turbofish such
#: as ``size_of::<T>``.
_PATH_ROOT: typ.Final[re.Pattern[str]] = re.compile(
    r"(?<![\w:>$])(::)?\b([a-z_]\w*)\s*::(?!\s*<)"
)
#: The parts of a ``use`` tree that decide which names it binds.
_USE_TOKEN: typ.Final[re.Pattern[str]] = re.compile(r"\w+|[{},*]")
_MODULE: typ.Final[re.Pattern[str]] = re.compile(r"\bmod\s+(\w+)")
#: Path roots that need no dependency: the language's own crates and keywords,
#: primitive types, and tool attribute namespaces.
_BUILT_IN_ROOTS: typ.Final[frozenset[str]] = frozenset(
    "std core alloc crate self super bool char str f32 f64 i8 i16 i32 i64 "
    "i128 isize u8 u16 u32 u64 u128 usize clippy rustfmt diagnostic".split()
)


def _block_comment_end(body: str, position: int) -> int:
    """Return where the block comment opened just before ``position`` ends.

    Block comments nest in Rust. An unterminated one runs to the end of the
    example, as the compiler reads it, so nothing after its opening is code.
    """
    depth = 1
    for delimiter in _BLOCK_DELIMITER.finditer(body, position):
        depth += 1 if delimiter[0] == "/*" else -1
        if depth == 0:
            return delimiter.end()
    return len(body)


def _code_only(body: str) -> str:
    """Return a Rust example with each comment and literal blanked out."""
    code: list[str] = []
    position = 0
    while found := _NOT_CODE.search(body, position):
        code.append(body[position : found.start()])
        position = found.end()
        if found[0] == "/*":
            position = _block_comment_end(body, position)
    code.append(body[position:])
    return " ".join(code)


@dataclasses.dataclass(slots=True)
class _UseTree:
    """Hold what has been read of one ``use`` tree, a token at a time."""

    names: set[str] = dataclasses.field(default_factory=set)
    parents: list[str] = dataclasses.field(default_factory=list)
    last: str = ""

    def read(self, token: str) -> None:
        """Apply one token: open or close a group, or end an item."""
        if token == "{":
            self.parents.append(self.last)
        if token in (",", "}"):
            is_self = self.last == "self" and bool(self.parents)
            self.names.add(self.parents[-1] if is_self else self.last)
        if token == "}":
            del self.parents[-1:]
        # ``as`` is skipped, so that the alias after it replaces the segment.
        if token != "as":
            self.last = "" if token in ("{", "}", ",", "*") else token


def _bound_names(tree: str) -> set[str]:
    """Return the names one ``use`` tree brings into scope.

    Each item binds the last word written for it, which is its alias when it
    has one. ``self`` in a group binds the group's parent segment. A glob and
    an ``_`` alias bind no name.
    """
    reading = _UseTree()
    # The added comma ends the final item.
    for token in [*_USE_TOKEN.findall(tree), ","]:
        reading.read(token)
    return reading.names - {"", "_"}


def _use_roots(bindings: list[tuple[str, set[str]]]) -> set[str]:
    """Return each ``use`` root that no differently rooted import binds."""
    return {
        root
        for root, _ in bindings
        if root[0].islower()
        and not any(other != root and root in names for other, names in bindings)
    }


def _absolute_roots(
    imports: list[tuple[str, str, str]], paths: list[tuple[str, str]]
) -> set[str]:
    """Return each lower-case root written with a leading ``::``."""
    mentions = [(colons, root) for colons, root, _ in imports] + paths
    return {root for colons, root in mentions if colons and root[0].islower()}


def external_crate_roots(body: str) -> frozenset[str]:
    """Return the external crates a Rust example refers to by name.

    This is a lexical reading, not a parse. A root is the lower-case first
    segment of a ``use`` declaration or of a ``::`` path. Built-in roots are left
    out, as are modules the example declares. A name an import binds, which is
    the last segment of an imported path or its alias, also hides a ``::`` path
    root of that name. It hides the root of a ``use`` declaration too when the
    import binding it starts from a different root, as ``use std::sync;`` does
    for ``use sync::Arc;``. Other segments of an imported path hide nothing. A
    leading ``::`` names an external crate outright, so neither an import nor a
    declared module hides such a root. A raw identifier is read as its bare
    name. A grouped root, as in ``use {a::b, c::d};``, is not recognized.

    Parameters
    ----------
    body
        The source of one Rust example.

    Returns
    -------
    frozenset[str]
        Crate names as Rust spells them, with underscores for hyphens.

    Examples
    --------
    >>> sorted(external_crate_roots("use std::thread; rayon::join(a, b);"))
    ['rayon']
    """
    code = _RAW_PREFIX.sub("", _code_only(body))
    imports = _USE.findall(code)
    bindings = [(root, _bound_names(root + rest)) for _, root, rest in imports]
    paths = _PATH_ROOT.findall(_USE.sub(" ", code))
    path_roots = {root for _, root in paths}.difference(
        *(names for _, names in bindings)
    )
    modules = set(_MODULE.findall(code))
    relative = (_use_roots(bindings) | path_roots) - modules
    return frozenset((relative | _absolute_roots(imports, paths)) - _BUILT_IN_ROOTS)
