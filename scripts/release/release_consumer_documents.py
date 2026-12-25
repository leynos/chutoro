"""Load the marked examples from the user-facing documentation.

The README and users' guide are the source of truth. This module owns the
``tested-example`` marker grammar and returns each fence with its stable
identifier, language, and exact body. It also names the external crates a Rust
fence refers to. It runs without the workspace, so the consumer can be built
outside the checkout.

Behavioural coverage lives in
``scripts/release/tests/test_release_consumer.py``, and that of the external
crate reading in ``scripts/release/tests/test_release_consumer_scanning.py``,
with its properties in
``scripts/release/tests/test_release_consumer_scanning_properties.py``.
"""

import dataclasses
import pathlib
import re
import typing as typ

#: Documents whose fenced examples are released as user-facing contracts.
DOCUMENTS: typ.Final[tuple[str, ...]] = ("README.md", "docs/users-guide.md")

#: Every complete ``fn main`` example in the README and users' guide. Each
#: one asserts its own documented outcome.
RUST_EXAMPLES: typ.Final[tuple[str, ...]] = (
    "readme-library-usage",
    "guide-first-run",
    "guide-min-cluster-size",
    "guide-allow-single-cluster",
    "guide-text-provider",
    "guide-dense-provider",
    "guide-distance-batch",
    "guide-quality-score",
    "guide-error-codes",
    "guide-memory-limit",
    "guide-session",
    "guide-snapshot-reader",
    "guide-cpu-hnsw",
    "guide-mst-hierarchy",
    "guide-distance-helpers",
    "guide-core-distance",
)

_MARKER_PREFIX = "<!-- tested-example:"
_MARKER_SUFFIX = "-->"

#: Where a comment or a literal, whose text is not code, starts. A line comment
#: or a literal is matched whole; a block comment only by its opening. A raw
#: string may be a byte or C string, and its prefix must not end an identifier.
_NOT_CODE: typ.Final[re.Pattern[str]] = re.compile(
    r"""//[^\n]*|/\*|(?<!\w)[bc]?r(\#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])'""",
    re.DOTALL,
)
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
_MODULE: typ.Final[re.Pattern[str]] = re.compile(r"\bmod\s+(\w+)")
#: Path roots that need no dependency: the language's own crates and keywords,
#: primitive types, and tool attribute namespaces.
_BUILT_IN_ROOTS: typ.Final[frozenset[str]] = frozenset(
    "std core alloc crate self super bool char str f32 f64 i8 i16 i32 i64 "
    "i128 isize u8 u16 u32 u64 u128 usize clippy rustfmt diagnostic".split()
)

class ConsumerError(ValueError):
    """Report a consumer that cannot be built, or evidence that is not clean."""


@dataclasses.dataclass(frozen=True, slots=True)
class Example:
    """One marked fenced example from a user-facing document."""

    id: str
    source: str
    language: str
    body: str


def _fence(line: str) -> tuple[str, int, str] | None:
    """Return a fence's delimiter, run length, and info string."""
    if not line or line[0] not in "`~":
        return None
    delimiter = line[0]
    info = line.lstrip(delimiter)
    run = len(line) - len(info)
    return (delimiter, run, info.strip()) if run >= 3 else None


def _marker(line: str) -> str | None:
    """Return a marker's identifier, or ``None`` for another line."""
    if not line.startswith(_MARKER_PREFIX):
        return None
    if not line.endswith(_MARKER_SUFFIX):
        message = f"malformed tested-example marker: {line}"
        raise ConsumerError(message)
    return line[len(_MARKER_PREFIX) : -len(_MARKER_SUFFIX)].strip()


def parse_document(source: str, contents: str) -> tuple[Example, ...]:
    """Load every marked fence in one document.

    Raises
    ------
    ConsumerError
        If a marker is malformed or empty, a fence is unmarked or
        unterminated, or an identifier repeats.
    """
    lines = contents.splitlines()
    examples: list[Example] = []
    seen: set[str] = set()
    index = 0
    while index < len(lines):
        identifier = _marker(lines[index])
        if identifier is None:
            index = _plain_line(source, lines, index)
            continue
        _require_new_identifier(source, identifier, seen, index)
        seen.add(identifier)
        example, index = _read_example(source, identifier, lines, index + 1)
        examples.append(example)
    return tuple(examples)


def _plain_line(source: str, lines: list[str], index: int) -> int:
    """Return the next line after one ordinary line, refusing an unmarked fence."""
    if _fence(lines[index]) is not None:
        message = f"{source}:{index + 1} fence is missing a tested-example marker"
        raise ConsumerError(message)
    return index + 1


def _require_new_identifier(
    source: str, identifier: str, seen: set[str], index: int
) -> None:
    """Refuse an empty or repeated marker identifier."""
    if not identifier:
        message = f"{source}:{index + 1} tested-example identifier is empty"
        raise ConsumerError(message)
    if identifier in seen:
        message = f"{source}:{index + 1} duplicate tested-example {identifier!r}"
        raise ConsumerError(message)


@dataclasses.dataclass(frozen=True, slots=True)
class Fence:
    """Name a marked fence's document and opening."""

    source: str
    identifier: str
    opening: tuple[str, int, str]


def _read_example(
    source: str, identifier: str, lines: list[str], index: int
) -> tuple[Example, int]:
    """Read the fence a marker announces, returning it and the next line."""
    index = _next_content(source, identifier, lines, index)
    opening = _opening(source, identifier, lines, index)
    fence = Fence(source, identifier, opening)
    return _collect_fence(lines, index + 1, fence)


def _next_content(source: str, identifier: str, lines: list[str], index: int) -> int:
    """Skip blank lines after a marker and return the fence's line."""
    while index < len(lines) and not lines[index]:
        index += 1
    if index == len(lines):
        message = f"{source} marker {identifier!r} has no fence"
        raise ConsumerError(message)
    return index


def _opening(
    source: str, identifier: str, lines: list[str], index: int
) -> tuple[str, int, str]:
    """Return the fence opening at ``index``, requiring a language."""
    opening = _fence(lines[index])
    if opening is None or not opening[2]:
        message = f"{source}:{index + 1} expected a language after marker {identifier!r}"
        raise ConsumerError(message)
    return opening


def _collect_fence(
    lines: list[str], index: int, fence: Fence
) -> tuple[Example, int]:
    """Collect the body up to the matching closing fence."""
    delimiter, run, language = fence.opening
    body: list[str] = []
    while index < len(lines):
        closing = lines[index].rstrip()
        if len(closing) >= run and set(closing) == {delimiter}:
            rendered = "\n".join(body) + "\n"
            return Example(fence.identifier, fence.source, language, rendered), index + 1
        body.append(lines[index])
        index += 1
    message = f"{fence.source} fence for {fence.identifier!r} is not terminated"
    raise ConsumerError(message)


def _document_examples(
    repository_root: pathlib.Path, document: str
) -> tuple[Example, ...]:
    """Read one document and parse its marked fences."""
    try:
        contents = (repository_root / document).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        message = f"{document} is not a readable document: {error}"
        raise ConsumerError(message) from error
    return parse_document(document, contents)


def _merge_examples(
    examples: dict[str, Example], document: tuple[Example, ...]
) -> None:
    """Add one document's examples, refusing an identifier used elsewhere."""
    for example in document:
        if example.id in examples:
            message = f"duplicate tested-example {example.id!r}"
            raise ConsumerError(message)
        examples[example.id] = example


def load_examples(repository_root: pathlib.Path) -> dict[str, Example]:
    """Load every marked example from the user-facing documents.

    Parameters
    ----------
    repository_root
        Checkout holding the README and users' guide.

    Returns
    -------
    dict[str, Example]
        Every example, keyed by its stable identifier.

    Raises
    ------
    ConsumerError
        If a document cannot be read, or an identifier repeats across them.
    """
    examples: dict[str, Example] = {}
    for document in DOCUMENTS:
        _merge_examples(examples, _document_examples(repository_root, document))
    return examples


def documented_example(examples: dict[str, Example], identifier: str, language: str) -> Example:
    """Return one selected example, refusing a missing or wrong-language fence."""
    try:
        example = examples[identifier]
    except KeyError as error:
        message = f"the documentation has no example {identifier!r}"
        raise ConsumerError(message) from error
    if example.language != language:
        message = f"{identifier} should be a {language} fence"
        raise ConsumerError(message)
    return example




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


def _use_roots(imports: list[tuple[str, str, str]]) -> set[str]:
    """Return each ``use`` root that no differently rooted import names."""
    return {
        root
        for _, root, _ in imports
        if root[0].islower()
        and not any(
            other != root and root in re.findall(r"\w+", imported)
            for _, other, imported in imports
        )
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
    out, as are modules the example declares. A name the example imports, or an
    alias it declares, also hides a ``::`` path root of that name. It hides the
    root of a ``use`` declaration too when the import naming it starts from a
    different root, as ``use std::sync;`` does for ``use sync::Arc;``. A
    leading ``::`` names an external crate outright, so neither an import nor a
    declared module hides such a root. A grouped root, as in
    ``use {a::b, c::d};``, is not recognized.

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
    code = _code_only(body)
    imports = _USE.findall(code)
    bindings = {
        word for *_, imported in imports for word in re.findall(r"\w+", imported)
    }
    paths = _PATH_ROOT.findall(_USE.sub(" ", code))
    path_roots = {root for _, root in paths} - bindings
    modules = set(_MODULE.findall(code))
    relative = (_use_roots(imports) | path_roots) - modules
    return frozenset((relative | _absolute_roots(imports, paths)) - _BUILT_IN_ROOTS)
