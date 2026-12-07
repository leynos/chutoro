"""Properties of blanking in the Rust source reader.

`rust_scanning._regions` finds the comment and literal extents that the body
scan later skips, and `_blank` replaces them with spaces. Deleting rather than
replacing would shift every later index, so this suite renders fragments whose
spans are recorded from concatenation and checks both the blanked text and
every newline offset against that independent answer. Discovery itself is
checked in :mod:`rust_source_property_test`.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import string
import typing as typ

from hypothesis import example, given, settings
from hypothesis import strategies as st

from rust_scanning import _blank, _regions

#: Text with no quote or backslash, so it cannot end the whole literal that
#: holds it. Newlines let a generated literal span lines.
_LITERAL_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=string.ascii_letters + string.digits + " {}[]()/.,;:+-=*&!<>_#\n",
    max_size=24,
)
_UNICODE_LITERAL_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=string.ascii_letters + string.digits + " {}[]()/.,;:+-=*&!<>_#\néλ中\n",
    max_size=24,
)

#: Plain code offers the scanner no opener at all, so neither a fragment nor
#: its neighbour can form one. The same alphabet is safe inside a comment.
_PLAIN_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=string.ascii_letters + string.digits + " {}[](),.;+-=&!<>_\n",
    min_size=1, max_size=24,
)
_COMMENT_TEXT: st.SearchStrategy[str] = _PLAIN_TEXT


type _Kind = typ.Literal["plain", "comment", "literal"]


class _Fragment(typ.NamedTuple):
    """One generated piece of source and the reading it must receive."""

    text: str
    kind: _Kind


class _Span(typ.NamedTuple):
    """One fragment's extent in the assembled source and its reading."""

    start: int
    end: int
    kind: _Kind


_ESCAPES: typ.Final[tuple[str, ...]] = (
    "a", " ", "\\n", "\\t", "\\\\", '\\"', "}", "{", "é"
)
_CHAR_LITERALS: typ.Final[tuple[str, ...]] = (
    "'}'", "'{'", "'é'", "'\\n'", "'\\''", "'\\u{7d}'", "b'}'", "b'{'"
)


@st.composite
def _literal_fragment(draw) -> str:
    """Return a whole Rust literal whose extent is known by construction."""
    kind = draw(st.sampled_from(("string", "escaped", "byte-string", "raw", "char")))
    if kind == "string":
        return '"' + draw(_UNICODE_LITERAL_TEXT) + '"'
    if kind == "escaped":
        escapes = draw(st.lists(st.sampled_from(_ESCAPES), min_size=1, max_size=8))
        return '"' + "".join(escapes) + '"'
    if kind == "byte-string":
        return 'b"' + draw(_LITERAL_TEXT) + '"'
    if kind == "char":
        return draw(st.sampled_from(_CHAR_LITERALS))
    hashes = draw(st.integers(0, 4))
    return "r" + "#" * hashes + '"' + draw(_UNICODE_LITERAL_TEXT) + '"' + "#" * hashes


@st.composite
def _fragment(draw) -> _Fragment:
    """Return one whole plain, comment or literal fragment."""
    kind = draw(st.sampled_from(("plain", "comment", "literal")))
    if kind == "plain":
        return _Fragment(draw(_PLAIN_TEXT), "plain")
    if kind == "literal":
        return _Fragment(draw(_literal_fragment()), "literal")
    if draw(st.booleans()):
        return _Fragment("// " + draw(_COMMENT_TEXT).replace("\n", " "), "comment")
    depth = draw(st.integers(1, 4))
    return _Fragment("/* " * depth + draw(_COMMENT_TEXT) + " */" * depth, "comment")


@st.composite
def _fragment_source(draw) -> tuple[_Fragment, ...]:
    """Return up to four fragments, sometimes ending in a line comment.

    A final line comment has no terminator, so its extent runs to the end of
    the source; every other fragment is followed by a newline, so no two can
    combine into an opener neither owns.
    """
    fragments = tuple(draw(_fragment()) for _ in range(draw(st.integers(1, 4))))
    if not draw(st.booleans()):
        return fragments
    trailing = "// " + draw(_COMMENT_TEXT).replace("\n", " ")
    return (*fragments[:-1], _Fragment(trailing, "comment"))


def _assemble(fragments: tuple[_Fragment, ...]) -> tuple[str, tuple[_Span, ...]]:
    """Return the joined source and each fragment's span and kind."""
    pieces: list[str] = []
    spans: list[_Span] = []
    offset = 0
    for index, fragment in enumerate(fragments):
        separator = "\n" if index else ""
        offset += len(separator)
        spans.append(_Span(offset, offset + len(fragment.text), fragment.kind))
        pieces.append(separator + fragment.text)
        offset += len(fragment.text)
    return "".join(pieces), tuple(spans)


def _is_selected(kind: _Kind, *, include_literals: bool) -> bool:
    """Return whether the current pass blanks this fragment kind."""
    if kind == "comment":
        return True
    return include_literals and kind == "literal"


def _blank_span(out: list[str], span: _Span) -> None:
    """Replace one span's non-newline characters with spaces."""
    for index in range(span.start, span.end):
        if out[index] != "\n":
            out[index] = " "


def _expected_blanking(
    source: str, spans: tuple[_Span, ...], *, include_literals: bool
) -> str:
    """Return the source with selected spans replaced by spaces.

    Newlines survive blanking, so a span is blanked character by character
    rather than sliced and replaced.
    """
    out = list(source)
    for span in spans:
        if _is_selected(span.kind, include_literals=include_literals):
            _blank_span(out, span)
    return "".join(out)


def _newlines(text: str) -> tuple[int, ...]:
    """Return the offset of every newline in the text."""
    return tuple(index for index, character in enumerate(text) if character == "\n")


#: Non-ASCII text, a multiline nested comment, a literal, and a line comment at
#: the end of input, so every fragment kind and the end-of-input case run
#: whatever the sampler draws.
_LOAD_BEARING_FRAGMENTS: typ.Final[tuple[_Fragment, ...]] = (
    _Fragment("let value = 0;", "plain"),
    _Fragment("/* λ\n/* inner */ */", "comment"),
    _Fragment('"a { b } c é"', "literal"),
    _Fragment("// trailing λ", "comment"),
)


@settings(max_examples=40, deadline=None)
@given(fragments=_fragment_source())
@example(fragments=_LOAD_BEARING_FRAGMENTS)
def test_blanking_preserves_length_newlines_and_only_selected_text(
    fragments: tuple[_Fragment, ...],
) -> None:
    """Blanking changes no position and keeps exactly the code it should.

    `_body_span` takes its extents from the blanked source, so deleting a
    character rather than replacing it shifts every later span. Both blankings
    are compared with a string rendered from the fragment spans alone; the
    scanner never supplies the answer it is checked against.
    """
    source, spans = _assemble(fragments)
    regions = _regions(source)
    blanked_all = _blank(source, regions)
    blanked_comments = _blank(
        source, (region for region in regions if region.is_comment)
    )
    expected_all = _expected_blanking(source, spans, include_literals=True)
    expected_comments = _expected_blanking(source, spans, include_literals=False)
    expected_regions = sum(1 for fragment in fragments if fragment.kind != "plain")
    assert len(regions) == expected_regions, (
        f"one region is expected per comment or literal fragment; got {regions!r}"
    )
    for blanked in (blanked_all, blanked_comments):
        assert len(blanked) == len(source), "blanking must preserve the length"
        assert _newlines(blanked) == _newlines(source), (
            "blanking must leave every newline at its own offset"
        )
    assert blanked_all == expected_all, (
        f"blanking every region must replace it with spaces:\n{blanked_all!r}\n"
        f"expected:\n{expected_all!r}"
    )
    assert blanked_comments == expected_comments, (
        f"blanking comments must leave literals intact:\n{blanked_comments!r}\n"
        f"expected:\n{expected_comments!r}"
    )
