"""Properties of the Rust source discovery the trybuild contract rests on.

`compile_contract_tests` is lexical: a cost marker in a comment is a mention,
one in an attributed test's body is a dispatch, and a brace inside a comment,
literal or nested block cannot end the body that holds the marker. These
properties generate sources whose expected answer is known by construction;
blanking itself is checked in :mod:`rust_source_blanking_property_test`.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import string
import typing as typ

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rust_test_discovery import compile_contract_tests

#: The three spellings `COST_MARKERS` recognises, each a separate parameter
#: rather than a value a sample may never draw.
_MARKER_KINDS: typ.Final[tuple[str, ...]] = ("trybuild", "cargo-env", "cargo-literal")

#: Whitespace Rust permits around a path separator or before a call.
_SPACE: st.SearchStrategy[str] = st.sampled_from(("", " ", "  ", "\t"))
_SPACINGS: st.SearchStrategy[tuple[str, str, str]] = st.tuples(_SPACE, _SPACE, _SPACE)

#: A suffix for function names; fixed role prefixes keep names distinct.
_NAME: st.SearchStrategy[str] = st.from_regex(r"[a-z][a-z0-9_]{0,15}", fullmatch=True)

#: Declaration templates, including rstest generic and lifetime shapes.
_DECLARATIONS: typ.Final[tuple[str, ...]] = (
    "plain", "async", "spaced-attribute", "split-attribute",
    "commented-secondary", "rstest-generic", "rstest-lifetime",
)

#: Text that cannot spell a cost marker: every marker needs `::` and this
#: alphabet has no colon. Newlines let a generated literal span lines.
_ASCII_TEXT: st.SearchStrategy[str] = st.text(
    alphabet=string.ascii_letters + string.digits + " {}[]()/.,;+-=*&!<>_#\n",
    max_size=24,
)


class _BodySpec(typ.NamedTuple):
    """The noise, nesting and marker placement of one generated body."""

    noise: tuple[str, ...]
    depth: int
    marker_inside: bool


class _DiscoveryPlan(typ.NamedTuple):
    """The choices one generated discovery source is built from."""

    suffix: str
    declarations: tuple[str, str, str]
    spacings: tuple[tuple[str, str, str], ...]
    bodies: tuple[_BodySpec, _BodySpec]
    comment_kind: str
    comment_depth: int
    attached: int
    order: tuple[int, int, int]


class _BoundaryPlan(typ.NamedTuple):
    """The choices one generated lexical-boundary source is built from."""

    suffix: str
    declaration: str
    generic_depth: int
    decoys: tuple[str, ...]
    depth: int
    marker_inside: bool
    spacing: tuple[str, str, str]
    costly_first: bool


class _Generated(typ.NamedTuple):
    """A generated source and the test names its construction requires."""

    source: str
    expected: tuple[str, ...]


def _render_marker(kind: str, spacing: tuple[str, str, str]) -> str:
    """Return one cost marker with legal whitespace around its paths."""
    left, right, before_paren = spacing
    if kind == "trybuild":
        return f"trybuild{left}::{right}TestCases{left}::{right}new{before_paren}()"
    if kind == "cargo-env":
        return f'Command{left}::{right}new{before_paren}(env!("CARGO"))'
    if kind == "cargo-literal":
        return f'Command{left}::{right}new{before_paren}("cargo")'
    raise ValueError(f"unknown cost marker kind: {kind}")


def _declaration_lines(
    kind: str, name: str, generic_depth: int = 0
) -> tuple[str, ...]:
    """Return the attribute and signature lines that open a generated test.

    The bound is `Into<...>` over a concrete type, never a trait as a type.
    """
    bound = "u32"
    for _ in range(generic_depth):
        bound = f"Option<{bound}>"
    templates = {
        "plain": ("#[test]", f"fn {name}() {{"),
        "async": ("#[tokio::test]", f"async fn {name}() {{"),
        "spaced-attribute": ("#[tokio :: test]", f"async fn {name}() {{"),
        "split-attribute": (
            "#[tokio::test(", '    flavor = "multi_thread"', ")]",
            f"async fn {name}() {{",
        ),
        "commented-secondary": (
            "#[rstest]", "// a note between the attributes", "#[case(",
            '    "a value"', ")]", f"fn {name}(#[case] value: &str) {{",
        ),
        "rstest-generic": (
            "#[rstest]", f"fn {name}<T: Into<{bound}>>(value: T) {{",
        ),
        "rstest-lifetime": (
            "#[rstest]", f"fn {name}<'a>(value: &'a str) {{ let brace = '}}';",
        ),
    }
    return templates[kind]


def _indent(level: int) -> str:
    """Return four spaces for each nested body level."""
    return "    " * level


def _body(
    marker: str, decoys: tuple[str, ...], spec: _BodySpec
) -> tuple[str, ...]:
    """Return a body placing bare decoy literals and the marker in blocks."""
    level = spec.depth + 1 if spec.marker_inside else 1
    opening = [_indent(step) + "if true {" for step in range(1, spec.depth + 1)]
    closing = [
        _indent(step) + "}" for step in reversed(range(1, spec.depth + 1))
    ]
    inner = [
        _indent(level) + f"let decoy_{index} = {literal};"
        for index, literal in enumerate(decoys)
    ] + [_indent(level) + marker + ";"]
    lines = [_indent(1) + statement for statement in spec.noise]
    if spec.marker_inside:
        return (*lines, *opening, *inner, *closing)
    return (*lines, *opening, *closing, *inner)


def _function(declaration: tuple[str, ...], body: tuple[str, ...]) -> str:
    """Return a function closed after its generated body."""
    return "\n".join((*declaration, *body, "}"))


def _comment_decoy(marker: str, kind: str, depth: int) -> tuple[str, ...]:
    """Return body lines whose only marker sits inside a comment.

    A nested block comment closes its inner comments on the marker's line, so
    a reader stopping at the first `*/` resumes on the marker, while the body
    remains open until after the comment.
    """
    if kind == "line":
        return (_indent(1) + "// " + marker,)
    return (
        _indent(1) + "/* " * depth + "outer",
        _indent(1) + " * " + "*/ " * (depth - 1) + marker,
        _indent(1) + " */",
    )


@st.composite
def _body_spec(draw) -> _BodySpec:
    """Return noise, nesting and marker placement for one generated body."""
    noise = tuple(
        f"let noise_{index} = {draw(st.integers(0, 9_999))};"
        for index in range(draw(st.integers(0, 4)))
    )
    return _BodySpec(noise, draw(st.integers(0, 4)), draw(st.booleans()))


@st.composite
def _discovery_plan(draw) -> _DiscoveryPlan:
    """Return a plan with two costly tests, a comment decoy and a helper."""
    return _DiscoveryPlan(
        suffix=draw(_NAME),
        declarations=tuple(draw(st.sampled_from(_DECLARATIONS)) for _ in range(3)),
        spacings=tuple(draw(_SPACINGS) for _ in range(3)),
        bodies=tuple(draw(_body_spec()) for _ in range(2)),
        comment_kind=draw(st.sampled_from(("line", "nested-block"))),
        comment_depth=draw(st.integers(1, 4)),
        attached=draw(st.integers(0, 1)),
        order=tuple(draw(st.permutations((0, 1, 2)))),
    )


def _discovery_source(plan: _DiscoveryPlan, marker_kind: str) -> _Generated:
    """Render a discovery plan into a source and its required names."""
    names = (f"builds_{plan.suffix}_one", f"builds_{plan.suffix}_two")
    markers = tuple(
        _render_marker(marker_kind, spacing) for spacing in plan.spacings
    )
    positives = [
        _function(
            _declaration_lines(plan.declarations[i], names[i]),
            _body(markers[i], (), plan.bodies[i]),
        )
        for i in range(2)
    ]
    decoy = _function(
        _declaration_lines(plan.declarations[2], f"mentions_{plan.suffix}"),
        (
            _indent(1) + "let before = 0;",
            *_comment_decoy(markers[2], plan.comment_kind, plan.comment_depth),
            _indent(1) + "let after = 0;",
        ),
    )
    helper = _function(
        (f"fn costs_{plan.suffix}_helper() {{",),
        _body(markers[2], (), _BodySpec((), 1, False)),
    )
    units = [*positives, decoy]
    units[plan.attached] += "\n\n" + helper
    expected = tuple(names[i] for i in plan.order if i != 2)
    return _Generated("\n\n".join(units[i] for i in plan.order), expected)


#: A marker after inner closes, a costly helper below a test, noisy bodies.
_DISCOVERY_LOAD_BEARING: typ.Final[_DiscoveryPlan] = _DiscoveryPlan(
    suffix="nested",
    declarations=("rstest-generic", "commented-secondary", "plain"),
    spacings=(("", "", ""), (" ", "  ", "\t"), ("", " ", "")),
    bodies=(_BodySpec((), 3, True), _BodySpec(("let noise_0 = 7;",), 0, False)),
    comment_kind="nested-block",
    comment_depth=3,
    attached=1,
    order=(2, 0, 1),
)


@pytest.mark.parametrize("marker_kind", _MARKER_KINDS)
@settings(max_examples=40, deadline=None)
@given(plan=_discovery_plan())
@example(plan=_DISCOVERY_LOAD_BEARING)
def test_discovery_finds_proper_tests_and_only_their_bodies(
    marker_kind: str, plan: _DiscoveryPlan
) -> None:
    """A real marker is discovered exactly when it is in an attributed test.

    Each source holds two costly tests, one attributed comment decoy, and one
    unattributed costly helper below a test. A third discovered name is a
    decoy; a missing one is a test whose allowance would disappear.
    """
    generated = _discovery_source(plan, marker_kind)
    assert generated.source.count("fn ") == 4, (
        "the generator must emit two tests, a decoy and a helper"
    )
    found = compile_contract_tests(generated.source)
    assert found == list(generated.expected), (
        f"the discovery must find {list(generated.expected)!r}; it found "
        f"{found!r}:\n{generated.source}"
    )


@pytest.mark.parametrize("depth", range(5))
def test_generated_generic_bounds_wrap_a_concrete_type(depth: int) -> None:
    """A trait bound needs `Into<T>`; `T: u32` is not a trait bound."""
    inner = "u32"
    for _ in range(depth):
        inner = f"Option<{inner}>"
    signature = _declaration_lines("rstest-generic", "generated", depth)[1]
    assert signature == f"fn generated<T: Into<{inner}>>(value: T) {{"


@st.composite
def _brace_literal(draw) -> str:
    """Return a Rust literal carrying braces that a naive scan would count."""
    kind = draw(st.sampled_from(
        ("string", "escaped", "byte-string", "char", "byte-char", "raw")))
    if kind == "string":
        return '"a { b } c ' + draw(_ASCII_TEXT) + '"'
    if kind == "escaped":
        return '"a \\" } b ' + draw(_ASCII_TEXT) + '"'
    if kind == "byte-string":
        return 'b"a { b } c ' + draw(_ASCII_TEXT) + '"'
    if kind == "char":
        return draw(st.sampled_from(("'}'", "'{'", "'\\u{7d}'")))
    if kind == "byte-char":
        return draw(st.sampled_from(("b'}'", "b'{'")))
    hashes = draw(st.integers(0, 8))
    tail = draw(st.sampled_from((" }", " // note")))
    # One hash fewer than the delimiter: a reader that ignores the count ends
    # the string here and sees the tail as code.
    fake = "" if hashes == 0 else '"' + "#" * (hashes - 1) + tail
    return "r" + "#" * hashes + '"a { b } c ' + draw(_ASCII_TEXT) + fake + '"' + "#" * hashes


@st.composite
def _boundary_plan(draw) -> _BoundaryPlan:
    """Return a plan whose costly marker lies beyond generated decoys."""
    return _BoundaryPlan(
        suffix=draw(_NAME), declaration=draw(st.sampled_from(_DECLARATIONS)),
        generic_depth=draw(st.integers(0, 4)),
        decoys=tuple(
            draw(_brace_literal()) for _ in range(draw(st.integers(1, 4)))
        ),
        depth=draw(st.integers(0, 4)),
        marker_inside=draw(st.booleans()),
        spacing=draw(_SPACINGS),
        costly_first=draw(st.booleans()),
    )


def _boundary_source(plan: _BoundaryPlan, marker_kind: str) -> _Generated:
    """Render a boundary plan into a source and its required names."""
    costly = f"survives_{plan.suffix}"
    cheap = f"asserts_{plan.suffix}"
    costly_source = _function(
        _declaration_lines(plan.declaration, costly, plan.generic_depth),
        _body(
            _render_marker(marker_kind, plan.spacing),
            plan.decoys,
            _BodySpec((), plan.depth, plan.marker_inside),
        ),
    )
    cheap_source = _function(
        _declaration_lines(plan.declaration, cheap, plan.generic_depth),
        (_indent(1) + "assert!(true);",),
    )
    pair = (
        (costly_source, cheap_source)
        if plan.costly_first
        else (cheap_source, costly_source)
    )
    return _Generated("\n\n".join(pair), (costly,))


#: Load-bearing combinations that run whatever the sampler draws: a lifetime
#: beside a later character literal, a raw string whose apparent close has one
#: hash fewer, a split attribute, a comment above a multiline case attribute,
#: and a generic list nested four deep.
_LOAD_BEARING: typ.Final[tuple[_BoundaryPlan, ...]] = (
    _BoundaryPlan(
        "lifetime", "rstest-lifetime", 0, (), 0, True, ("", "", ""), True
    ),
    _BoundaryPlan(
        "raw",
        "plain",
        0,
        ('r###"a { b } c"## }"###',),
        4,
        True,
        (" ", "  ", "\t"),
        True,
    ),
    _BoundaryPlan(
        "split", "split-attribute", 0, ("'}'",), 4, False, ("", "", " "), False
    ),
    _BoundaryPlan(
        "commented", "commented-secondary", 0, ('b"}"',), 2, True, ("", "", ""), True
    ),
    _BoundaryPlan(
        "generic", "rstest-generic", 4, ("b'}'",), 0, True, ("", "", ""), True
    ),
)


@pytest.mark.parametrize("marker_kind", _MARKER_KINDS)
@settings(max_examples=40, deadline=None)
@given(plan=_boundary_plan())
@example(plan=_LOAD_BEARING[0])
@example(plan=_LOAD_BEARING[1])
@example(plan=_LOAD_BEARING[2])
@example(plan=_LOAD_BEARING[3])
@example(plan=_LOAD_BEARING[4])
def test_a_cost_marker_survives_every_lexical_and_structural_boundary(
    marker_kind: str, plan: _BoundaryPlan
) -> None:
    """Brace decoys in comments and literals cannot hide a real marker.

    A miscounted brace ends the body early, a raw string read without its
    hash count exposes a fake close, and a matcher stopping at the first `>`
    loses a nested generic list; each would leave the test undiscovered.
    """
    generated = _boundary_source(plan, marker_kind)
    for index in range(len(plan.decoys)):
        assert f"let decoy_{index} = let " not in generated.source, (
            "each decoy must render as one let statement, not a nested one"
        )
    found = compile_contract_tests(generated.source)
    assert found == list(generated.expected), (
        f"the discovery must find {list(generated.expected)!r}; it found "
        f"{found!r}:\n{generated.source}"
    )
