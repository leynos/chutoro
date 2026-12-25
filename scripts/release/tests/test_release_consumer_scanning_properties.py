"""Property-test how comments and literals hide crate names from the scan.

The table in ``test_release_consumer_scanning.py`` pins particular shapes.
These generate Rust bodies that mix nested block comments, line comments,
ordinary, byte, C and raw strings, and real ``use`` and path statements. A
name's prefix records where it was placed: ``hid`` inside a comment or a
literal, ``vis`` in code, and ``cut`` after a block comment that never closes.

Run via ``make test-release-scripts``.
"""

import typing as typ

from hypothesis import given, settings
from hypothesis import strategies as st
from release_consumer_crate_roots import external_crate_roots


def _mentions(prefix: str) -> st.SearchStrategy[tuple[str, str]]:
    """Generate a crate name and a statement that refers to it."""
    names = st.from_regex(rf"{prefix}_[a-z0-9_]{{0,8}}", fullmatch=True)
    return names.flatmap(
        lambda name: st.tuples(
            st.just(name),
            st.sampled_from((f"use {name}::Item;", f"{name}::run();")),
        )
    )


def _block(parts: list[str]) -> str:
    """Close ``parts`` inside one block comment."""
    return f"/* {' '.join(parts)} */"


def _escaped_string(opening: str, parts: list[str]) -> str:
    """Bind a string literal in which a backslash escapes a quote."""
    return f'let _ = {opening}"{" ".join(parts)}";'


@st.composite
def _raw_strings(draw: st.DrawFn) -> str:
    """Generate a raw string, quoting inside it only where hashes allow."""
    prefix = draw(st.sampled_from(("r", "br", "cr")))
    hashes = "#" * draw(st.integers(min_value=0, max_value=3))
    quotes = ('"',) if hashes else ()
    contents = st.one_of(HIDDEN, st.sampled_from(("/*", "*/", "//", *quotes)))
    body = " ".join(draw(st.lists(contents, max_size=4)))
    return f'let _ = {prefix}{hashes}"{body}"{hashes};'


#: A statement naming a crate that must never be reported.
HIDDEN: typ.Final = _mentions("hid").map(lambda mention: mention[1])
#: What a block comment may hold besides another comment.
COMMENT_TEXT: typ.Final = st.one_of(HIDDEN, st.sampled_from(('"', "'", "//", "r#")))
#: Block comments, nested to any depth and each closed at its own.
BLOCK_COMMENTS: typ.Final = st.recursive(
    st.lists(COMMENT_TEXT, max_size=3).map(_block),
    lambda inner: st.lists(st.one_of(COMMENT_TEXT, inner), max_size=3).map(_block),
    max_leaves=6,
)
#: Comments and literals, none of which leaves anything open.
NOT_CODE: typ.Final = st.one_of(
    BLOCK_COMMENTS,
    HIDDEN.map(lambda statement: f"// {statement} /*"),
    st.builds(
        _escaped_string,
        st.sampled_from(("", "b", "c")),
        st.lists(
            st.one_of(HIDDEN, st.sampled_from(('\\"', "/*", "*/", "//"))),
            max_size=4,
        ),
    ),
    _raw_strings(),
)
SURROUNDINGS: typ.Final = st.lists(NOT_CODE, max_size=4).map("\n".join)


@settings(deadline=None, derandomize=True, max_examples=100)
@given(body=SURROUNDINGS)
def test_a_name_inside_a_comment_or_literal_is_never_reported(body: str) -> None:
    """Text that is not code names no crate."""
    roots = external_crate_roots(body)
    assert roots == set(), f"reported {sorted(roots)} from:\n{body}"


@settings(deadline=None, derandomize=True, max_examples=100)
@given(
    before=SURROUNDINGS,
    comment=BLOCK_COMMENTS,
    mention=_mentions("vis"),
    after=SURROUNDINGS,
)
def test_a_name_after_a_closed_block_comment_is_reported(
    before: str, comment: str, mention: tuple[str, str], after: str
) -> None:
    """Code resumes where a block comment closes at its opening depth."""
    name, statement = mention
    body = f"{before}\n{comment} {statement}\n{after}"
    roots = external_crate_roots(body)
    assert roots == {name}, f"expected {name}, read {sorted(roots)} from:\n{body}"


@settings(deadline=None, derandomize=True, max_examples=100)
@given(
    before=_mentions("vis"),
    nested=st.lists(BLOCK_COMMENTS, max_size=2).map(" ".join),
    cut=_mentions("cut"),
    after=SURROUNDINGS,
)
def test_a_name_inside_an_unterminated_block_comment_is_never_reported(
    before: tuple[str, str], nested: str, cut: tuple[str, str], after: str
) -> None:
    """An unclosed comment swallows the rest, though not the code before it."""
    name, statement = before
    # A closing delimiter in a later literal or comment would close the comment.
    remainder = after.replace("*/", "* /")
    body = f"{statement}\n/* {nested} {cut[1]}\n{remainder}"
    roots = external_crate_roots(body)
    assert roots == {name}, f"expected {name}, read {sorted(roots)} from:\n{body}"
