"""Pin which filtersets count as naming a test.

:mod:`nextest_filter_reading` decides whether an override covers a test.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nextest_filter_reading import _names_test


@pytest.mark.parametrize(
    ("filter_text", "name", "names_it"),
    [
        pytest.param("test(/a_b_c|d_e/)", "a_b_c", True, id="one-alternative-of-many"),
        pytest.param("test(/a_b_c/)", "a_b_c", True, id="the-only-alternative"),
        # A matcher longer than the name selects nothing, although its text
        # holds the name.
        pytest.param("test(/a_b_c/)", "a_b", False, id="a-longer-name"),
        pytest.param("test(/a_b_c-other/)", "a_b_c", False, id="a-trailing-suffix"),
        pytest.param("test(a_b_c-other)", "a_b_c", False, id="a-suffix-unquoted"),
        pytest.param("test(a_b)", "a_b_c", True, id="containment-by-default"),
        pytest.param("test(~b_c)", "a_b_c", True, id="explicit-containment"),
        pytest.param("test(=a_b_c)", "a_b_c", True, id="equality"),
        pytest.param("test(=a_b)", "a_b_c", False, id="equality-with-a-part"),
        pytest.param("test(#a_*_c)", "a_b_c", True, id="a-glob"),
        pytest.param("test(#a_b)", "a_b_c", False, id="a-glob-of-a-part"),
        pytest.param("test(#{a_b_c,d})", "a_b_c", False, id="a-glob-left-unread"),
        # Python's `re` finds the first four; Rust's regex rejects them or
        # reads them differently.
        pytest.param("test(/a_b(?=_c)/)", "a_b_c", False, id="lookahead"),
        pytest.param(r"test(/a(_)b\1c/)", "a_b_c", False, id="a-backreference"),
        pytest.param("test(/a_*+b/)", "a_b_c", False, id="a-stacked-quantifier"),
        pytest.param("test(/[[:a]_b/)", "a_b_c", False, id="a-nested-class"),
        pytest.param("test(/a_b[/)", "a_b_c", False, id="an-invalid-regex"),
        pytest.param("test(/other/)", "a_b_c", False, id="a-different-name"),
        # An excluding operator names the test and removes it, which a reader
        # that searches the text reports as coverage with the sign inverted.
        pytest.param("not test(/a_b_c/)", "a_b_c", False, id="a-negated-filter"),
        pytest.param("!test(/a_b_c/)", "a_b_c", False, id="a-negation-in-symbols"),
        pytest.param(
            "all() - test(/a_b_c/)", "a_b_c", False, id="a-difference-filterset"
        ),
        pytest.param(
            "test(/a_b_c/) & not test(/d_e/)",
            "a_b_c",
            False,
            id="a-negation-anywhere-in-the-expression",
        ),
        # A hyphen inside an identifier is not an operator: `chutoro-benches`
        # is a package name and this repository's own filters carry it.
        pytest.param(
            "package(chutoro-benches) & test(/a_b_c/)",
            "a_b_c",
            True,
            id="a-hyphen-inside-a-package-name",
        ),
        # The test lives in `chutoro-benches`, so a filter constrained to
        # another package selects nothing, whatever name it carries.
        pytest.param(
            "package(chutoro-compile-contracts) & test(/a_b_c/)",
            "a_b_c",
            False,
            id="another-package",
        ),
        pytest.param(
            "package(=chutoro-benches) & test(/a_b_c/)",
            "a_b_c",
            True,
            id="an-exact-package-matcher",
        ),
        pytest.param(
            "package(/chutoro-(benches)/) & test(/a_b_c/)",
            "a_b_c",
            False,
            id="a-package-matcher-it-cannot-read",
        ),
        # A second predicate narrows the intersection, here to nothing.
        pytest.param(
            "test(/a_b_c/) & test(/^unrelated$/)",
            "a_b_c",
            False,
            id="a-conjunct-naming-another-test",
        ),
        pytest.param(
            "kind(bench) & test(/a_b_c/)",
            "a_b_c",
            False,
            id="a-conjunct-it-cannot-judge",
        ),
        pytest.param(
            "package(other) & test(/d_e/) | test(/a_b_c/)",
            "a_b_c",
            True,
            id="one-branch-of-a-union",
        ),
        pytest.param("package(chutoro-benches)", "a_b_c", False, id="no-test-named"),
    ],
)
def test_a_filter_names_a_test_only_when_nextest_would_select_it(
    filter_text: str, name: str, *, names_it: bool
) -> None:
    """Coverage is selection, not the name appearing in the filter's text.

    Every override in this repository spells a whole name, so over its own
    configuration a textual match and nextest's matchers agree. These cases are
    what separate them.
    """
    assert _names_test(filter_text, name, "chutoro-benches") is names_it, (
        f"`{filter_text}` must {'name' if names_it else 'not name'} `{name}`"
    )


#: Short identifiers over few letters, so bodies often fall inside names.
IDENTIFIER = st.text("ab_", min_size=1, max_size=5)


def _occurs(body: str, name: str) -> bool:
    """Return whether ``body`` starts at any position of ``name``."""
    return any(name[at : at + len(body)] == body for at in range(len(name)))


def _starts(body: str, name: str) -> bool:
    """Return whether ``name`` begins with ``body``."""
    return name[: len(body)] == body


def _ends(body: str, name: str) -> bool:
    """Return whether ``name`` finishes with ``body``."""
    return name[-len(body) :] == body


#: Each way to spell a matcher, with what nextest would select by it.
FORMS = [
    ("{}", _occurs),
    ("~{}", _occurs),
    ("={}", str.__eq__),
    ("/{}/", _occurs),
    ("/^{}/", _starts),
    ("/{}$/", _ends),
    ("#{}*", _starts),
    ("#*{}", _ends),
]


@settings(max_examples=300, derandomize=True)
@given(form=st.sampled_from(FORMS), body=IDENTIFIER, name=IDENTIFIER)
def test_a_matcher_counts_only_when_it_selects_the_name(
    form: tuple[str, typ.Callable[[str, str], bool]], body: str, name: str
) -> None:
    """A matcher counts exactly when nextest would select the test by it."""
    template, selects = form
    filter_text = f"test({template.format(body)})"
    assert _names_test(filter_text, name, "p") is selects(body, name), (
        f"`{filter_text}` against `{name}` must follow nextest's selection"
    )
