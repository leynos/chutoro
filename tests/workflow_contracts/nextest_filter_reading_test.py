"""Pin which filtersets count as naming a test.

:mod:`nextest_filter_reading` decides whether an override covers a test.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from nextest_filter_reading import _names_test


@pytest.mark.parametrize(
    ("filter_text", "name", "names_it"),
    [
        pytest.param("test(/a_b_c|d_e/)", "a_b_c", True, id="one-alternative-of-many"),
        pytest.param("test(/a_b_c/)", "a_b_c", True, id="the-only-alternative"),
        # The case codex raised: a shorter name is a substring of a longer one,
        # so a filter naming the longer test would report the shorter as
        # covered and leave it on the base allowance.
        pytest.param("test(/a_b_c/)", "a_b", False, id="a-prefix-of-another-name"),
        pytest.param("test(/a_b_c/)", "b_c", False, id="a-suffix-of-another-name"),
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
def test_a_filter_names_a_test_only_at_identifier_boundaries(
    filter_text: str, name: str, *, names_it: bool
) -> None:
    """Coverage is a name match, and a substring is not one.

    Every test in this repository has a name no other contains, so over its own
    configuration a substring test and a boundary test agree exactly. These
    cases are what separate them.
    """
    assert _names_test(filter_text, name, "chutoro-benches") is names_it, (
        f"`{filter_text}` must {'name' if names_it else 'not name'} `{name}`"
    )


#: Text that could continue an identifier on either side of a name.
AFFIX = st.text("ab_1", max_size=3)


@settings(max_examples=100, derandomize=True)
@given(prefix=AFFIX, suffix=AFFIX)
def test_only_the_whole_identifier_names_a_test(prefix: str, suffix: str) -> None:
    """Any identifier character on either side makes it a different name."""
    filter_text = f"test(/{prefix}a_b_c{suffix}/)"
    assert _names_test(filter_text, "a_b_c", "p") is (prefix == suffix == ""), (
        f"`{filter_text}` must name `a_b_c` only when nothing extends it"
    )
