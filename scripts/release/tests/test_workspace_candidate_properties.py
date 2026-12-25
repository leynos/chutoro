"""Generated properties for the version a release candidate may carry.

The table-driven examples remain in ``test_workspace_candidate.py``; this
module holds the property so that suite stays within the file-size limit.

Run via ``make test-release-scripts``.
"""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from workspace_candidate import CandidateError, _release_version

_VERSION = r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(-[0-9A-Za-z.-]{1,12})?"


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    version=st.from_regex(rf"{_VERSION}\+[0-9A-Za-z.+-]{{0,12}}", fullmatch=True)
    | st.from_regex(r"[^+]{0,12}\+[^+]{0,12}", fullmatch=True)
)
def test_a_version_carrying_build_metadata_is_refused(version: str) -> None:
    """Any ``+``, wherever it falls, stops the version naming a release."""
    with pytest.raises(CandidateError, match="build metadata"):
        _release_version(version)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    version=st.from_regex(_VERSION, fullmatch=True)
    | st.from_regex(r"[^+]{0,24}", fullmatch=True)
)
def test_a_version_without_build_metadata_is_returned_unchanged(version: str) -> None:
    """Text holding no ``+`` comes back exactly as it was given."""
    assert _release_version(version) == version
