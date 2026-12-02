"""Exercise the archive-summary contract of the pinned release tool."""

import pytest
from rehearsal_report import check_rehearsal_report
from workspace_candidate import Candidate, CandidateError, CrateArchive

_VERSION = "1.0.0"
_CANDIDATE = Candidate(
    "a" * 40,
    "",
    (
        CrateArchive("wireframe", _VERSION, "a" * 64),
        CrateArchive("wireframe_testing", _VERSION, "b" * 64),
    ),
)
_HEADER = "Archive checks against /tmp/expected-digests:"
_FIRST = "- wireframe 1.0.0: verified (dry-run publish archive matches)"
_SECOND = "- wireframe_testing 1.0.0: verified (dry-run publish archive matches)"
_UNVERIFIED = "unverified (cargo package was downgraded to a warning; no archive built)"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        pytest.param(
            _FIRST, f"- wireframe_testing 1.0.0: {_UNVERIFIED}", id="first-release"
        ),
        pytest.param(
            "- wireframe 1.0.0: already published and identical (skipping cargo publish)",
            _SECOND,
            id="resumed-release",
        ),
    ],
)
def test_rehearsal_accepts_documented_outcomes(first: str, second: str) -> None:
    """Accept the outcomes of a fresh rehearsal and a resumed release."""
    check_rehearsal_report(_CANDIDATE, f"publish plan\n\n{_HEADER}\n{first}\n{second}\n")


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        pytest.param((_FIRST, _SECOND), "expected one", id="no-summary"),
        pytest.param((_HEADER, _FIRST), "missing lading", id="missing-crate"),
        pytest.param((_HEADER, _FIRST, _FIRST), "unexpected lading", id="duplicate-crate"),
        pytest.param(
            (_HEADER, _FIRST, _SECOND.replace("1.0.0", "2.0.0")),
            "unexpected lading",
            id="wrong-version",
        ),
        pytest.param(
            (_HEADER, _FIRST.replace("verified", "mismatch"), _SECOND),
            "did not verify",
            id="digest-mismatch",
        ),
        pytest.param(
            (_HEADER, f"- wireframe 1.0.0: {_UNVERIFIED}", _SECOND),
            "did not verify",
            id="first-crate-unverified",
        ),
    ],
)
def test_rehearsal_refuses_incorrect_archive_reports(
    lines: tuple[str, ...], reason: str
) -> None:
    """A successful process alone does not establish archive outcomes."""
    with pytest.raises(CandidateError, match=reason):
        check_rehearsal_report(_CANDIDATE, "\n".join(lines))
