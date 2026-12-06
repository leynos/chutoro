"""Check every crate outcome reported by the pinned Lading release tool.

The check-rehearsal command in release_workspace_cli passes the report and
its workspace_candidate.Candidate to check_rehearsal_report. Invalid or
missing outcomes become CandidateError before the workflow retains the
candidate.
"""

from itertools import takewhile

from workspace_candidate import Candidate, CandidateError

_HEADER = "Archive checks against "
_VERIFIED = {
    "verified (dry-run publish archive matches)",
    "already published and identical (skipping cargo publish)",
}
_UNPUBLISHED_DEPENDENCY = {
    "unverified (cargo package was downgraded to a warning; no archive built)",
    "unverified (cargo publish --dry-run was downgraded to a warning)",
}


def _summary_rows(report: str) -> tuple[str, ...]:
    """Return the crate rows immediately following lading's summary header."""
    lines = report.splitlines()
    headers = [index for index, line in enumerate(lines) if line.startswith(_HEADER)]
    if len(headers) != 1:
        raise CandidateError("expected one lading archive summary")
    return tuple(takewhile(lambda line: line.startswith("- "), lines[headers[0] + 1 :]))


def _expected_outcomes(candidate: Candidate) -> dict[str, set[str]]:
    """Allow an unpublished workspace dependency after the first crate."""
    return {
        f"- {crate.name} {crate.version}": _VERIFIED
        if position == 0
        else _VERIFIED | _UNPUBLISHED_DEPENDENCY
        for position, crate in enumerate(candidate.crates)
    }


def _require_outcome(crate: str, result: str, accepted: set[str] | None) -> None:
    """Refuse unknown, repeated or unsuccessful outcomes."""
    if accepted is None:
        raise CandidateError(f"unexpected lading archive outcome for {crate}")
    if result not in accepted:
        raise CandidateError(f"lading rehearsal did not verify {crate}: {result}")


def check_rehearsal_report(candidate: Candidate, report: str) -> None:
    """Require an archive outcome for every crate in the candidate.

    The first crate must be verified locally or match an existing release.
    Cargo may be unable to package a later crate while its workspace sibling
    is still unavailable in the index, which lading reports as unverified.

    Raises
    ------
    CandidateError
        If the summary or a crate outcome is missing, repeated, or unexpected.
    """
    expected = _expected_outcomes(candidate)
    for line in _summary_rows(report):
        identity, _, result = line.partition(": ")
        accepted = expected.pop(identity, None)
        _require_outcome(identity[2:], result, accepted)

    if expected:
        missing = ", ".join(identity[2:] for identity in expected)
        raise CandidateError(f"missing lading archive outcomes for {missing}")
