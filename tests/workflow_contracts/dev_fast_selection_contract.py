"""The decision that `dev-test` selects the standard set minus the poison family.

The end-to-end suite can only make this decision after compiling the
workspace, which is why it is opt-in. The decision itself needs no build, so
it lives here and is exercised on every contract run against fabricated
selections. That places the omission this contract exists to catch — a
root-level case dropped from one side only — under the default suite.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

#: The case Cranelift cannot run. Written out rather than read from the
#: Makefile: a contract that imported the thing it checks could not notice a
#: rename on either side.
POISONED_LOCK_TEST = (
    "hnsw::cpu::test_helpers::tests::graph_helpers_report_poisoning_without_reconfiguring"
)

#: The name fragment shared by the newer poison-recovery regressions. Nextest
#: reads a bare ``test(...)`` predicate as a substring match, so the
#: development filter removes every case carrying this fragment.
POISON_RECOVERY_MARKER = "poison_recovery"


def selected(selection: set[str], test_name: str) -> set[str]:
    """Return the selection entries naming ``test_name``.

    Matching is by suffix, so an entry whose name has no module path — a
    root-level case — is compared like any other.

    >>> sorted(selected({"p root_case", "p suite nested::case"}, "root_case"))
    ['p root_case']
    """
    return {entry for entry in selection if entry.endswith(test_name)}


def poison_recovery_cases(selection: set[str]) -> set[str]:
    """Return the entries whose test-name half carries the marker.

    A listing entry is ``<binary-id> <test-name>``, and nextest matches the
    substring against the test name alone. Splitting at the first space keeps
    the comparison from matching a binary id by accident.

    >>> sorted(poison_recovery_cases({"p before_case", "p a_poison_recovery_case"}))
    ['p a_poison_recovery_case']
    """
    return {
        entry
        for entry in selection
        if POISON_RECOVERY_MARKER in entry.partition(" ")[2]
    }


def _excluded_cases(selection: set[str]) -> set[str]:
    """Return every case the development filter must remove from ``selection``."""
    return selected(selection, POISONED_LOCK_TEST) | poison_recovery_cases(selection)


def assert_development_selection_is_standard_minus_excluded(
    dev_selection: set[str], standard_selection: set[str]
) -> None:
    """Require ``dev_selection`` to be the standard set minus the poison family.

    An entry is matched by suffix, so a root-level case — one whose name has no
    module path — is compared like any other. Dropping it from the development
    side alone must fail, even though such a name carries no ``::``. The
    standard side must contain at least one marker case, or an exclusion that
    matches nothing would silently satisfy the comparison while `dev-test`
    went on to run the aborting regressions.

    >>> standard = {
    ...     "p root_case",
    ...     f"chutoro-core {POISONED_LOCK_TEST}",
    ...     "p suite a_poison_recovery_case",
    ... }
    >>> assert_development_selection_is_standard_minus_excluded(
    ...     {"p root_case"}, standard
    ... ) is None
    True
    """
    assert selected(dev_selection, POISONED_LOCK_TEST) == set(), (
        "dev-test must not select the poisoned-lock regression"
    )
    assert len(selected(standard_selection, POISONED_LOCK_TEST)) == 1, (
        "the standard gate must select the poisoned-lock regression"
    )
    assert poison_recovery_cases(dev_selection) == set(), (
        "dev-test must not select a poison-recovery regression"
    )
    assert poison_recovery_cases(standard_selection), (
        "the standard gate must contain a poison-recovery regression, or the "
        "marker clause excludes nothing"
    )
    excluded = _excluded_cases(standard_selection)
    assert dev_selection == standard_selection - excluded, (
        "dev-test must select every standard case except the poison family; "
        f"unexpected difference: {dev_selection ^ standard_selection}"
    )