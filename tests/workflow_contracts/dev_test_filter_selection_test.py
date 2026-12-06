"""Executed contracts for the development test route's Nextest filter.

`dev_fast_routing_test` evaluates the Makefile dry run and compares the emitted
filter expression as text. That proves the recipe carries the intended
expression, but not that Nextest selects the intended cases from the real test
set. These contracts run Nextest's own filter evaluation over the workspace and
compare it with an unfiltered baseline, so a filter that Nextest accepts but
applies differently from the intended exclusion is caught.

Listing compiles the test binaries but runs no test. The filter is evaluated
over the compiled test names and target kinds, which the codegen backend does
not change, so the check runs on the repository's stable pin. The Cranelift
route stays opt-in and out of the merge gate, as `docs/developers-guide.md`
requires.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

from dev_fast_expression_model import POISON_RECOVERY_MARKER
from dev_fast_make_support import REPO_ROOT, _make_output, _nextest_filter_expression
from dev_fast_routing_test import POISONED_LOCK_TEST


def _run_nextest_list_build(
    filter_expression: str | None,
) -> subprocess.CompletedProcess[str]:
    """Compile the workspace test binaries and list them under one filter.

    `cargo nextest list` builds every test binary and writes Cargo artefacts;
    it runs no test. That build is the expensive part of this contract, so the
    completed process is returned rather than asserted on here, leaving the
    failure report at the test boundary where the diagnostic tail belongs.

    The listing is the same workspace, target and feature selection the
    development route runs, so the filter is evaluated against the real test
    set rather than a sample.
    """
    command = [
        "cargo",
        "nextest",
        "list",
        "--workspace",
        "--all-targets",
        "--all-features",
        "--message-format",
        "json",
    ]
    if filter_expression is not None:
        command.extend(("-E", filter_expression))
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def _parse_nextest_listing(stdout: str) -> dict[str, Any]:
    """Parse the JSON report `cargo nextest list` writes to standard output."""
    return json.loads(stdout)


def _cases(report: dict[str, Any]) -> dict[tuple[str, str], tuple[str, bool, str]]:
    """Map each listed case to its target kind, ignored flag and filter status.

    Nextest reports a filtered listing as the full set with a `filter-match`
    status per case, so the status is what distinguishes a selected case from
    a rejected one.
    """
    return {
        (suite_id, name): (
            suite.get("kind", ""),
            testcase.get("ignored", False),
            testcase.get("filter-match", {}).get("status", "matches"),
        )
        for suite_id, suite in report["rust-suites"].items()
        for name, testcase in suite["testcases"].items()
    }


CaseMap = dict[tuple[str, str], tuple[str, bool, str]]


def _case_status(selected: CaseMap, key: tuple[str, str]) -> str:
    """Return the filter status nextest reported for one listed case."""
    return selected.get(key, ("", False, "absent"))[2]


def _list_baseline_and_selection(expression: str) -> tuple[CaseMap, CaseMap]:
    """Build both listings, requiring the workspace build to succeed.

    The baseline is unfiltered so an exclusion cannot pass because the case was
    absent: a renamed regression or a removed benchmark fails an assertion here
    rather than silently satisfying the filter. The filtered listing is the
    same workspace, target and feature selection the development route runs, so
    the filter is evaluated against the real test set rather than a sample.
    """
    listings = {
        "unfiltered": _run_nextest_list_build(None),
        "filtered": _run_nextest_list_build(expression),
    }
    failures = {
        label: (completed.returncode, completed.stderr[-2000:])
        for label, completed in listings.items()
        if completed.returncode != 0
    }
    assert not failures, (
        "cargo nextest list failed (cargo-nextest must be installed to run "
        f"this contract): {failures!r}"
    )

    baseline = _cases(_parse_nextest_listing(listings["unfiltered"].stdout))
    selected = _cases(_parse_nextest_listing(listings["filtered"].stdout))

    assert baseline, "the unfiltered listing must not be empty"
    assert set(selected) <= set(baseline), (
        "the filter must not invent cases the unfiltered listing does not have"
    )
    return baseline, selected


def _excluded_keys(baseline: CaseMap) -> set[tuple[str, str]]:
    """Return every case the development filter must reject.

    The baseline must contain the exact regression once and at least one marker
    case. A renamed or misspelled exclusion otherwise matches nothing, and
    `make dev-test` would run the aborting regressions while this contract
    stayed green.
    """
    poisoned = [key for key in baseline if key[1] == POISONED_LOCK_TEST]
    assert len(poisoned) == 1, (
        f"the baseline must contain {POISONED_LOCK_TEST} exactly once: {poisoned!r}"
    )
    marker_cases = {key for key in baseline if POISON_RECOVERY_MARKER in key[1]}
    assert marker_cases, (
        "the baseline must contain the poison-recovery regressions; without "
        "them the marker clause excludes nothing"
    )
    return {poisoned[0]} | marker_cases


def _assert_rejected(selected: CaseMap, excluded: set[tuple[str, str]]) -> None:
    """Require the development filter to reject every excluded case."""
    for key in excluded:
        status = _case_status(selected, key)
        assert status == "mismatch", (
            f"the development filter must reject {key!r}, got {status!r}"
        )


def test_development_filter_selects_exactly_the_intended_cases() -> None:
    """Nextest must select the suite minus benchmarks and the poison family.

    The baseline is unfiltered so the exclusions cannot pass because the cases
    were absent: a renamed regression, a removed benchmark, or a marker that
    matches nothing fails a precondition instead of silently satisfying the
    exclusion.
    """
    output = _make_output("dev-test", overrides=("DEV_FAST_HOST_OS=Linux",))
    expression = _nextest_filter_expression(output)
    baseline, selected = _list_baseline_and_selection(expression)
    excluded = _excluded_keys(baseline)
    _assert_rejected(selected, excluded)

    benchmarks = {key for key, (kind, _, _) in baseline.items() if kind == "bench"}
    assert benchmarks, "the baseline must contain benchmark cases"
    assert not benchmarks & set(selected), (
        "the development filter must not select benchmark cases"
    )

    matched = {key for key, (_, _, status) in selected.items() if status == "matches"}
    runnable = {
        key
        for key, (kind, ignored, _) in baseline.items()
        if kind != "bench" and not ignored
    }
    assert matched == runnable - excluded, (
        "the development route must select every other runnable case"
    )
