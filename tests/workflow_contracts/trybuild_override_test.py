"""Every compile-contract test has an allowance sized for the build it spawns.

A per-test ``terminate-after`` and a name-based override list are a pair that
rots apart. The list is written once against the names of the day and is never
re-derived, and neither a passing run nor a green gate notices a test that has
fallen out of it, because the cost only appears on a cold cache.

The cost is what defines the set, not the crate. A ``trybuild::TestCases``
harness compiles a scratch crate against this workspace's dependency graph; a
test that spawns ``cargo check`` against a fixture manifest pays the same price
by a different route. Both are discovered here, because an estate survey found
the second kind is where the list breaks: one test of a pair named in the
override and its sibling, in the same file, left on the base allowance.

The discovery is per test function rather than per file, for the same reason.
A file-level reading would report this repository as fully covered.

Run via ``make test-workflow-contracts``.
"""

import math
import re
import tomllib
import typing as typ

import pytest
from nextest_durations import NextestDurationError, _seconds
from rust_source_fixtures import (
    EXTENDING,
    RETRIES_ONLY,
)
from rust_test_discovery import discovered_tests

from workflow_support import ROOT as REPO_ROOT

NEXTEST_CONFIG = REPO_ROOT / ".config" / "nextest.toml"

#: Every test in this repository that pays a nested build's cost. Pinned as
#: well as discovered: the rule below is satisfied by a discovery that finds
#: nothing, so without this a reading narrowed by accident would read as a
#: repository with no such tests. All harnesses live in the compile-contract
#: package, including the CPU-disabled checks that spawn nested Cargo builds,
#: apart from those in ``OWN_ALLOWANCE``.
COMPILE_CONTRACT_TESTS: typ.Final[frozenset[str]] = frozenset({
    "session_api_compiles_when_cpu_feature_is_enabled",
    "session_api_is_unavailable_without_cpu_feature",
    "dataset_recipe_phase_order",
    "dense_lane_width_must_divide_the_widest_register",
    "cleanup_failure_api_surface_is_constrained",
    "arrow_parquet_types_share_one_family",
    "portable_simd_is_rejected_without_feature",
    "portable_simd_is_rejected_on_nightly_without_feature",
    "portable_simd_compiles_with_feature",
    "clustering_result_panicking_constructor_is_private_when_cpu_enabled",
    "clustering_result_api_is_checked_without_cpu",
    "error_codes_require_wildcard_arm",
    "error_code_accessors_are_must_use",
    "hnsw_invariants_require_wildcard_arm",
    "checksum_api_surface_compiles",
    "integrity_api_surface_compiles",
    "integrity_failure_requires_wildcard_arm",
    "digest_algorithm_requires_wildcard_arm",
    "checksum_parse_is_not_const",
    "checksum_unsupported_variant_is_removed",
    "mst_scenario_target_requires_the_cpu_feature",
    "dense_packed_batch_view_is_private",
    "dense_testing_module_is_available_with_the_feature",
    "dense_testing_module_is_unavailable_without_the_feature",
    "facade_builds_with_each_feature_combination",
    "facade_forwards_features_to_the_core",
    "facade_hides_items_without_their_feature",
    "staging_lock_is_available_with_the_http_feature",
    "staging_lock_is_unavailable_without_the_http_feature",
    "benchmark_binaries_cover_discovery_and_exact_smoke_paths",
})

#: Tests outside the compile-contract package that start Cargo, each needing an
#: override that names it.
OWN_ALLOWANCE: typ.Final[frozenset[str]] = frozenset({
    "benchmark_binaries_cover_discovery_and_exact_smoke_paths",
})

def _period_seconds(timeout: object) -> float | None:
    """Return a `slow-timeout`'s terminating allowance in seconds, or None.

    A timeout without `terminate-after` kills nothing: it marks a test slow and
    lets it run for ever, so it is not an allowance and reads as absent here.
    The allowance is the period times the number of periods, which is what
    nextest waits before terminating.

    Returns
    -------
    float or None
        The seconds a matched test may run, or None when nothing terminates.
    """
    if not isinstance(timeout, dict) or "terminate-after" not in timeout:
        return None
    # nextest reads periods with humantime, so `5m`, `2h 37min` and `1m30s`
    # are all valid and a seconds-only reader answered None for each. That
    # dropped the override from the extending set and reported the tests it
    # covers as uncovered, on a configuration nextest accepts. One reader owns
    # nextest durations in this repository; a second would be the same defect
    # as the list this contract exists to replace.
    try:
        period = _seconds(str(timeout.get("period", "")))
    except NextestDurationError:
        return None
    return period * float(timeout["terminate-after"])


def _base_allowance(profile: dict[str, object], default: dict[str, object]) -> float:
    """Return the allowance a test of this profile gets with no override.

    A profile that declares no `slow-timeout` inherits the default profile's,
    which is how `ci` is bounded here.

    Returns
    -------
    float
        The base allowance in seconds, or infinity when nothing terminates.
    """
    own = _period_seconds(profile.get("slow-timeout"))
    inherited = _period_seconds(default.get("slow-timeout"))
    found = own if own is not None else inherited
    return math.inf if found is None else found


def _extending_filters(
    config: dict[str, typ.Any] | None = None,
) -> dict[str, list[str]]:
    """Return each profile's filters that actually lengthen the allowance.

    An override supplies only the settings it declares to the tests its filter
    matches, so an override that sets `retries` or `threads-required` and no
    timeout leaves a matched test on the base allowance. Collecting every
    filter would count such an override as cover, and would equally miss an
    override whose timeout was lowered to the base.

    Kept per profile rather than pooled. Pooling lets a test named on one
    profile satisfy the rule for every profile, which is the shape the estate
    keeps finding: a `ci` profile that runs the expensive tests while the
    allowance sized for them was written only under `default`.

    Parameters
    ----------
    config
        A parsed nextest configuration. This repository's own is read when
        none is given, so the reading can be driven with configurations the
        tree does not contain: over its own, every override that names a
        compile-contract test also extends its allowance, so nothing here
        distinguishes a reading that checks for that from one that does not.

    Returns
    -------
    dict[str, list[str]]
        Profile name to the filter of each override that grants more time than
        the profile's base allowance.
    """
    if config is None:
        config = tomllib.loads(NEXTEST_CONFIG.read_text(encoding="utf-8"))
    profiles = config.get("profile", {})
    default = profiles.get("default", {})
    return {
        name: [
            str(override.get("filter", ""))
            for override in profile.get("overrides", [])
            if (granted := _period_seconds(override.get("slow-timeout"))) is not None
            and granted > _base_allowance(profile, default)
        ]
        for name, profile in profiles.items()
    }


#: An operator that removes tests from a filterset rather than adding them.
#: `not test(/costly/)` and `all() - test(/costly/)` both name `costly` and
#: both exclude it, so a reader that looks for the name in the text reports
#: coverage exactly where nextest applies none.
_EXCLUDING_OPERATOR = re.compile(r"(?:^|[^\w])(?:not\b|!|-)")


def _names_test(filter_text: str, name: str) -> bool:
    """Return whether a filter names this test rather than one containing it.

    A substring test is not enough. `dataset_recipe` is a substring of
    `dataset_recipe_phase_order`, so a filter naming the longer test would
    report the shorter one as covered and leave it on the base allowance.
    Identifier boundaries are required on both sides.

    A filter carrying an excluding operator names nothing here. Evaluating a
    filterset is nextest's work, and a reader that guessed at set arithmetic
    would be the same defect one layer down; failing closed costs an override
    that must be written as a positive union, and says so.

    Examples
    --------
    >>> _names_test("test(/a_b_c|d_e/)", "a_b_c")
    True
    >>> _names_test("test(/a_b_c/)", "a_b")
    False
    >>> _names_test("not test(/a_b_c/)", "a_b_c")
    False
    >>> _names_test("all() - test(/a_b_c/)", "a_b_c")
    False
    """
    if _EXCLUDING_OPERATOR.search(filter_text):
        return False
    return re.search(rf"(?<![0-9A-Za-z_]){re.escape(name)}(?![0-9A-Za-z_])", filter_text) is not None


def test_the_base_allowance_terminates() -> None:
    """The premise this contract rests on, asserted rather than assumed.

    Without `terminate-after` nothing is killed, so an uncovered test would
    merely be reported slow and this rule would guard a hazard that does not
    exist. If it ever fails, the rule needs rewriting rather than relaxing.
    """
    config = tomllib.loads(NEXTEST_CONFIG.read_text(encoding="utf-8"))
    timeout = config["profile"]["default"]["slow-timeout"]
    assert "terminate-after" in timeout, (
        "[profile.default] must declare slow-timeout with terminate-after; "
        "this contract exists because an uncovered test inherits it"
    )


def test_every_compile_contract_test_inherits_the_package_override() -> None:
    """Every discovered nested build belongs to the package-wide allowance.

    Discovering across the tree catches a new harness added to another crate;
    checking the package rule catches a regression to a test-name list.
    """
    by_profile = _extending_filters()
    discovered = discovered_tests()
    misplaced = {
        name: path
        for name, path in discovered.items()
        if not path.startswith("chutoro-compile-contracts/tests/")
        and name not in OWN_ALLOWANCE
    }
    assert not misplaced, (
        f"these tests spawn a build outside chutoro-compile-contracts: {misplaced}. "
        "Move them into that package to inherit its nested-Cargo policy"
    )
    # `ci` inherits the default profile's overrides, so naming it there is
    # enough.
    for name in OWN_ALLOWANCE:
        assert any(_names_test(found, name) for found in by_profile["default"]), (
            f"{name} spawns a build outside the package and needs its own override"
        )
    for profile in ("default", "ci"):
        assert "package(chutoro-compile-contracts)" in by_profile[profile], (
            f"{profile} must extend the allowance for the compile-contract package"
        )


def test_the_discovered_set_is_the_one_this_repository_has() -> None:
    """Pin what the discovery finds, not merely that it finds nothing extra.

    The rule above is satisfied by a discovery that reads nothing, because an
    empty set is covered. That is how a reading narrowed by accident goes
    unnoticed: drop the nested-cargo marker and the test this contract was
    written to catch stops being discovered rather than starting to fail.
    """
    assert set(discovered_tests()) == COMPILE_CONTRACT_TESTS, (
        f"the discovery must find exactly {sorted(COMPILE_CONTRACT_TESTS)}; "
        f"it found {sorted(discovered_tests())}. A test that has gained or lost a "
        f"nested build belongs in this set, and so does its allowance"
    )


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
    assert _names_test(filter_text, name) is names_it, (
        f"`{filter_text}` must {'name' if names_it else 'not name'} `{name}`"
    )


@pytest.mark.parametrize(
    ("timeout", "seconds"),
    [
        pytest.param(
            {"period": "300s", "terminate-after": 1}, 300.0, id="one-period"
        ),
        pytest.param(
            {"period": "60s", "terminate-after": 5}, 300.0, id="five-periods"
        ),
        # A timeout without `terminate-after` kills nothing: it marks a test
        # slow and lets it run for ever. It is not an allowance, and an
        # override carrying one grants no more time than the base.
        pytest.param({"period": "900s"}, None, id="nothing-terminates"),
        pytest.param(None, None, id="no-timeout-at-all"),
        pytest.param("300s", None, id="a-bare-period-string"),
        # nextest parses periods with humantime, which reads a sequence of
        # value-and-unit pairs and sums them. A seconds-only reader answered
        # None for each of these, dropped the override from the extending set,
        # and reported the tests it covers as uncovered on a configuration
        # nextest accepts.
        pytest.param({"period": "5m", "terminate-after": 1}, 300.0, id="minutes"),
        pytest.param({"period": "1m30s", "terminate-after": 1}, 90.0, id="two-pairs"),
        pytest.param(
            {"period": "2h 37min", "terminate-after": 1}, 9420.0, id="spaced-pairs"
        ),
        pytest.param({"period": "300ms", "terminate-after": 1}, 0.3, id="milliseconds"),
        # Anything humantime refuses has no allowance to compare, so it reads
        # as absent rather than as zero.
        pytest.param({"period": "soon", "terminate-after": 1}, None, id="not-a-period"),
        pytest.param({"period": "", "terminate-after": 1}, None, id="an-empty-period"),
    ],
)
def test_an_allowance_is_a_period_that_terminates(
    timeout: object, seconds: float | None
) -> None:
    """What counts as more time than the base, and what only looks like it.

    An override that sets `retries` or `threads-required` and no timeout leaves
    a matched test on the base allowance. Reading every filter as cover, as
    this contract first did, counts such an override and would equally miss an
    override whose timeout had been lowered back to the base.
    """
    assert _period_seconds(timeout) == seconds, (
        f"{timeout!r} must read as {seconds!r} seconds of terminating allowance"
    )


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        pytest.param(EXTENDING, ["test(/costly/)"], id="an-override-that-extends"),
        pytest.param(RETRIES_ONLY, ["test(/other/)"], id="an-override-that-does-not"),
    ],
)
def test_only_an_override_that_lengthens_the_allowance_counts_as_cover(
    config: dict[str, typ.Any], expected: list[str]
) -> None:
    """An override supplies only the settings it declares.

    A filter that matches a costly test while setting `retries` or
    `threads-required` and no timeout leaves that test on the base allowance,
    so collecting every filter would count it as cover. Over this repository's
    own configuration the two readings agree exactly, because every override
    naming a compile-contract test also extends its allowance; these
    configurations are what separate them.
    """
    assert _extending_filters(config)["default"] == expected, (
        f"only an override granting more than the base allowance is cover; "
        f"got {_extending_filters(config)['default']!r}"
    )
