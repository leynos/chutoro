"""Unit and property tests for the dense benchmark decision logic.

The driver's Cargo-artefact resolution, classification rule, bootstrap
intervals and cell records decide whether a candidate is acceptable, so they
are tested directly rather than only through a benchmark run. The modules are
imported from ``scripts/``; the repository's workflow-contract target runs
this file with pytest and Hypothesis.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bench_dense_distance_test_support import (
    AA_LIMIT,
    comparison,
    interval,
    observation,
)
import bench_dense_distance_matrix as matrix
import bench_dense_distance_runner as runner


def test_classify_pass_at_the_exact_limit() -> None:
    """An upper bound exactly at the limit is a pass when A/A is quiet."""
    result = matrix.classify(
        AA_LIMIT,
        interval(0.0, -0.001, 0.001),
        comparison(0.0, AA_LIMIT),
    )

    assert result == "pass"


def test_classify_fails_when_the_lower_bound_clears_the_limit() -> None:
    """A regression whose lower bound exceeds the limit fails."""
    result = matrix.classify(
        AA_LIMIT,
        interval(0.0, -0.001, 0.001),
        comparison(0.06, 0.07),
    )

    assert result == "fail"


def test_classify_is_inconclusive_when_the_interval_straddles() -> None:
    """A comparison interval containing the limit is inconclusive."""
    result = matrix.classify(
        AA_LIMIT,
        interval(0.0, -0.001, 0.001),
        comparison(0.04, 0.06),
    )

    assert result == "inconclusive"


def test_classify_is_inconclusive_when_aa_is_noisy() -> None:
    """A/A half-width above the bound makes every cell inconclusive."""
    bound = min(0.01, AA_LIMIT / 2.0)
    result = matrix.classify(
        AA_LIMIT,
        interval(0.0, -bound * 3, bound * 3),
        comparison(0.0, 0.0),
    )

    assert result == "inconclusive"


def test_bootstrap_interval_is_deterministic() -> None:
    """The same ratios, seed and resample count give the same interval."""
    ratios = [1.0, 1.01, 0.99, 1.02, 0.98, 1.005]

    first = matrix.bootstrap_interval(ratios, 500, 228)
    second = matrix.bootstrap_interval(ratios, 500, 228)

    assert first == second
    assert first["lower_975"] <= first["upper_95"] <= first["upper_975"]


def test_bootstrap_interval_of_constant_ratios_is_that_constant() -> None:
    """A constant ratio has a zero-relative-change point estimate."""
    result = matrix.bootstrap_interval([1.25] * 20, 500, 7)

    assert result["point"] == pytest.approx(0.25)
    assert result["upper_95"] == pytest.approx(0.25)


@given(
    st.lists(
        st.floats(
            min_value=1e-6,
            max_value=1e6,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=2,
        max_size=12,
    ),
    st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_mean_ratio_scales_with_its_ratios(ratios: list[float], scale: float) -> None:
    """Scaling every ratio scales the point estimate by the same factor."""
    expected = scale * (matrix.mean_ratio(ratios) + 1.0) - 1.0

    assert matrix.mean_ratio([ratio * scale for ratio in ratios]) == pytest.approx(
        expected, rel=1e-9, abs=1e-12
    )


@st.composite
def _classification_case(draw: st.DrawFn) -> tuple[float, dict, dict]:
    """Draw a limit and ordered A/A and comparison intervals."""
    limit = draw(st.floats(min_value=0.02, max_value=0.2))
    aa_lower = draw(st.floats(min_value=-0.005, max_value=0.005))
    aa_upper = draw(st.floats(min_value=aa_lower, max_value=0.005))
    comparison_lower = draw(st.floats(min_value=-0.1, max_value=0.3))
    comparison_upper = draw(
        st.floats(min_value=comparison_lower, max_value=comparison_lower + 0.2)
    )
    aa_values = interval(0.0, aa_lower, aa_upper)
    comparison_values = comparison(comparison_lower, comparison_upper)
    return limit, aa_values, comparison_values


@given(_classification_case())
@settings(max_examples=100, deadline=None)
def test_classification_is_monotone_in_the_limit(
    case: tuple[float, dict, dict],
) -> None:
    """A pass stays a pass and a fail stays a fail as the limit rises."""
    limit, aa_values, comparison_values = case
    lower_limit = max(0.02, limit - 0.05)
    before = matrix.classify(lower_limit, aa_values, comparison_values)
    after = matrix.classify(limit, aa_values, comparison_values)

    assert not (before == "pass" and after != "pass")
    assert not (after == "fail" and before != "fail")


def test_cell_record_fails_on_checksum_mismatch() -> None:
    """A differing output checksum is a parity failure even with a fast time."""
    cell = matrix.Cell(8, 16, AA_LIMIT)
    pairs = [observation(1000, 990, second_checksum="b")]
    aa_pairs = [observation(1000, 1005)]
    record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, pairs, aa_pairs, 100, 1, False)
    )

    assert record["checksum_mismatches"] == 1
    assert record["classification"] == "fail"


def test_cell_record_aa_only_classification() -> None:
    """An A/A-only run reports its noise class rather than a comparison."""
    cell = matrix.Cell(8, 16, AA_LIMIT)
    quiet = [observation(1000, 1005) for _ in range(10)]
    quiet_record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, quiet, quiet, 200, 1, True)
    )
    noisy = [observation(1000, 1200) for _ in range(10)]
    noisy_record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, noisy, noisy, 200, 1, True)
    )

    assert quiet_record["classification"] == "aa_only"
    assert noisy_record["classification"] == "inconclusive"


def test_cell_record_preserves_raw_comparison_and_aa_pairs() -> None:
    """Both raw pair sets and their launch order are recorded."""
    cell = matrix.Cell(8, 16, AA_LIMIT)
    comparison_pairs = [
        observation(1000, 1010, first_arm_first=True),
        observation(1000, 1020, first_arm_first=False),
    ]
    aa_pairs = [observation(1000, 1005, first_arm_first=True)]

    record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, comparison_pairs, aa_pairs, 100, 1, False)
    )

    assert record["pairs"] == [
        [1000, 1010, "a", "a", True],
        [1000, 1020, "a", "a", False],
    ]
    assert record["aa_pairs"] == [[1000, 1005, "a", "a", True]]


def test_resolve_executable_rejects_missing_and_ambiguous_records(
    tmp_path: Path,
) -> None:
    """Only one distinct benchmark executable may be resolved."""
    artifacts = tmp_path / "artifacts.json"
    record = {
        "reason": "compiler-artifact",
        "target": {"name": "dense_distance", "kind": ["bench"]},
        "executable": "/bin/true",
    }
    artifacts.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert runner.resolve_executable(artifacts) == Path("/bin/true").resolve()

    artifacts.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.resolve_executable(artifacts)

    second = {**record, "executable": "/bin/false"}
    artifacts.write_text(
        json.dumps(record) + "\n" + json.dumps(second) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        runner.resolve_executable(artifacts)