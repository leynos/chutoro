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
    backend_observation,
    comparison,
    interval,
    observation,
)
import bench_dense_distance_matrix as matrix
import bench_dense_distance_provenance as provenance
import bench_dense_distance_runner as runner


@pytest.mark.parametrize(
    ("aa", "comparison_values", "expected"),
    [
        pytest.param(
            interval(0.0, -0.001, 0.001),
            comparison(0.0, AA_LIMIT),
            "pass",
            id="upper-bound-at-limit",
        ),
        pytest.param(
            interval(0.0, -0.001, 0.001),
            comparison(0.06, 0.07),
            "fail",
            id="lower-bound-clears-limit",
        ),
        pytest.param(
            interval(0.0, -0.001, 0.001),
            comparison(0.04, 0.06),
            "inconclusive",
            id="interval-straddles-limit",
        ),
        pytest.param(
            interval(0.0, -0.03, 0.03),
            comparison(0.0, 0.0),
            "inconclusive",
            id="aa-width-exceeds-bound",
        ),
        pytest.param(
            interval(-0.02, -0.001, 0.001),
            comparison(0.0, AA_LIMIT),
            "inconclusive",
            id="aa-point-exceeds-bound",
        ),
    ],
)
def test_classify_applies_the_registered_rule(
    aa: dict[str, float], comparison_values: dict[str, float], expected: str
) -> None:
    """Each bound branch classifies its cell as the preregistered rule says."""
    result = matrix.classify(AA_LIMIT, aa, comparison_values)

    assert result == expected, f"expected {expected}, got {result}"


def test_bootstrap_interval_is_deterministic() -> None:
    """The same ratios, seed and resample count give the same interval."""
    ratios = [1.0, 1.01, 0.99, 1.02, 0.98, 1.005]

    first = matrix.bootstrap_interval(ratios, 500, 228)
    second = matrix.bootstrap_interval(ratios, 500, 228)

    assert first == second, "the same seed must reproduce the interval"
    assert first["lower_975"] <= first["upper_95"] <= first["upper_975"], (
        f"interval endpoints must bracket the one-sided bound: {first}"
    )


def test_bootstrap_interval_of_constant_ratios_is_that_constant() -> None:
    """A constant ratio has a zero-relative-change point estimate."""
    result = matrix.bootstrap_interval([1.25] * 20, 500, 7)

    assert result["point"] == pytest.approx(0.25), (
        f"constant ratios must have a zero-relative-change point: {result}"
    )
    assert result["upper_95"] == pytest.approx(0.25), (
        f"constant ratios must have a zero-relative-change upper bound: {result}"
    )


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
    ), f"scaling by {scale} must scale the point estimate"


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

    assert not (before == "pass" and after != "pass"), (
        f"a pass at {lower_limit} must stay a pass at {limit}"
    )
    assert not (after == "fail" and before != "fail"), (
        f"a fail at {limit} must stay a fail at {lower_limit}"
    )


_MISMATCH_CASES = (
    pytest.param(
        observation(1000, 990, second_checksum="b"),
        "checksum_mismatches",
        id="checksum",
    ),
    pytest.param(
        backend_observation(1000, 990, "scalar"),
        "backend_mismatches",
        id="backend",
    ),
)


@pytest.mark.parametrize(("pair", "field"), _MISMATCH_CASES)
def test_cell_record_fails_on_mismatch(
    pair: tuple[matrix.Sample, matrix.Sample, bool], field: str
) -> None:
    """A differing checksum or backend is a parity failure despite a fast time."""
    cell = matrix.Cell(8, 16, AA_LIMIT)
    aa_pairs = [observation(1000, 1005)]
    record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, [pair], aa_pairs, 100, 1, False)
    )

    assert record[field] == 1, record
    assert record["classification"] == "fail", record


def test_undersized_samples_check_the_arm_that_needs_checking() -> None:
    """A comparison checks its baseline arm; an A/A pair checks both."""
    pairs = [
        observation(999, 2000),
        observation(1000, 500),
        observation(1001, 2000),
    ]

    assert matrix.undersized_samples(pairs, 1000) == 1
    assert matrix.undersized_samples(pairs, 1000, both_arms=True) == 2


def test_cell_record_uses_the_registered_seed_for_both_intervals() -> None:
    """Both bootstrap intervals use the preregistered seed."""
    cell = matrix.Cell(8, 16, AA_LIMIT)
    pairs = [observation(1000, 1000 + index) for index in range(10)]
    aa_pairs = [observation(1000, 1005) for _ in range(10)]
    record = matrix.cell_record(
        matrix.CellEvidence(cell, 1, pairs, aa_pairs, 100, 228, False)
    )

    ratios = [second.elapsed_ns / first.elapsed_ns for first, second, _ in pairs]
    assert record["comparison"] == matrix.bootstrap_interval(ratios, 100, 228)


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


def _artifact_line(executable: Path) -> str:
    """Return one Cargo compiler-artifact record naming *executable*."""
    record = {
        "reason": "compiler-artifact",
        "target": {"name": "dense_distance", "kind": ["bench"]},
        "executable": str(executable),
    }
    return json.dumps(record) + "\n"


def _touch(path: Path) -> Path:
    """Create an empty executable file and return it."""
    path.write_text("", encoding="utf-8")
    return path


def test_resolve_executable_accepts_one_distinct_record(tmp_path: Path) -> None:
    """A single artifact record resolves to its executable path."""
    executable = _touch(tmp_path / "first")
    artifacts = tmp_path / "artifacts.json"
    artifacts.write_text(_artifact_line(executable), encoding="utf-8")

    assert provenance.resolve_executable(artifacts) == executable.resolve()


@pytest.mark.parametrize("case", ["missing", "ambiguous"])
def test_resolve_executable_rejects_missing_and_ambiguous_records(
    tmp_path: Path, case: str
) -> None:
    """Only one distinct benchmark executable may be resolved."""
    artifacts = tmp_path / "artifacts.json"
    first = _touch(tmp_path / "first")
    if case == "missing":
        artifacts.write_text("", encoding="utf-8")
    else:
        second = _touch(tmp_path / "second")
        artifacts.write_text(
            _artifact_line(first) + _artifact_line(second), encoding="utf-8"
        )

    with pytest.raises(SystemExit):
        provenance.resolve_executable(artifacts)