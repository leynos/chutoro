"""Unit and property tests for the dense benchmark matrix and statistics.

The registered 120-cell matrix, filter grammar and nearest-rank percentile are
the inputs to the acceptance decision. These tests fix their documented shape
and error behaviour and check the bootstrap ordering invariant across generated
ratio lists.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import bench_dense_distance_test_support  # noqa: F401  # adds scripts/ to sys.path
import bench_dense_distance_matrix as matrix


def test_registered_cells_match_the_documented_matrix() -> None:
    """The matrix has 120 cells with the documented per-group limits."""
    cells = matrix.registered_cells()

    assert len(cells) == 120
    assert {cell.dimensions for cell in cells} == {
        1,
        8,
        16,
        31,
        32,
        33,
        128,
        768,
    }
    by_limit = {
        limit: {cell.candidates for cell in cells if cell.limit == limit}
        for limit in (0.05, 0.03, 0.02)
    }
    assert by_limit[0.05] == {2, 4, 7, 8}
    assert by_limit[0.03] == {9, 15, 16, 17, 31, 32, 33}
    assert by_limit[0.02] == {64, 128, 256, 1024}
    assert sum(1 for cell in cells if cell.limit == 0.05) == 32
    assert sum(1 for cell in cells if cell.limit == 0.03) == 56
    assert sum(1 for cell in cells if cell.limit == 0.02) == 32


def test_parse_cell_filters_accepts_and_rejects() -> None:
    """A valid filter parses and a malformed one raises ``ValueError``."""
    assert matrix.parse_cell_filters("8x128,32x768") == {(8, 128), (32, 768)}
    with pytest.raises(ValueError):
        matrix.parse_cell_filters("8")
    with pytest.raises(ValueError):
        matrix.parse_cell_filters("ax1")


def test_select_cells_filters_and_rejects_empty_selection() -> None:
    """Selection keeps named cells and fails closed on an empty result."""
    all_cells = matrix.select_cells(None)
    selected = matrix.select_cells("8x128")
    assert len(all_cells) == 120
    assert [(cell.candidates, cell.dimensions, cell.limit) for cell in selected] == [
        (8, 128, 0.05)
    ]
    with pytest.raises(SystemExit):
        matrix.select_cells("1x1")
    with pytest.raises(SystemExit):
        matrix.select_cells("bogus")


def test_percentile_uses_nearest_rank() -> None:
    """The percentile picks the documented nearest-rank positions."""
    values = [10.0, 20.0, 30.0, 40.0]

    assert matrix.percentile(values, 0.0) == 10.0
    assert matrix.percentile(values, 0.5) == 20.0
    assert matrix.percentile(values, 1.0) == 40.0


def test_summarise_counts_each_classification() -> None:
    """Summary counts pass, fail, inconclusive and A/A-only classes."""
    records = [
        {"classification": "pass"},
        {"classification": "pass"},
        {"classification": "fail"},
        {"classification": "inconclusive"},
        {"classification": "aa_only"},
    ]

    assert matrix.summarise(records) == {
        "pass": 2,
        "fail": 1,
        "inconclusive": 1,
        "aa_only": 1,
    }


@given(
    st.lists(
        st.floats(
            min_value=1e-3,
            max_value=1e3,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=2,
        max_size=10,
    ),
    st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=50, deadline=None)
def test_bootstrap_interval_orders_its_percentiles(
    ratios: list[float], seed: int
) -> None:
    """The two-sided and one-sided percentiles stay ordered."""
    interval = matrix.bootstrap_interval(ratios, 200, seed)

    assert interval["lower_975"] <= interval["upper_95"] <= interval["upper_975"]


@given(
    st.lists(
        st.floats(
            min_value=1e-3,
            max_value=1e3,
            allow_nan=False,
            allow_infinity=False,
        ),
        min_size=1,
        max_size=10,
    ),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=50, deadline=None)
def test_percentile_returns_an_input_value(
    ratios: list[float], fraction: float
) -> None:
    """A nearest-rank percentile is always one of the ordered inputs."""
    ordered = sorted(ratios)

    assert matrix.percentile(ordered, fraction) in ordered