"""Registered workload matrix and statistics for the dense benchmark driver.

The executable half is ``bench-dense-distance.py``; process launching lives in
``bench_dense_distance_runner.py``. This module owns the preregistered
candidate/dimension classes, their one-sided regression limits, the paired
log-ratio bootstrap, and the A/A and comparison classification rule. It is
importable without spawning a process so the rule can be checked in isolation.
"""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from typing import Final, Iterable, Sequence

#: Default paired-sample seed.
DEFAULT_SEED: Final = 228

#: Default bootstrap resamples.
DEFAULT_RESAMPLES: Final = 10_000


@dataclass(frozen=True)
class Cell:
    """One registered workload class."""

    candidates: int
    dimensions: int
    limit: float

    @property
    def name(self) -> str:
        """Return the stable ``NxD`` spelling used in reports."""
        return f"{self.candidates}x{self.dimensions}"


@dataclass(frozen=True)
class Sample:
    """One observation reported by a benchmark process."""

    elapsed_ns: int
    checksum: str
    backend: str


@dataclass(frozen=True)
class CellEvidence:
    """Raw paired observations and protocol parameters for one cell."""

    cell: Cell
    repetitions: int
    observations: Sequence[tuple[Sample, Sample, bool]]
    aa_observations: Sequence[tuple[Sample, Sample, bool]]
    resamples: int
    seed: int
    aa_only: bool


#: Candidate counts whose cells carry the +5% limit.
SHORT_CANDIDATES: Final = (2, 4, 7, 8)
#: Candidate counts whose cells carry the +3% limit.
NEAR_LANE_CANDIDATES: Final = (9, 15, 16, 17, 31, 32, 33)
#: Candidate counts whose cells carry the +2% limit.
LARGE_CANDIDATES: Final = (64, 128, 256, 1024)
#: Dimensions repeated across every candidate class.
DIMENSIONS: Final = (1, 8, 16, 31, 32, 33, 128, 768)


def registered_cells() -> list[Cell]:
    """Return the preregistered workload matrix.

    Returns
    -------
    list[Cell]
        Every candidate and dimension combination with its one-sided limit.
    """
    cells: list[Cell] = []
    for candidates, limit in (
        (SHORT_CANDIDATES, 0.05),
        (NEAR_LANE_CANDIDATES, 0.03),
        (LARGE_CANDIDATES, 0.02),
    ):
        for count in candidates:
            for dimension in DIMENSIONS:
                cells.append(Cell(count, dimension, limit))
    return cells


def parse_cell_filters(values: str) -> set[tuple[int, int]]:
    """Parse a comma-separated ``NxD`` filter.

    Parameters
    ----------
    values
        Filter such as ``"8x128,32x768"``.

    Returns
    -------
    set[tuple[int, int]]
        Every ``(candidates, dimensions)`` pair named by the filter.

    Raises
    ------
    ValueError
        If a token is not a valid ``NxD`` pair.
    """
    selected: set[tuple[int, int]] = set()
    for token in values.split(","):
        candidates, separator, dimensions = token.partition("x")
        if not separator:
            raise ValueError(f"cell filter {token!r} is not NxD")
        selected.add((int(candidates), int(dimensions)))
    return selected


def select_cells(filters: str | None) -> list[Cell]:
    """Return the registered cells selected by an optional ``NxD`` filter.

    Raises
    ------
    SystemExit
        If the filter is malformed or selects no registered workload.
    """
    cells = registered_cells()
    if filters is None:
        return cells
    try:
        selected = parse_cell_filters(filters)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    cells = [cell for cell in cells if (cell.candidates, cell.dimensions) in selected]
    if not cells:
        raise SystemExit("the cell filter selected no registered workload")
    return cells


def mean_ratio(ratios: Sequence[float]) -> float:
    """Return ``exp(mean(log(ratio))) - 1`` for paired samples.

    Parameters
    ----------
    ratios
        Second-arm to first-arm ratios, one per paired observation.

    Returns
    -------
    float
        The relative-change point estimate.
    """
    return math.exp(statistics.fmean(math.log(value) for value in ratios)) - 1.0


def percentile(ordered: Sequence[float], fraction: float) -> float:
    """Return a nearest-rank percentile from an ascending sequence.

    Parameters
    ----------
    ordered
        Ascending values to index.
    fraction
        Quantile in ``(0, 1]``.

    Returns
    -------
    float
        The value at the nearest rank, clamped to the sequence bounds.
    """
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def bootstrap_interval(
    ratios: Sequence[float], resamples: int, seed: int
) -> dict[str, float]:
    """Bootstrap paired log-ratios, resampling whole pairs.

    Parameters
    ----------
    ratios
        Second-arm to first-arm ratios, one per paired observation.
    resamples
        Number of whole-pair bootstrap resamples.
    seed
        Seed for the resampling generator.

    Returns
    -------
    dict[str, float]
        Point estimate, one-sided upper 95th percentile, and the two-sided
        2.5th/97.5th percentiles.
    """
    generator = random.Random(seed)
    count = len(ratios)
    estimates = sorted(
        mean_ratio([ratios[generator.randrange(count)] for _ in range(count)])
        for _ in range(resamples)
    )
    return {
        "point": mean_ratio(ratios),
        "upper_95": percentile(estimates, 0.95),
        "lower_975": percentile(estimates, 0.025),
        "upper_975": percentile(estimates, 0.975),
    }


def classify(limit: float, aa: dict[str, float], comparison: dict[str, float]) -> str:
    """Classify one cell under the preregistered rule.

    The A/A noise bound is ``min(1%, limit / 2)``: both the point estimate and
    the interval half-width must fit it before a comparison is trusted.

    Parameters
    ----------
    limit
        The cell's one-sided upper regression limit.
    aa
        A/A percentile dictionary with ``point``, ``lower_975`` and ``upper_975``.
    comparison
        Comparison percentile dictionary with ``lower_975`` and ``upper_95``.

    Returns
    -------
    str
        ``"pass"``, ``"fail"`` or ``"inconclusive"``.
    """
    aa_bound = min(0.01, limit / 2.0)
    aa_half_width = (aa["upper_975"] - aa["lower_975"]) / 2.0
    if abs(aa["point"]) > aa_bound or aa_half_width > aa_bound:
        return "inconclusive"
    if comparison["upper_95"] <= limit:
        return "pass"
    if comparison["lower_975"] > limit:
        return "fail"
    return "inconclusive"


def _ratios(observations: Sequence[tuple[Sample, Sample, bool]]) -> list[float]:
    """Return each pair's second-arm to first-arm elapsed-time ratio."""
    return [
        second.elapsed_ns / first.elapsed_ns
        for first, second, _first_arm_first in observations
    ]


def _checksum_mismatches(observations: Sequence[tuple[Sample, Sample, bool]]) -> int:
    """Count observations whose arms produced different output checksums."""
    return sum(
        1
        for first, second, _first_arm_first in observations
        if first.checksum != second.checksum
    )


def _backend_mismatches(
    observations: Sequence[tuple[Sample, Sample, bool]],
) -> int:
    """Count observations whose arms selected different backends."""
    return sum(
        1
        for first, second, _first_arm_first in observations
        if first.backend != second.backend
    )


def _raw_pairs(
    observations: Sequence[tuple[Sample, Sample, bool]],
) -> list[list[object]]:
    """Return one raw pair record per observation, including launch order."""
    return [
        [
            first.elapsed_ns,
            second.elapsed_ns,
            first.checksum,
            second.checksum,
            first_arm_first,
        ]
        for first, second, first_arm_first in observations
    ]


def _aa_within_bound(limit: float, aa: dict[str, float]) -> bool:
    """Return whether the A/A point estimate and half-width fit the bound."""
    bound = min(0.01, limit / 2.0)
    point_within = abs(aa["point"]) <= bound
    width_within = (aa["upper_975"] - aa["lower_975"]) / 2.0 <= bound
    return point_within and width_within


def undersized_samples(
    observations: Sequence[tuple[Sample, Sample, bool]],
    target_ns: int,
    *,
    both_arms: bool = False,
) -> int:
    """Count paired observations with a calibrated arm below the target.

    By default only the first arm is checked: calibration runs on the
    baseline, and a faster candidate may legitimately finish below the
    registered sample length. A/A pairs run the baseline on both arms, so
    they pass ``both_arms=True``; a short sample there means calibration
    drifted and the cell is not decidable.

    Parameters
    ----------
    observations
        Paired observations whose first arm is the baseline.
    target_ns
        Registered minimum timed work per sample, in nanoseconds.
    both_arms
        Check the second arm too, as an A/A pair requires.

    Returns
    -------
    int
        The number of observations with a calibrated arm below the target.
    """
    return sum(
        1
        for first, second, _first_arm_first in observations
        if first.elapsed_ns < target_ns
        or (both_arms and second.elapsed_ns < target_ns)
    )


def _classification(
    evidence: CellEvidence, aa: dict[str, float], comparison: dict[str, float]
) -> str:
    """Classify one cell, using the A/A rule for an A/A-only run."""
    if not evidence.aa_only:
        return classify(evidence.cell.limit, aa, comparison)
    return "aa_only" if _aa_within_bound(evidence.cell.limit, aa) else "inconclusive"


def cell_record(evidence: CellEvidence) -> dict[str, object]:
    """Build one cell's raw and summarised evidence.

    Parameters
    ----------
    evidence
        The cell's paired observations and protocol parameters.

    Returns
    -------
    dict[str, object]
        The cell identity, intervals, mismatch counts, raw pairs and
        classification.
    """
    aa = bootstrap_interval(
        _ratios(evidence.aa_observations), evidence.resamples, evidence.seed
    )
    comparison = bootstrap_interval(
        _ratios(evidence.observations), evidence.resamples, evidence.seed + 1
    )
    all_observations = (*evidence.observations, *evidence.aa_observations)
    checksum_mismatches = _checksum_mismatches(all_observations)
    backend_mismatches = _backend_mismatches(all_observations)
    classification = _classification(evidence, aa, comparison)
    if checksum_mismatches or backend_mismatches:
        classification = "fail"
    return {
        "candidates": evidence.cell.candidates,
        "dimensions": evidence.cell.dimensions,
        "limit": evidence.cell.limit,
        "repetitions": evidence.repetitions,
        "aa": aa,
        "comparison": comparison,
        "checksum_mismatches": checksum_mismatches,
        "backend_mismatches": backend_mismatches,
        "classification": classification,
        "pairs": _raw_pairs(evidence.observations),
        "aa_pairs": _raw_pairs(evidence.aa_observations),
    }


def summarise(records: Iterable[dict[str, object]]) -> dict[str, int]:
    """Count classifications across the measured cells.

    Parameters
    ----------
    records
        Cell records produced by :func:`cell_record`.

    Returns
    -------
    dict[str, int]
        Counts keyed by classification, including any class a record names.
    """
    summary: dict[str, int] = {"pass": 0, "fail": 0, "inconclusive": 0}
    for record in records:
        classification = str(record["classification"])
        summary[classification] = summary.get(classification, 0) + 1
    return summary