#!/usr/bin/env python3
"""Compare two dense query-to-points benchmark binaries with paired sampling.

The dense benchmark binary reports one fixed-work observation per process, so a
comparison is a sequence of paired process launches: baseline then candidate,
or candidate then baseline, with the order balanced from a preregistered seed.
Each class first compares the baseline binary with itself to establish the
instrument's A/A noise. A class is only usable when the A/A point estimate and
interval half-width stay within ``min(1%, limit / 2)``.

Cargo names benchmark executables with a hash, so the binaries are resolved
from Cargo's JSON ``compiler-artifact`` records rather than assumed paths. The
driver rejects a missing or ambiguous record instead of guessing.

The workload matrix and per-class regression limits are the preregistered ones
in the 2.2.8 ExecPlan; do not change them after candidate timing begins. The
support modules own the matrix, process launching, and statistics.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Final, Sequence

import bench_dense_distance_matrix as matrix
import bench_dense_distance_provenance as provenance
import bench_dense_distance_runner as runner

#: One paired observation: first-arm sample, second-arm sample and launch order.
ObservationPair = tuple[matrix.Sample, matrix.Sample, bool]


def _undersized_count(
    args: argparse.Namespace,
    observations: Sequence[ObservationPair],
    aa_observations: Sequence[ObservationPair],
) -> int:
    """Return undersized calibrated samples across comparison and A/A pairs.

    Parameters
    ----------
    args
        Parsed command line.
    observations
        Comparison pairs, or the A/A pairs on an A/A-only run.
    aa_observations
        Baseline-against-baseline pairs.

    Returns
    -------
    int
        Observations with a calibrated arm below the registered target.
    """
    target_ns = args.target_ms * 1_000_000
    if args.aa_only:
        return matrix.undersized_samples(observations, target_ns, both_arms=True)
    return matrix.undersized_samples(
        observations, target_ns
    ) + matrix.undersized_samples(aa_observations, target_ns, both_arms=True)


def _cell_observations(
    args: argparse.Namespace, spec: runner.RunSpec, plan: runner.PairPlan
) -> tuple[list[ObservationPair], list[ObservationPair]]:
    """Return the comparison and A/A observations for one cell."""
    aa_observations = runner.paired_observations(
        args.baseline_binary, args.baseline_binary, spec, plan
    )
    if args.aa_only:
        return aa_observations, aa_observations
    observations = runner.paired_observations(
        args.baseline_binary, args.candidate_binary, spec, plan
    )
    return observations, aa_observations


def _apply_classification(
    record: dict[str, object], undersized: int, exploratory: bool
) -> None:
    """Apply the sample floor and exploratory label to one record."""
    record["undersized_samples"] = undersized
    if undersized and record["classification"] != "fail":
        record["classification"] = "inconclusive"
    if exploratory:
        record["classification"] = "exploratory"


def _run_cell(
    args: argparse.Namespace, cell: matrix.Cell, index: int
) -> dict[str, object]:
    """Calibrate and measure one selected cell."""
    spec = runner.RunSpec(cell, args.seed, args.mode, args.backend, args.cpu)
    repetitions = runner.calibrate(
        args.baseline_binary, spec, args.target_ms * 1_000_000
    )
    plan = runner.PairPlan(
        repetitions, args.pairs, random.Random(args.seed + index)
    )
    observations, aa_observations = _cell_observations(args, spec, plan)
    record = matrix.cell_record(
        matrix.CellEvidence(
            cell,
            repetitions,
            observations,
            aa_observations,
            args.resamples,
            args.seed,
            args.aa_only,
        )
    )
    undersized = _undersized_count(args, observations, aa_observations)
    _apply_classification(record, undersized, args.exploratory)
    return record


def run_cells(
    args: argparse.Namespace, cells: Sequence[matrix.Cell]
) -> list[dict[str, object]]:
    """Calibrate and measure every selected cell."""
    records: list[dict[str, object]] = []
    for index, cell in enumerate(cells):
        record = _run_cell(args, cell, index)
        records.append(record)
        print(
            f"{cell.name}: {record['classification']} "
            f"(reps={record['repetitions']}, "
            f"aa={record['aa']['point']:+.4f}, "
            f"upper={record['comparison']['upper_95']:+.4f})"
        )
    return records


def positive_int(text: str) -> int:
    """Parse a strictly positive integer command-line value.

    Parameters
    ----------
    text
        The raw argument as typed.

    Returns
    -------
    int
        The parsed value.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not an integer of at least one.
    """
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} must be at least 1")
    return value


#: Registered resample count for a decision run.
DECISION_RESAMPLES: Final = matrix.DEFAULT_RESAMPLES


def _sampling_problems(arguments: argparse.Namespace) -> list[str]:
    """Return the registered sampling settings this run has not met."""
    problems: list[str] = []
    if arguments.pairs < 20:
        problems.append("--pairs >= 20")
    if arguments.target_ms < 250:
        problems.append("--target-ms >= 250")
    if arguments.resamples < DECISION_RESAMPLES:
        problems.append(f"--resamples >= {DECISION_RESAMPLES}")
    if arguments.seed != matrix.DEFAULT_SEED:
        problems.append(f"--seed {matrix.DEFAULT_SEED}")
    return problems


def _workload_problems(arguments: argparse.Namespace) -> list[str]:
    """Return the registered workload settings this run has not met."""
    problems: list[str] = []
    if arguments.cpu is None:
        problems.append("--cpu <n>")
    if arguments.backend != "avx2":
        problems.append("--backend avx2")
    if arguments.mode != "complete":
        problems.append("--mode complete")
    return problems


def _decision_problems(arguments: argparse.Namespace) -> list[str]:
    """Return every registered setting this decision run has not met.

    Parameters
    ----------
    arguments
        Parsed command line.

    Returns
    -------
    list[str]
        The requirements not met; empty when the run may decide.
    """
    return _sampling_problems(arguments) + _workload_problems(arguments)


def _provenance_problems(arguments: argparse.Namespace) -> list[str]:
    """Return the per-arm build records a decision run still needs.

    Parameters
    ----------
    arguments
        Parsed command line.

    Returns
    -------
    list[str]
        Missing build-record options; empty when provenance is complete.
    """
    problems: list[str] = []
    if arguments.baseline_build_record is None:
        problems.append("--baseline-build-record <path>")
    if not arguments.aa_only and arguments.candidate_build_record is None:
        problems.append("--candidate-build-record <path>")
    return problems


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-artifacts", type=Path)
    parser.add_argument("--candidate-artifacts", type=Path)
    parser.add_argument("--pairs", type=positive_int, default=20)
    parser.add_argument("--seed", type=int, default=matrix.DEFAULT_SEED)
    parser.add_argument(
        "--resamples", type=positive_int, default=matrix.DEFAULT_RESAMPLES
    )
    parser.add_argument("--target-ms", type=positive_int, default=250)
    parser.add_argument(
        "--mode", choices=("complete", "packed", "mixed"), default="complete"
    )
    parser.add_argument("--backend", default="avx2")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--cells", help="comma-separated NxD filter")
    parser.add_argument(
        "--record-build",
        action="store_true",
        help="write a companion build record for --artifacts and exit",
    )
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--instrument-commit")
    parser.add_argument("--baseline-build-record", type=Path)
    parser.add_argument("--candidate-build-record", type=Path)
    parser.add_argument("--aa-only", action="store_true")
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="allow non-decision settings; results are not decisions",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.record_build:
        if arguments.artifacts is None:
            parser.error("--record-build needs --artifacts")
        return arguments
    if arguments.baseline_artifacts is None:
        parser.error("--baseline-artifacts is required")
    if arguments.exploratory:
        return arguments
    problems = _decision_problems(arguments) + _provenance_problems(arguments)
    if problems:
        parser.error(
            "a decision run needs "
            + ", ".join(problems)
            + "; pass --exploratory for a non-decision run"
        )
    return arguments


def _write_build_record(args: argparse.Namespace) -> int:
    """Write the provenance record for the build named by the artifacts."""
    record = provenance.build_record(args.artifacts, args.instrument_commit)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _missing_provenance(
    record: dict[str, object], *, require_instrument: bool
) -> list[str]:
    """Return the provenance keys a record still lacks."""
    required = [
        "source_sha",
        "source_dirty",
        "worktree_diff_sha256",
        "patch_retained",
    ]
    if require_instrument:
        required.append("instrument_commit")
    return [key for key in required if record.get(key) is None]


def _require_retained(record: dict[str, object], path: Path) -> None:
    """Refuse a dirty record whose changes were not retained."""
    if record.get("source_dirty") and not record.get("patch_retained"):
        raise SystemExit(f"build record {path} is dirty without a retained patch")


def _checked_build_record(
    path: Path | None, binary: Path, *, require_instrument: bool
) -> dict[str, object] | None:
    """Load a build record, confirm its digest, and require provenance."""
    if path is None:
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    recorded = record.get("binary_sha256")
    actual = provenance.digest(binary)
    if recorded != actual:
        raise SystemExit(
            f"build record {path} names digest {recorded}, not {binary} ({actual})"
        )
    missing = _missing_provenance(record, require_instrument=require_instrument)
    if missing:
        raise SystemExit(f"build record {path} lacks {', '.join(missing)}")
    _require_retained(record, path)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison and write its JSON report."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.record_build:
        return _write_build_record(args)
    args.baseline_binary = provenance.resolve_executable(args.baseline_artifacts)
    if args.aa_only:
        args.candidate_binary = args.baseline_binary
    elif args.candidate_artifacts is None:
        raise SystemExit("--candidate-artifacts is required unless --aa-only is given")
    else:
        args.candidate_binary = provenance.resolve_executable(
            args.candidate_artifacts
        )

    baseline_build = _checked_build_record(
        args.baseline_build_record,
        args.baseline_binary,
        require_instrument=not args.aa_only,
    )
    candidate_build = (
        baseline_build
        if args.aa_only
        else _checked_build_record(
            args.candidate_build_record,
            args.candidate_binary,
            require_instrument=False,
        )
    )
    cells = matrix.select_cells(args.cells)
    records = run_cells(args, cells)
    report = {
        "metadata": runner.metadata(
            args.baseline_binary,
            args.candidate_binary,
            runner.ReportSpec(
                args.seed,
                args.pairs,
                args.resamples,
                args.mode,
                args.backend,
                args.cpu,
                args.target_ms,
                args.exploratory,
            ),
            builds=(baseline_build, candidate_build),
        ),
        "cells": records,
        "summary": matrix.summarise(records),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"summary: {report['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())