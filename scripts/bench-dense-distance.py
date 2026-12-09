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
from typing import Sequence

import bench_dense_distance_matrix as matrix
import bench_dense_distance_runner as runner


def run_cells(
    args: argparse.Namespace, cells: Sequence[matrix.Cell]
) -> list[dict[str, object]]:
    """Calibrate and measure every selected cell."""
    records: list[dict[str, object]] = []
    for index, cell in enumerate(cells):
        spec = runner.RunSpec(cell, args.seed, args.mode, args.backend, args.cpu)
        repetitions = runner.calibrate(
            args.baseline_binary, spec, args.target_ms * 1_000_000
        )
        plan = runner.PairPlan(
            repetitions, args.pairs, random.Random(args.seed + index)
        )
        aa_observations = runner.paired_observations(
            args.baseline_binary, args.baseline_binary, spec, plan
        )
        if args.aa_only:
            observations = aa_observations
        else:
            observations = runner.paired_observations(
                args.baseline_binary, args.candidate_binary, spec, plan
            )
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
        if args.exploratory:
            record["classification"] = "exploratory"
        records.append(record)
        print(
            f"{cell.name}: {record['classification']} "
            f"(reps={repetitions}, aa={record['aa']['point']:+.4f}, "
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


def _is_conformant(pairs: int, target_ms: int) -> bool:
    """Return whether the run meets the registered sampling minimums."""
    has_enough_pairs = pairs >= 20
    has_long_enough_samples = target_ms >= 250
    return has_enough_pairs and has_long_enough_samples


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-artifacts", type=Path, required=True)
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
    parser.add_argument("--aa-only", action="store_true")
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help="allow fewer than 20 pairs or a target below 250 ms; results are not decisions",
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.exploratory:
        return arguments
    if not _is_conformant(arguments.pairs, arguments.target_ms):
        parser.error(
            "a decision run needs --pairs >= 20 and --target-ms >= 250; "
            "pass --exploratory for a non-decision run"
        )
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison and write its JSON report."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    args.baseline_binary = runner.resolve_executable(args.baseline_artifacts)
    if args.aa_only:
        args.candidate_binary = args.baseline_binary
    elif args.candidate_artifacts is None:
        raise SystemExit("--candidate-artifacts is required unless --aa-only is given")
    else:
        args.candidate_binary = runner.resolve_executable(args.candidate_artifacts)

    cells = matrix.select_cells(args.cells)
    records = run_cells(args, cells)
    report = {
        "metadata": runner.metadata(
            args.baseline_binary,
            args.candidate_binary,
            runner.ReportSpec(
                args.seed, args.pairs, args.resamples, args.mode, args.exploratory
            ),
        ),
        "cells": records,
        "summary": matrix.summarise(records),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"summary: {report['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())