"""Process launching and report metadata for the dense benchmark.

The executable half is ``bench-dense-distance.py``; the registered matrix and
statistics live in ``bench_dense_distance_matrix.py``, and Cargo artefact
resolution and build provenance live in ``bench_dense_distance_provenance.py``.
This module runs fixed-work observations with the protocol's environment,
calibrates repetitions on the baseline, executes balanced paired rounds, and
records the report metadata.
"""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from bench_dense_distance_matrix import Cell, Sample
from bench_dense_distance_provenance import digest, source_dirty, source_sha

#: Minimum timed work per observation, in nanoseconds.
DEFAULT_TARGET_NS: Final = 250_000_000

#: Largest repetition count calibration tries.
MAX_REPETITIONS: Final = 1 << 24


@dataclass(frozen=True)
class RunSpec:
    """The workload and process configuration shared by every launch."""

    cell: Cell
    seed: int
    mode: str
    backend: str
    cpu: int | None


@dataclass(frozen=True)
class PairPlan:
    """Repetition count, round count, and order source for paired rounds."""

    repetitions: int
    pairs: int
    order: random.Random

    def launch_orders(self) -> list[bool]:
        """Return a balanced, deterministically shuffled launch order."""
        first_arm_first = (self.pairs + 1) // 2
        orders = [True] * first_arm_first + [False] * (self.pairs - first_arm_first)
        self.order.shuffle(orders)
        return orders


@dataclass(frozen=True)
class ReportSpec:
    """Protocol parameters recorded in the report metadata."""

    seed: int
    pairs: int
    resamples: int
    mode: str
    backend: str
    cpu: int | None
    target_ms: int
    exploratory: bool


def child_environment() -> dict[str, str]:
    """Return the process environment used for every benchmark launch."""
    environment = os.environ.copy()
    environment["RAYON_NUM_THREADS"] = "1"
    return environment


def run_binary(binary: Path, spec: RunSpec, repetitions: int) -> Sample:
    """Run one fixed-work observation and parse its JSON result.

    Parameters
    ----------
    binary
        Benchmark executable.
    spec
        Workload, seed, mode, required backend and optional CPU pin.
    repetitions
        Timed repetitions in the sample.

    Returns
    -------
    Sample
        The elapsed time and output checksum the process reported.

    Raises
    ------
    RuntimeError
        If the process fails or prints malformed JSON.
    """
    command = [
        str(binary),
        "--fixed-work",
        "--candidates",
        str(spec.cell.candidates),
        "--dimensions",
        str(spec.cell.dimensions),
        "--repetitions",
        str(repetitions),
        "--seed",
        str(spec.seed),
        "--mode",
        spec.mode,
        "--expect-backend",
        spec.backend,
    ]
    if spec.cpu is not None:
        if not shutil.which("taskset"):
            raise RuntimeError(
                f"CPU affinity was requested for {spec.cpu} but taskset is unavailable"
            )
        command = ["taskset", "-c", str(spec.cpu), *command]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=child_environment(),
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command)} failed with {completed.returncode}:\n"
            f"{completed.stdout}{completed.stderr}"
        )
    try:
        payload = json.loads(completed.stdout)
        return Sample(
            int(payload["elapsed_ns"]),
            str(payload["checksum"]),
            str(payload["backend"]),
        )
    except (ValueError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"{' '.join(command)} printed malformed output:\n{completed.stdout}"
        ) from error


def calibrate(binary: Path, spec: RunSpec, target_ns: int) -> int:
    """Grow repetitions on the baseline until one sample reaches ``target_ns``.

    Parameters
    ----------
    binary
        Baseline benchmark executable.
    spec
        Workload and process configuration.
    target_ns
        Minimum timed work per observation, in nanoseconds.

    Returns
    -------
    int
        The frozen repetition count both arms use for this class.

    Raises
    ------
    RuntimeError
        If no sample reaches the target within ``MAX_REPETITIONS``; a shorter
        sample cannot satisfy the registered 250 ms floor and must not be
        classified.
    """
    repetitions = 1
    while True:
        sample = run_binary(binary, spec, repetitions)
        if sample.elapsed_ns >= target_ns:
            return repetitions
        if repetitions >= MAX_REPETITIONS:
            raise RuntimeError(
                f"calibration did not reach {target_ns} ns within "
                f"{MAX_REPETITIONS} repetitions; the workload is too small "
                "for the registered sample length"
            )
        repetitions = min(repetitions * 2, MAX_REPETITIONS)


def paired_observations(
    first: Path, second: Path, spec: RunSpec, plan: PairPlan
) -> list[tuple[Sample, Sample, bool]]:
    """Run paired observations with a balanced launch order.

    Returns
    -------
    list[tuple[Sample, Sample, bool]]
        ``(first-arm, second-arm, first-arm-ran-first)`` observations in round
        order.
    """
    observations: list[tuple[Sample, Sample, bool]] = []
    for first_arm_first in plan.launch_orders():
        if first_arm_first:
            first_sample = run_binary(first, spec, plan.repetitions)
            second_sample = run_binary(second, spec, plan.repetitions)
        else:
            second_sample = run_binary(second, spec, plan.repetitions)
            first_sample = run_binary(first, spec, plan.repetitions)
        observations.append((first_sample, second_sample, first_arm_first))
    return observations


def metadata(
    baseline: Path,
    candidate: Path,
    spec: ReportSpec,
    builds: tuple[dict[str, object] | None, dict[str, object] | None] = (None, None),
) -> dict[str, object]:
    """Record host, compiler, protocol and per-arm build identity.

    Parameters
    ----------
    baseline
        Baseline benchmark executable.
    candidate
        Candidate benchmark executable.
    spec
        Protocol settings the run used.
    builds
        Companion build records for the baseline and candidate arms, when the
        caller supplied them.

    Returns
    -------
    dict[str, object]
        The report's metadata object.
    """
    baseline_build, candidate_build = builds
    rustc = subprocess.run(
        ["rustc", "-vV"], check=False, capture_output=True, text=True
    ).stdout.strip()
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": platform.platform(),
        "cpu": cpu_model(),
        "rustc": rustc,
        "python": platform.python_version(),
        "seed": spec.seed,
        "pairs": spec.pairs,
        "resamples": spec.resamples,
        "mode": spec.mode,
        "backend": spec.backend,
        "cpu_requested": spec.cpu,
        "target_ms": spec.target_ms,
        "exploratory": spec.exploratory,
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "source_sha": source_sha(),
        "source_dirty": source_dirty(),
        "baseline": {
            "path": str(baseline),
            "sha256": digest(baseline),
            "build": baseline_build,
        },
        "candidate": {
            "path": str(candidate),
            "sha256": digest(candidate),
            "build": candidate_build,
        },
    }


def cpu_model() -> str:
    """Return the CPU model line from ``/proc/cpuinfo`` when available."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor()