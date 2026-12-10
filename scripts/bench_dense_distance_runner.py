"""Cargo-artefact resolution and process launching for the dense benchmark.

The executable half is ``bench-dense-distance.py``; the registered matrix and
statistics live in ``bench_dense_distance_matrix.py``. This module finds the
benchmark executable Cargo actually produced, runs fixed-work observations
with the protocol's environment, calibrates repetitions on the baseline, and
executes balanced paired rounds.
"""

from __future__ import annotations

import hashlib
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

#: Cargo target name of the benchmark binary.
TARGET_NAME: Final = "dense_distance"

#: Minimum timed work per observation, in nanoseconds.
DEFAULT_TARGET_NS: Final = 250_000_000

#: Largest repetition count calibration tries.
MAX_REPETITIONS: Final = 1 << 24

#: Repository root, recorded as part of a report's provenance.
ROOT: Final = Path(__file__).resolve().parent.parent


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Git in the driver repository and return the completed process."""
    return subprocess.run(
        ["/usr/bin/git", "-C", str(ROOT), *arguments],
        check=False,
        capture_output=True,
        text=True,
    )


def source_sha() -> str | None:
    """Return the driver repository's HEAD commit, or None when unknown."""
    completed = _git("rev-parse", "HEAD")
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def source_dirty() -> bool | None:
    """Return whether tracked files differ from HEAD, or None when unknown."""
    completed = _git("status", "--porcelain", "--untracked-files=no")
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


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


def _bench_executable(record: dict[str, object]) -> Path | None:
    """Return the executable named by one Cargo artifact record, if any."""
    if record.get("reason") != "compiler-artifact":
        return None
    target = record.get("target")
    if not isinstance(target, dict):
        return None
    if target.get("name") != TARGET_NAME:
        return None
    kind = target.get("kind")
    if not isinstance(kind, list) or "bench" not in kind:
        return None
    executable = record.get("executable")
    return Path(str(executable)).resolve() if executable else None


def resolve_executable(artifacts: Path) -> Path:
    """Resolve the benchmark executable from Cargo's JSON artefact records.

    Parameters
    ----------
    artifacts
        File written by ``cargo bench --no-run --message-format=json``.

    Returns
    -------
    Path
        The single executable Cargo reported for the dense benchmark.

    Raises
    ------
    SystemExit
        If no record or more than one distinct record names the binary.
    """
    matches: set[Path] = set()
    for line in artifacts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        executable = _bench_executable(json.loads(line))
        if executable is not None:
            matches.add(executable)
    if len(matches) != 1:
        raise SystemExit(
            f"{artifacts}: expected exactly one {TARGET_NAME} executable, "
            f"found {sorted(str(path) for path in matches)}"
        )
    return matches.pop()


def digest(path: Path) -> str:
    """Return the SHA-256 digest of one file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def metadata(baseline: Path, candidate: Path, spec: ReportSpec) -> dict[str, object]:
    """Record host, compiler, and executable identity for the report."""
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
        "baseline": {"path": str(baseline), "sha256": digest(baseline)},
        "candidate": {"path": str(candidate), "sha256": digest(candidate)},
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