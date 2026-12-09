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
from pathlib import Path
from typing import Final

from bench_dense_distance_matrix import Cell, Sample

#: Cargo target name of the benchmark binary.
TARGET_NAME: Final = "dense_distance"

#: Minimum timed work per observation, in nanoseconds.
DEFAULT_TARGET_NS: Final = 250_000_000

#: Largest repetition count calibration tries.
MAX_REPETITIONS: Final = 1 << 24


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
        record = json.loads(line)
        if record.get("reason") != "compiler-artifact":
            continue
        target = record.get("target", {})
        if target.get("name") != TARGET_NAME:
            continue
        if "bench" not in target.get("kind", []):
            continue
        executable = record.get("executable")
        if executable:
            matches.add(Path(executable).resolve())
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


def run_binary(
    binary: Path,
    cell: Cell,
    repetitions: int,
    seed: int,
    mode: str,
    backend: str,
    cpu: int | None,
) -> Sample:
    """Run one fixed-work observation and parse its JSON result.

    Parameters
    ----------
    binary
        Benchmark executable.
    cell
        Workload class to measure.
    repetitions
        Timed repetitions in the sample.
    seed
        Deterministic input seed.
    mode
        ``complete``, ``packed``, or ``mixed``.
    backend
        Required selected backend, or ``any``.
    cpu
        Optional CPU index to pin the child process to.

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
        str(cell.candidates),
        "--dimensions",
        str(cell.dimensions),
        "--repetitions",
        str(repetitions),
        "--seed",
        str(seed),
        "--mode",
        mode,
        "--expect-backend",
        backend,
    ]
    if cpu is not None and shutil.which("taskset"):
        command = ["taskset", "-c", str(cpu), *command]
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
    payload = json.loads(completed.stdout)
    return Sample(
        int(payload["elapsed_ns"]), str(payload["checksum"]), str(payload["backend"])
    )


def calibrate(
    binary: Path,
    cell: Cell,
    seed: int,
    mode: str,
    backend: str,
    cpu: int | None,
    target_ns: int,
) -> int:
    """Grow repetitions on the baseline until one sample reaches ``target_ns``.

    Returns
    -------
    int
        The frozen repetition count both arms use for this class.
    """
    repetitions = 1
    while True:
        sample = run_binary(binary, cell, repetitions, seed, mode, backend, cpu)
        if sample.elapsed_ns >= target_ns or repetitions >= MAX_REPETITIONS:
            return repetitions
        repetitions = min(repetitions * 2, MAX_REPETITIONS)


def paired_observations(
    first: Path,
    second: Path,
    cell: Cell,
    repetitions: int,
    seed: int,
    pairs: int,
    mode: str,
    backend: str,
    cpu: int | None,
    order: random.Random,
) -> list[tuple[Sample, Sample]]:
    """Run ``pairs`` paired observations, balancing which arm runs first.

    Returns
    -------
    list[tuple[Sample, Sample]]
        ``(first-arm, second-arm)`` observations in round order.
    """
    observations: list[tuple[Sample, Sample]] = []
    for _ in range(pairs):
        if order.random() < 0.5:
            first_sample = run_binary(first, cell, repetitions, seed, mode, backend, cpu)
            second_sample = run_binary(
                second, cell, repetitions, seed, mode, backend, cpu
            )
        else:
            second_sample = run_binary(
                second, cell, repetitions, seed, mode, backend, cpu
            )
            first_sample = run_binary(first, cell, repetitions, seed, mode, backend, cpu)
        observations.append((first_sample, second_sample))
    return observations


def metadata(
    baseline: Path, candidate: Path, seed: int, pairs: int, resamples: int, mode: str
) -> dict[str, object]:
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
        "seed": seed,
        "pairs": pairs,
        "resamples": resamples,
        "mode": mode,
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