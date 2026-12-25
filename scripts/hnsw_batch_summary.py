"""Summarize one weekly HNSW mutation batch from its case record.

Called by `run-hnsw-mutation-batches.sh` as
`hnsw_batch_summary.py STATUS BATCH DIRECTORY STARTED`, where `STARTED` is the
batch's start in seconds since the epoch. Prints one line.
"""

import json
import sys
import time
import typing as typ
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    """Return the lines of `path`, or none if the batch never wrote it."""
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []


def parse_cases(lines: list[str]) -> list[dict]:
    """Parse outcome lines, dropping one cut short by a kill."""
    cases = []
    for line in lines:
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return cases


class Progress(typ.NamedTuple):
    """What the progress log of the last case shows."""

    phase: str
    active_seconds: float
    peaks: list[int]


def read_progress(directory: Path, now: float) -> Progress:
    """Read the last case's progress log, up to the time `now`.

    Each line is `MILLISECONDS PEAK_KIB PHASE`; one cut short by a kill is
    dropped. A case that never logged `done` was still running, so it has been
    active since its first line. After `done`, the batch was generating input,
    choosing a smaller failing case, or forking, which the log cannot tell apart.
    """
    path = directory / "phases.log"
    lines = [line.split(" ", 2) for line in read_lines(path)]
    lines = [line for line in lines if len(line) == 3 and line[0].isdigit()]
    if not lines:
        # The recorder empties the log before it writes the first line.
        return Progress("saving_input" if path.exists() else "none", 0.0, [])
    peaks = [int(peak) for _, peak, _ in lines if peak.isdigit()]
    phase = lines[-1][2]
    if phase == "done":
        return Progress("between_cases", 0.0, peaks)
    active = max(0.0, now - int(lines[0][0]) / 1e3)
    return Progress(phase.replace(" ", "_"), active, peaks)


def summarize(directory: Path, started: float, now: float) -> str:
    """Describe the cases recorded in `directory` as `key=value` fields.

    `overhead_s` excludes `active_s`, the time spent in an unfinished case.
    `rejected` counts cases that the property rejected, not inputs discarded
    while generating one.
    """
    lines = read_lines(directory / "cases.jsonl")
    cases = parse_cases(lines)
    outcomes = [case["outcome"] for case in cases]
    elapsed = [case["elapsed_us"] for case in cases]
    progress = read_progress(directory, now)
    peaks = [case["peak_rss_kib"] for case in cases if case["peak_rss_kib"]]
    peaks += progress.peaks
    case_seconds = sum(elapsed) / 1e6
    wall_seconds = now - started
    overhead_seconds = wall_seconds - case_seconds - progress.active_seconds
    fields = {
        "passed": outcomes.count("passed"),
        "rejected": outcomes.count("rejected"),
        "failed": outcomes.count("failed"),
        "shrinking": sum(case["after_failure"] for case in cases),
        "slowest_ms": f"{max(elapsed, default=0) / 1e3:.1f}",
        "case_s": f"{case_seconds:.1f}",
        "active_s": f"{progress.active_seconds:.1f}",
        "wall_s": f"{wall_seconds:.1f}",
        "overhead_s": f"{overhead_seconds:.1f}",
        "peak_rss_kib": max(peaks, default="unknown"),
        "unreadable": len(lines) - len(cases),
        "last_phase": progress.phase,
    }
    return " ".join(f"{key}={value}" for key, value in fields.items())


def main(arguments: list[str]) -> None:
    """Print the summary line for the batch named by `arguments`."""
    status, batch, directory, started = arguments
    fields = summarize(Path(directory), float(started), time.time())
    print(f"summary batch={batch} status={status} {fields}")


if __name__ == "__main__":
    main(sys.argv[1:])
