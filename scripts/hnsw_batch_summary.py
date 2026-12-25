"""Summarize one weekly HNSW mutation batch from its case record.

Called by `run-hnsw-mutation-batches.sh` as
`hnsw_batch_summary.py STATUS BATCH DIRECTORY STARTED`, where `STARTED` is the
batch's start in seconds since the epoch. Prints one line.
"""

import json
import sys
import time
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


def last_phase(directory: Path) -> str:
    """Name the last phase logged for the last case.

    The recorder saves a case's input and then restarts the phase log. A run
    killed in between leaves the new input beside an empty log.
    """
    phases = read_lines(directory / "phases.log")
    if phases:
        return phases[-1].replace(" ", "_")
    return "starting" if (directory / "last-case.json").exists() else "none"


def summarize(directory: Path, wall_seconds: float) -> str:
    """Describe the cases recorded in `directory` as `key=value` fields."""
    lines = read_lines(directory / "cases.jsonl")
    cases = parse_cases(lines)
    outcomes = [case["outcome"] for case in cases]
    elapsed = [case["elapsed_us"] for case in cases]
    peaks = [case["peak_rss_kib"] for case in cases if case["peak_rss_kib"]]
    case_seconds = sum(elapsed) / 1e6
    fields = {
        "passed": outcomes.count("passed"),
        "rejected": outcomes.count("rejected"),
        "failed": outcomes.count("failed"),
        "shrinking": sum(case["after_failure"] for case in cases),
        "slowest_ms": f"{max(elapsed, default=0) / 1e3:.1f}",
        "case_s": f"{case_seconds:.1f}",
        "wall_s": f"{wall_seconds:.1f}",
        "overhead_s": f"{wall_seconds - case_seconds:.1f}",
        "peak_rss_kib": max(peaks, default="unknown"),
        "unreadable": len(lines) - len(cases),
        "last_phase": last_phase(directory),
    }
    return " ".join(f"{key}={value}" for key, value in fields.items())


def main(arguments: list[str]) -> None:
    """Print the summary line for the batch named by `arguments`."""
    status, batch, directory, started = arguments
    wall_seconds = time.time() - float(started)
    print(
        f"summary batch={batch} status={status} "
        f"{summarize(Path(directory), wall_seconds)}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
