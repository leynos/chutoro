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


def read_text(path: Path) -> str | None:
    """Return the text of `path`, or `None` if the batch never wrote it."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None


def split_lines(text: str | None) -> tuple[list[str], int]:
    """Return the complete lines of `text`, and how many were cut short.

    A kill can cut the last line anywhere, even where the rest still looks
    valid, so a line counts only once its newline is written.
    """
    *complete, rest = (text or "").split("\n")
    return complete, int(bool(rest))


def parse_cases(text: str | None) -> tuple[list[dict], int]:
    """Return the outcomes in `cases.jsonl`, and how many are unreadable."""
    lines, unreadable = split_lines(text)
    cases = []
    for line in lines:
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError:
            unreadable += 1
    return cases, unreadable


class Progress(typ.NamedTuple):
    """What the progress log of the last case shows."""

    phase: str
    active_seconds: float
    peaks: list[int]


class CaseLog(typ.NamedTuple):
    """A phase log: the outcomes recorded before its case, then its lines."""

    outcomes_before: int
    lines: list[list[str]]


def parse_log(text: str | None) -> CaseLog:
    """Split a phase log into its `outcomes N` header and its phase lines.

    Each phase line is `MILLISECONDS PEAK_KIB PHASE`.
    """
    outcomes_before = 0
    lines = []
    for line in split_lines(text)[0]:
        if line.startswith("outcomes "):
            outcomes_before = int(line.split(" ")[1])
        else:
            lines.append(line.split(" ", 2))
    return CaseLog(outcomes_before, lines)


def parse_progress(text: str | None, outcomes: str | None, now: float) -> Progress:
    """Read `phases.log`, the last case's progress, up to the time `now`.

    The case is over once `cases.jsonl` holds a whole outcome past the length
    that the log gives. A line cut short is not one, even if a recovery ended it
    and then stopped. Until then the case has been active since its first phase
    line.
    Afterwards the batch was generating input, choosing a smaller failing case,
    or forking, which the record cannot tell apart.
    """
    log = parse_log(text)
    lines = log.lines
    if not lines:
        # The recorder writes the header and first phase together, so a log
        # without a phase line was not left by a case that stopped.
        return Progress("none" if text is None else "saving_input", 0.0, [])
    peaks = [int(peak) for _, peak, _ in lines if peak.isdigit()]
    phase = lines[-1][2]
    if parse_cases((outcomes or "")[log.outcomes_before :])[0]:
        return Progress("between_cases", 0.0, peaks)
    active = max(0.0, now - int(lines[0][0]) / 1e3)
    return Progress(phase.replace(" ", "_"), active, peaks)


def first_failure_phase(text: str | None) -> str:
    """Name the last phase in `first-failure-phases.log`.

    The recorder sets that case aside once a later one starts. Until then it is
    the last case, and `last_phase` describes it.
    """
    lines = parse_log(text).lines
    return lines[-1][2].replace(" ", "_") if lines else "none"


def summarize(directory: Path, started: float, now: float) -> str:
    """Describe the cases recorded in `directory` as `key=value` fields.

    `overhead_s` excludes `active_s`, the time spent in an unfinished case.
    `rejected` counts cases that the property rejected, not inputs discarded
    while generating one. `interrupted` counts cases that a later case found
    unfinished, such as one that exceeded its time limit. `seen_process_peak_kib`
    is the highest process peak read as a phase began or a case ended, so it
    misses memory that a stalled phase took later.
    """
    recorded = read_text(directory / "cases.jsonl")
    cases, unreadable = parse_cases(recorded)
    outcomes = [case["outcome"] for case in cases]
    elapsed = [case["elapsed_us"] for case in cases]
    progress = parse_progress(read_text(directory / "phases.log"), recorded, now)
    first_failure = read_text(directory / "first-failure-phases.log")
    peaks = [case["process_peak_kib"] for case in cases if case["process_peak_kib"]]
    peaks += progress.peaks
    case_seconds = sum(elapsed) / 1e6
    wall_seconds = now - started
    overhead_seconds = wall_seconds - case_seconds - progress.active_seconds
    fields = {
        "passed": outcomes.count("passed"),
        "rejected": outcomes.count("rejected"),
        "failed": outcomes.count("failed"),
        "interrupted": outcomes.count("interrupted"),
        "shrinking": sum(case["after_failure"] for case in cases),
        "slowest_ms": f"{max(elapsed, default=0) / 1e3:.1f}",
        "case_s": f"{case_seconds:.1f}",
        "active_s": f"{progress.active_seconds:.1f}",
        "wall_s": f"{wall_seconds:.1f}",
        "overhead_s": f"{overhead_seconds:.1f}",
        "seen_process_peak_kib": max(peaks, default="unknown"),
        "unreadable": unreadable,
        "first_failure_phase": first_failure_phase(first_failure),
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
