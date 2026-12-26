"""Check that the weekly batch summary survives a record cut at any point."""

import json
import sys
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from hnsw_batch_summary import parse_cases, parse_progress, summarize

OUTCOMES = ("passed", "rejected", "failed", "interrupted")
PHASES = ("saving input", "started", "build", "operation 3", "invariants 12")
PEAKS = st.none() | st.integers(1, 10**7)

CASES = st.lists(
    st.fixed_dictionaries(
        {
            "outcome": st.sampled_from(OUTCOMES),
            "elapsed_us": st.integers(0, 10**7),
            "after_failure": st.booleans(),
            "process_peak_kib": PEAKS,
        }
    ),
    max_size=4,
)
PROGRESS = st.lists(
    st.tuples(st.integers(1, 10**12), PEAKS, st.sampled_from(PHASES)), max_size=4
)


@settings(deadline=None)
@given(CASES)
def test_outcomes_cut_anywhere_count_only_complete_lines(cases: list[dict]) -> None:
    """Every prefix keeps its whole lines and reports at most one as unreadable."""
    text = "".join(f"{json.dumps(case)}\n" for case in cases)
    for cut in range(len(text) + 1):
        prefix = text[:cut]
        kept = cases[: prefix.count("\n")]
        unreadable = int(prefix != "" and not prefix.endswith("\n"))
        assert parse_cases(prefix) == (kept, unreadable)


@settings(deadline=None)
@given(PROGRESS)
def test_progress_cut_anywhere_names_a_whole_phase(
    entries: list[tuple[int, int | None, str]],
) -> None:
    """A phase counts once its line is whole, and so does the header."""
    text = "outcomes 5\n" + "".join(
        f"{time} {'unknown' if peak is None else peak} {phase}\n"
        for time, peak, phase in entries
    )
    for cut in range(len(text) + 1):
        prefix = text[:cut]
        whole = entries[: max(0, prefix.count("\n") - 1)]
        phase = whole[-1][2] if whole else "saving input"
        progress = parse_progress(prefix, None, 0.0)
        assert progress.phase == phase.replace(" ", "_")
        assert progress.peaks == [peak for _, peak, _ in whole if peak is not None]


@settings(deadline=None)
@given(CASES.filter(bool))
def test_stopped_case_is_active_or_counted_but_never_both(cases: list[dict]) -> None:
    """Cutting the last outcome anywhere leaves its case active until it is whole."""
    lines = [f"{json.dumps(case)}\n" for case in cases]
    before, last = "".join(lines[:-1]), lines[-1]
    log = f"outcomes {len(before)}\n1000 1 started\n"
    for cut in range(len(last) + 1):
        outcomes = before + last[:cut]
        counted = len(parse_cases(outcomes)[0])
        progress = parse_progress(log, outcomes, 61.0)
        is_active = progress.active_seconds == 60
        assert counted + is_active == len(cases)
        assert is_active == (progress.phase == "started")
        if 0 < cut < len(last) - 1:
            # A recovery ended the line, then stopped before recording the case.
            assert parse_progress(log, f"{outcomes}\n", 61.0) == progress


@settings(deadline=None, max_examples=25)
@given(CASES)
def test_summary_counts_add_up(cases: list[dict]) -> None:
    """Every outcome is counted once, and so is each case after a failure."""
    text = "".join(f"{json.dumps(case)}\n" for case in cases)
    with tempfile.TemporaryDirectory() as name:
        (Path(name) / "cases.jsonl").write_text(text, encoding="utf-8")
        summary = summarize(Path(name), 0.0, 1.0)
    fields = dict(field.split("=") for field in summary.split())
    assert sum(int(fields[outcome]) for outcome in OUTCOMES) == len(cases)
    assert int(fields["shrinking"]) == sum(case["after_failure"] for case in cases)
    assert fields["unreadable"] == "0"
