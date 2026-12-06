"""Properties the sampler's reduction must hold over generated readings.

Hand-picked cases pin the arithmetic to known values; these properties drive
the same peak, percentage and low-water reduction over generated readings, so
a rule that only happens to work on the examples is caught. The two readings
are the sequence the CLI exposes deterministically: the start sample and the
report's final sample. A generated value that only one of them can produce
still has to reach the summary.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import itertools
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from resource_sampler_support import (
    run_action,
    write_disk_reading,
    write_meminfo,
)

#: Distinguish generated examples so their summaries never share a file.
_EXAMPLES = itertools.count()

#: The fake filesystem's capacity, chosen to keep the generated disk readings
#: plausible and the percentage arithmetic exact.
DISK_TOTAL_KIB = 200_000

#: Total memory in KiB, from 1 GiB to 32 GiB.
TOTAL_KIB = st.integers(min_value=1_048_576, max_value=33_554_432)

#: Free disk in KiB, up to the fake filesystem's capacity.
FREE_KIB = st.integers(min_value=0, max_value=DISK_TOTAL_KIB)


@st.composite
def _readings(draw: st.DrawFn) -> tuple[int, int, int, int, int]:
    """Return a total, two used values and two free values that fit."""
    total = draw(TOTAL_KIB)
    # A real kernel always has some memory in use; a zero peak would exercise
    # the "unavailable" branch instead of the reduction.
    used_initial = draw(st.integers(min_value=1, max_value=total))
    used_final = draw(st.integers(min_value=1, max_value=total))
    free_initial = draw(FREE_KIB)
    free_final = draw(FREE_KIB)
    return total, used_initial, used_final, free_initial, free_final


@settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(readings=_readings())
def test_the_summary_reduces_generated_readings_to_their_worst_values(
    tmp_path: Path,
    start_sampler,
    readings: tuple[int, int, int, int, int],
) -> None:
    """The peak is the larger reading and the low-water mark the smaller.

    The start sample records the initial readings and the report records the
    final ones, so the expected values are the maxima and minima across the
    pair regardless of when the background loop last woke.
    """
    total, used_initial, used_final, free_initial, free_final = readings
    root = tmp_path / f"example-{next(_EXAMPLES)}"
    root.mkdir()
    environment = start_sampler(
        root=root, total_kib=total, used_kib=used_initial, free_kib=free_initial
    )
    write_meminfo(root / "meminfo", total_kib=total, available_kib=total - used_final)
    write_disk_reading(root / "df-readings", free_kib=free_final)

    reported = run_action("report", environment)

    assert reported.returncode == 0, reported.stderr
    peak_used = max(used_initial, used_final)
    min_free = min(free_initial, free_final)
    peak_disk = DISK_TOTAL_KIB - min_free
    expected_memory = (
        f"| Peak memory used | {peak_used // 1024} MiB of {total // 1024} MiB "
        f"({peak_used * 100 // total}%) |"
    )
    expected_disk = (
        f"| Peak disk used | {peak_disk // 1024} MiB of "
        f"{DISK_TOTAL_KIB // 1024} MiB "
        f"({peak_disk * 100 // DISK_TOTAL_KIB}%) |"
    )
    expected_free = f"| Minimum free disk | {min_free // 1024} MiB |"
    summary = (root / "summary.md").read_text(encoding="utf-8")
    assert expected_memory in summary, (
        f"readings={readings}; expected {expected_memory!r}; summary={summary!r}"
    )
    assert expected_disk in summary, (
        f"readings={readings}; expected {expected_disk!r}; summary={summary!r}"
    )
    assert expected_free in summary, (
        f"readings={readings}; expected {expected_free!r}; summary={summary!r}"
    )