"""Check progress, replay seeds and early termination in the weekly mutation lane."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("failure", [0, 3])
def test_mutation_batches_stop_on_failure(failure: int) -> None:
    """Every started batch has a unique seed and a failure stops later draws."""
    script = Path("scripts/run-hnsw-mutation-batches.sh")
    result = subprocess.run(
        [
            "bash",
            "-c",
            """
            stop_at=$1
            cargo() {
                [[ "$PROPTEST_CASES" == 1000 && "$PROPTEST_TIMEOUT" == 10000 ]] || exit 2
                [[ "$batch" != "$stop_at" ]] || return 124
            }
            source "$2"
            """,
            "test",
            str(failure),
            str(script),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    started = [line for line in result.stdout.splitlines() if line.startswith("starting")]
    assert result.returncode == (124 if failure else 0)
    assert len(started) == (failure or 25)
    assert len({line.split("seed=")[1].split()[0] for line in started}) == len(started)
    assert result.stdout.count("completed batch=") == (failure - 1 if failure else 25)
