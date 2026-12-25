"""Check progress, replay seeds and early termination in the weekly mutation lane."""

import subprocess
from pathlib import Path

import pytest
import yaml

TEST_NAME = "hnsw::tests::property::tests::hnsw_mutations_preserve_invariants_proptest"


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
                echo "cargo $*"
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
    commands = {line for line in result.stdout.splitlines() if line.startswith("cargo")}
    assert result.returncode == (124 if failure else 0)
    assert commands == {f"cargo nextest run --profile ci -p chutoro-core -E test(={TEST_NAME})"}
    assert len(started) == (failure or 25)
    assert len({line.split("seed=")[1].split()[0] for line in started}) == len(started)
    assert result.stdout.count("completed batch=") == (failure - 1 if failure else 25)


def test_batch_log_survives_a_passing_run() -> None:
    """The weekly job uploads the batch record unless the run is cancelled."""
    workflow = yaml.safe_load(Path(".github/workflows/property-tests.yml").read_text())
    steps = workflow["jobs"]["property-tests-weekly"]["steps"]
    uploads = [
        step
        for step in steps
        if step.get("with", {}).get("path") == "/tmp/property-hnsw-mutation.log"
    ]
    assert len(uploads) == 1
    assert uploads[0]["if"] == "${{ !cancelled() && matrix.suite == 'hnsw' }}"
