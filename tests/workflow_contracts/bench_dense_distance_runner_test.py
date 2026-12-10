"""Unit and end-to-end tests for the dense benchmark runner and CLI.

The pair-planning, calibration, environment and executable-resolution paths are
tested with stubbed processes, and the CLI is exercised against a stub
benchmark executable so its argument handling and report shape are checked
without building the real benchmark.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

import bench_dense_distance_test_support as support
import bench_dense_distance_matrix as matrix
import bench_dense_distance_runner as runner


def _spec() -> runner.RunSpec:
    """Build a one-candidate run specification."""
    return runner.RunSpec(matrix.Cell(2, 1, 0.05), 228, "complete", "avx2", None)


def test_digest_matches_hashlib(tmp_path: Path) -> None:
    """The digest is the SHA-256 of the file bytes."""
    path = tmp_path / "payload.txt"
    path.write_text("abc", encoding="utf-8")

    assert runner.digest(path) == hashlib.sha256(b"abc").hexdigest()


def test_metadata_records_the_requested_conditions() -> None:
    """Report metadata names the protocol settings and per-arm builds."""
    spec = runner.ReportSpec(228, 20, 10000, "complete", "avx2", 2, 250, False)
    builds = ({"source_sha": "baseline"}, {"source_sha": "candidate"})
    described = runner.metadata(Path("/bin/true"), Path("/bin/false"), spec, builds)

    assert described["seed"] == 228, described
    assert described["pairs"] == 20, described
    assert described["resamples"] == 10000, described
    assert described["mode"] == "complete", described
    assert described["backend"] == "avx2", described
    assert described["cpu_requested"] == 2, described
    assert described["target_ms"] == 250, described
    assert "rustflags" in described, described
    assert "source_sha" in described, described
    assert "source_dirty" in described, described
    assert described["baseline"]["build"] == builds[0], described
    assert described["candidate"]["build"] == builds[1], described


def _git_repo(root: Path, marker: str) -> None:
    """Create a one-commit Git worktree carrying *marker*."""
    (root / "chutoro-benches").mkdir(parents=True)
    (root / "chutoro-benches" / "Cargo.toml").write_text(
        "[package]\nname = \"fixture\"\n", encoding="utf-8"
    )
    (root / "marker.txt").write_text(marker, encoding="utf-8")
    subprocess.run(["/usr/bin/git", "-C", str(root), "init", "-q"], check=True)
    subprocess.run(["/usr/bin/git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "/usr/bin/git",
            "-C",
            str(root),
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "user.name=Fixture",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )


def _arm_artifacts(
    path: Path, executable: Path, root: Path, features: list[str]
) -> Path:
    """Write one arm's Cargo artifact record and return its path."""
    record = {
        "reason": "compiler-artifact",
        "target": {"name": "dense_distance", "kind": ["bench"]},
        "executable": str(executable),
        "manifest_path": str(root / "chutoro-benches" / "Cargo.toml"),
        "features": features,
        "profile": {"opt_level": "3"},
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def test_build_record_distinguishes_the_two_arms(
    tmp_path: Path, monkeypatch
) -> None:
    """Each arm's record names its own worktree, commit, features and flags."""
    baseline_root = tmp_path / "baseline"
    candidate_root = tmp_path / "candidate"
    _git_repo(baseline_root, "baseline")
    _git_repo(candidate_root, "candidate")
    baseline_exe = tmp_path / "baseline-exe"
    candidate_exe = tmp_path / "candidate-exe"
    baseline_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    candidate_exe.write_text("#!/bin/sh\n", encoding="utf-8")
    baseline_artifacts = _arm_artifacts(
        tmp_path / "baseline.json", baseline_exe, baseline_root, ["default"]
    )
    candidate_artifacts = _arm_artifacts(
        tmp_path / "candidate.json",
        candidate_exe,
        candidate_root,
        ["default", "simd_avx2"],
    )
    monkeypatch.setenv("RUSTFLAGS", "-D warnings")

    baseline = runner.build_record(baseline_artifacts)
    candidate = runner.build_record(candidate_artifacts)

    assert baseline["source_root"] == str(baseline_root.resolve()), baseline
    assert baseline["source_sha"] != candidate["source_sha"], (baseline, candidate)
    assert baseline["source_dirty"] is False, baseline
    assert baseline["features"] == ["default"], baseline
    assert candidate["features"] == ["default", "simd_avx2"], candidate
    assert baseline["rustflags"] == "-D warnings", baseline
    assert baseline["binary_sha256"] == runner.digest(baseline_exe), baseline
    assert len(str(baseline["worktree_diff_sha256"])) == 64, baseline


def test_child_environment_forces_one_rayon_thread(monkeypatch) -> None:
    """The launch environment pins Rayon and keeps ambient variables."""
    monkeypatch.setenv("DENSE_BENCH_SENTINEL", "present")

    environment = runner.child_environment()

    assert environment["RAYON_NUM_THREADS"] == "1"
    assert environment["DENSE_BENCH_SENTINEL"] == "present"


def _run_calibration(
    monkeypatch,
    elapsed_for: Callable[[int], int],
    target_ns: int = 500,
    cap: int | None = None,
) -> tuple[int, list[int]]:
    """Run calibration with a stubbed sampler and return its result and calls."""
    calls: list[int] = []

    def fake_run(_binary: Path, _spec: runner.RunSpec, repetitions: int) -> matrix.Sample:
        """Record the repetitions and return a synthetic sample."""
        calls.append(repetitions)
        return support.sample(elapsed_for(repetitions))

    monkeypatch.setattr(runner, "run_binary", fake_run)
    if cap is not None:
        monkeypatch.setattr(runner, "MAX_REPETITIONS", cap)
    return runner.calibrate(Path("/bin/true"), _spec(), target_ns), calls


def test_calibrate_doubles_until_the_target(monkeypatch) -> None:
    """Calibration doubles repetitions until the first sample reaches the target."""
    repetitions, calls = _run_calibration(
        monkeypatch, lambda count: 100 if count < 4 else 1000
    )

    assert repetitions == 4
    assert calls == [1, 2, 4]


def test_calibrate_fails_when_the_repetition_cap_is_reached(monkeypatch) -> None:
    """An undersized sample is never classified as a decision."""
    with pytest.raises(RuntimeError, match="did not reach"):
        _run_calibration(monkeypatch, lambda _count: 0, cap=8)


def test_paired_observations_uses_both_arms_and_the_plan(monkeypatch) -> None:
    """Each round launches both binaries with the planned repetition count."""
    calls: list[tuple[Path, int]] = []

    def fake_run(binary: Path, _spec: runner.RunSpec, repetitions: int) -> matrix.Sample:
        """Record each launch and return a synthetic sample."""
        calls.append((binary, repetitions))
        return support.sample(1000 + len(calls))

    monkeypatch.setattr(runner, "run_binary", fake_run)
    first = Path("/bin/true")
    second = Path("/bin/false")
    plan = runner.PairPlan(5, 3, random.Random(228))

    observations = runner.paired_observations(first, second, _spec(), plan)

    assert len(observations) == 3
    assert len(calls) == 6
    assert all(repetitions == 5 for _, repetitions in calls)
    assert sum(1 for _, _, first_arm_first in observations if first_arm_first) == 2
    for round_index, (_, _, first_arm_first) in enumerate(observations):
        round_calls = calls[round_index * 2 : round_index * 2 + 2]
        expected = [first, second] if first_arm_first else [second, first]
        assert [binary for binary, _ in round_calls] == expected


def test_run_binary_reports_a_failed_process(monkeypatch) -> None:
    """A non-zero benchmark exit becomes a RuntimeError."""
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 1, "", "boom"),
    )

    with pytest.raises(RuntimeError):
        runner.run_binary(Path("/bin/true"), _spec(), 1)


def test_run_binary_requires_taskset_for_requested_affinity(monkeypatch) -> None:
    """A requested CPU pin fails when taskset cannot be found."""
    spec = runner.RunSpec(matrix.Cell(2, 1, 0.05), 228, "complete", "avx2", 3)
    monkeypatch.setattr(runner.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError):
        runner.run_binary(Path("/bin/true"), spec, 1)


@pytest.mark.parametrize(
    "stdout",
    [
        pytest.param("not json", id="not-json"),
        pytest.param('{"elapsed_ns": 1}', id="missing-fields"),
        pytest.param(
            '{"elapsed_ns": "x", "checksum": "a", "backend": "avx2"}',
            id="non-numeric-elapsed",
        ),
    ],
)
def test_run_binary_rejects_malformed_observation(monkeypatch, stdout: str) -> None:
    """Unparseable output becomes a RuntimeError naming the command and output."""
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout, ""),
    )

    with pytest.raises(RuntimeError, match="printed malformed output") as raised:
        runner.run_binary(Path("/bin/true"), _spec(), 1)
    assert stdout in str(raised.value), raised.value


def test_cli_requires_the_registered_decision_settings(tmp_path: Path) -> None:
    """A decision run requires every registered setting and both build records."""
    cli = support.cli_module()
    base = [
        "--baseline-artifacts",
        "artifacts.json",
        "--output",
        str(tmp_path / "report.json"),
    ]
    records = ["--baseline-build-record", "b.json", "--candidate-build-record", "c.json"]
    complete = [
        *base,
        "--cpu",
        "2",
        "--pairs",
        "20",
        "--resamples",
        "10000",
        *records,
    ]

    assert cli.parse_args(complete).pairs == 20
    for case in (
        [*base, "--cpu", "2", "--pairs", "19", *records],
        [*base, "--cpu", "2", "--target-ms", "249", *records],
        [*base, "--cpu", "2", "--resamples", "1", *records],
        [*base, "--cpu", "2", "--seed", "7", *records],
        [*base, "--cpu", "2", "--backend", "any", *records],
        [*base, "--cpu", "2", "--mode", "packed", *records],
        [*base, "--cpu", "2"],
        [*base, "--cpu", "2", "--baseline-build-record", "b.json"],
        base,
    ):
        with pytest.raises(SystemExit):
            cli.parse_args(case)

    arguments = cli.parse_args([*base, "--pairs", "19", "--exploratory"])
    assert arguments.exploratory is True
    aa_only = cli.parse_args(
        [*base, "--cpu", "2", "--aa-only", "--baseline-build-record", "b.json"]
    )
    assert aa_only.aa_only is True


def test_cli_record_build_writes_an_arm_record(tmp_path: Path) -> None:
    """The record-build mode writes the artifact's provenance and exits."""
    cli = support.cli_module()
    executable = tmp_path / "stub-bench"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    artifacts = _arm_artifacts(
        tmp_path / "artifacts.json",
        executable,
        support.ROOT,
        ["default", "simd_avx2"],
    )
    output = tmp_path / "build.json"

    exit_code = cli.main(
        [
            "--record-build",
            "--baseline-artifacts",
            str(artifacts),
            "--output",
            str(output),
        ]
    )

    written = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0, written
    assert written["features"] == ["default", "simd_avx2"], written
    assert written["binary_sha256"] == runner.digest(executable), written
    assert written["source_sha"] is not None, written


@pytest.mark.parametrize("option", ["--pairs", "--resamples", "--target-ms"])
@pytest.mark.parametrize("value", ["0", "-5"])
def test_cli_rejects_non_positive_counts(
    tmp_path: Path, option: str, value: str
) -> None:
    """Sampling counts below one are rejected before any run starts.

    ``--exploratory`` waives the twenty-pair minimum, not validity: zero pairs
    or resamples would fail later with a bare indexing error.
    """
    cli = support.cli_module()
    base = [
        "--baseline-artifacts",
        "artifacts.json",
        "--output",
        str(tmp_path / "report.json"),
        "--exploratory",
    ]

    with pytest.raises(SystemExit):
        cli.parse_args([*base, option, value])

    attribute = option.lstrip("-").replace("-", "_")
    assert getattr(cli.parse_args([*base, option, "1"]), attribute) == 1, attribute


def test_cli_aa_only_writes_the_report(tmp_path: Path) -> None:
    """The AA-only CLI path resolves, calibrates and writes a report."""
    stub = support.stub_binary(tmp_path / "stub-bench.py")
    artifacts = support.artifact(tmp_path / "artifacts.json", stub)
    output = tmp_path / "report.json"
    cli = support.cli_module()

    exit_code = cli.main(
        [
            "--baseline-artifacts",
            str(artifacts),
            "--aa-only",
            "--exploratory",
            "--pairs",
            "1",
            "--resamples",
            "10",
            "--target-ms",
            "1",
            "--cells",
            "2x1",
            "--output",
            str(output),
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert report["metadata"]["exploratory"] is True
    assert report["summary"]["exploratory"] == 1
    assert len(report["cells"]) == 1
    assert report["cells"][0]["candidates"] == 2
    assert report["cells"][0]["classification"] == "exploratory"
    assert len(report["cells"][0]["aa_pairs"]) == 1
    assert report["cells"][0]["undersized_samples"] == 0


def test_cli_rejects_a_malformed_cell_filter(tmp_path: Path) -> None:
    """A malformed filter exits instead of writing a report."""
    stub = support.stub_binary(tmp_path / "stub-bench.py")
    artifacts = support.artifact(tmp_path / "artifacts.json", stub)
    cli = support.cli_module()

    with pytest.raises(SystemExit):
        cli.main(
            [
                "--baseline-artifacts",
                str(artifacts),
                "--aa-only",
                "--exploratory",
                "--cells",
                "bogus",
                "--output",
                str(tmp_path / "report.json"),
            ]
        )