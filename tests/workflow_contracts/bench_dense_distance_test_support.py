"""Shared fixtures for the dense benchmark driver tests.

These helpers build synthetic observations, percentile dictionaries, Cargo
artefact records, stub benchmark executables and the CLI module. Test modules
import them instead of duplicating the same small builders.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from workflow_support import ROOT

SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import bench_dense_distance_matrix as matrix  # noqa: E402

#: Limit used by most classification fixtures.
AA_LIMIT = 0.05


def sample(
    elapsed_ns: int, checksum: str = "a", backend: str = "avx2"
) -> matrix.Sample:
    """Build one synthetic observation."""
    return matrix.Sample(elapsed_ns, checksum, backend)


def observation(
    first_ns: int,
    second_ns: int,
    second_checksum: str = "a",
    first_arm_first: bool = True,
) -> tuple[matrix.Sample, matrix.Sample, bool]:
    """Build one synthetic paired observation with its launch order."""
    return sample(first_ns), sample(second_ns, second_checksum), first_arm_first


def backend_observation(
    first_ns: int, second_ns: int, backend: str
) -> tuple[matrix.Sample, matrix.Sample, bool]:
    """Build one synthetic pair whose second arm reports *backend*."""
    return sample(first_ns), sample(second_ns, backend=backend), True


def interval(point: float, lower: float, upper: float) -> dict[str, float]:
    """Build the A/A percentile dictionary the rule consumes."""
    return {"point": point, "lower_975": lower, "upper_975": upper}


def comparison(lower: float, upper: float) -> dict[str, float]:
    """Build the comparison dictionary the rule consumes."""
    return {"point": lower, "lower_975": lower, "upper_95": upper}


def artifact(path: Path, executable: Path) -> Path:
    """Write a Cargo artifact record naming one benchmark executable."""
    record = {
        "reason": "compiler-artifact",
        "target": {"name": "dense_distance", "kind": ["bench"]},
        "executable": str(executable),
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


def stub_binary(path: Path) -> Path:
    """Write an executable that reports one fixed-work observation."""
    path.write_text(
        "\n".join(
            (
                "#!/usr/bin/env python3",
                "import json",
                "import sys",
                'repetitions = int(sys.argv[sys.argv.index("--repetitions") + 1])',
                "print(json.dumps({",
                '    "mode": "complete",',
                '    "candidates": 2,',
                '    "dimensions": 1,',
                '    "repetitions": repetitions,',
                '    "elapsed_ns": 1000000 + repetitions,',
                '    "checksum": "0000000000000000",',
                '    "backend": "avx2",',
                "}))",
                "",
            )
        ),
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def cli_module():
    """Load the dashed CLI filename as an importable module."""
    name = "bench_dense_distance_cli"
    spec = importlib.util.spec_from_file_location(
        name, SCRIPTS / "bench-dense-distance.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("the dense benchmark CLI could not be loaded")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module