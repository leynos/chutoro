#!/usr/bin/env python3
"""Count executable lines in the dense query maintenance inventory.

The 2.2.8 evaluation compares a fixed inventory of query-specific whole files
and named functions between the approved base revision and a candidate
revision. The count blanks comments and literals with the repository's own Rust
reader and then counts nonblank lines. New supporting files are counted whole.

A candidate revision that no longer exists (the measured null removed it) can
still be counted if a worktree or commit preserving it is supplied. The
manifest digest identifies the inventory the counts describe.

Examples
--------
```console
python3 scripts/count-dense-query-maintenance.py --revision \
  f8b4892233144cba4f0acea9b71aa288e155114d
python3 scripts/count-dense-query-maintenance.py --digest
```
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "workflow_contracts"))

from rust_scanning import _blank, _regions  # noqa: E402
from rust_source_reading import function_body  # noqa: E402

#: Query-specific files counted whole.
WHOLE_FILES = (
    "chutoro-providers/dense/src/simd/point_view.rs",
    "chutoro-providers/dense/src/simd/kani_proofs.rs",
    "chutoro-providers/dense/src/simd/tests/parity/query_points.rs",
    "chutoro-providers/dense/src/simd/tests/parity/strategies.rs",
    "chutoro-providers/dense/src/simd/tests/entrypoints.rs",
    "chutoro-providers/dense/src/simd/tests/support_masks.rs",
    "chutoro-providers/dense/src/simd/tests/mod.rs",
    "chutoro-providers/dense/src/simd/kernels/x86_simd.rs",
    "chutoro-providers/dense/src/simd/kernels/neon_simd.rs",
    "chutoro-providers/dense/src/simd/kernels/portable_simd.rs",
)

#: Query-specific functions counted inside shared files.
FUNCTION_RANGES = {
    "chutoro-providers/dense/src/simd/mod.rs": (
        "euclidean_distance_query_points",
        "collect_packed_query_distances",
        "should_pack_query_points",
        "should_pack_query_points_for_backend",
        "selected_backend_name",
        "query_points_kernel",
    ),
    "chutoro-providers/dense/src/simd/kernels/mod.rs": (
        "euclidean_distance_query_points",
        "query_points_entry",
        "euclidean_distance_query_points_scalar",
        "euclidean_distance_query_points_portable_simd_entry",
        "select_euclidean_query_points_kernel",
        "write_finalized_outputs",
        "write_lane_outputs",
        "finalize_distance",
    ),
}


def manifest_text() -> str:
    """Return the canonical inventory description hashed by ``--digest``."""
    lines = ["whole:" + ",".join(WHOLE_FILES)]
    for path, names in FUNCTION_RANGES.items():
        lines.append(f"{path}:" + ",".join(names))
    return "\n".join(lines) + "\n"


def manifest_digest() -> str:
    """Return the SHA-256 digest of the canonical inventory description."""
    return hashlib.sha256(manifest_text().encode("utf-8")).hexdigest()


def read_source(path: str, revision: str | None) -> str | None:
    """Read a source at a revision, or from the working tree when absent."""
    if revision is None:
        target = ROOT / path
        return target.read_text(encoding="utf-8") if target.exists() else None
    completed = subprocess.run(
        ["/usr/bin/git", "-C", str(ROOT), "show", f"{revision}:{path}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout if completed.returncode == 0 else None


def count_text(text: str) -> int:
    """Return the nonblank executable lines in a source after blanking."""
    blanked = _blank(text, _regions(text))
    return sum(1 for line in blanked.splitlines() if line.strip())


def count_function(text: str, name: str) -> int | None:
    """Return a named function's nonblank lines, or ``None`` when absent."""
    body = function_body(text, name)
    if body is None:
        return None
    return sum(1 for line in body.splitlines() if line.strip())


def _whole_file_entry(path: str, revision: str | None) -> tuple[int, str]:
    """Count one whole file and return its report line."""
    text = read_source(path, revision)
    if text is None:
        return 0, f"MISSING {path}"
    count = count_text(text)
    return count, f"{count:5d} {path}"


def _range_entry(
    path: str, names: tuple[str, ...], revision: str | None
) -> tuple[int, str, list[str]]:
    """Count one shared file's ranges and describe any absent functions."""
    text = read_source(path, revision)
    if text is None:
        return 0, f"MISSING {path}", []
    values = {name: count_function(text, name) for name in names}
    count = sum(value for value in values.values() if value is not None)
    absent = [
        f"    - {path}:{name} (absent)"
        for name, value in values.items()
        if value is None
    ]
    return count, f"{count:5d} {path} (ranges)", absent


def inventory(revision: str | None) -> tuple[int, list[str]]:
    """Return the total count and per-entry report for one revision."""
    total = 0
    report: list[str] = []
    for path in WHOLE_FILES:
        count, line = _whole_file_entry(path, revision)
        total += count
        report.append(line)
    for path, names in FUNCTION_RANGES.items():
        count, line, absent = _range_entry(path, names, revision)
        total += count
        report.append(line)
        report.extend(absent)
    return total, report


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--revision",
        help="git revision to count; defaults to the working tree",
    )
    parser.add_argument(
        "--digest",
        action="store_true",
        help="print only the manifest digest",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print the inventory count and digest."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    digest = manifest_digest()
    if args.digest:
        print(digest)
        return 0
    total, report = inventory(args.revision)
    for line in report:
        print(line)
    print(f"TOTAL {total}")
    print(f"MANIFEST_SHA256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())