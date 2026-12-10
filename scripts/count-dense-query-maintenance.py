#!/usr/bin/env python3
"""Count executable lines in the dense query maintenance inventory.

The 2.2.8 evaluation compares a fixed inventory of query-specific sources
between the approved base revision and a candidate revision. Rust files are
blanked with the repository's own reader; other executable sources (Python
automation and BDD feature files) are counted as nonblank, noncomment lines.
Files that did not exist at a revision are reported as absent and contribute
zero, which is how new supporting and candidate files enter the candidate only.
An unknown revision or a missing required source fails the count.

The manifest is the complete maintained surface: query arithmetic and its
selector, retained benchmark and compile-contract support, executable
automation, the candidate's new files (absent from the base) and its proof.
The manifest digest identifies the inventory the counts describe.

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
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "workflow_contracts"))

from rust_scanning import _blank, _regions  # noqa: E402
from rust_source_reading import function_body  # noqa: E402

#: Query-specific files counted whole. Every one must exist at a revision.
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
    "chutoro-providers/dense/src/testing/mod.rs",
    "chutoro-providers/dense/src/testing/tests.rs",
)

#: Retained instrument, automation and candidate files. A file absent at a
#: revision did not exist there and contributes zero.
OPTIONAL_WHOLE_FILES = (
    "chutoro-benches/benches/dense_distance.rs",
    "chutoro-benches/src/dense_distance/mod.rs",
    "chutoro-benches/src/dense_distance/tests.rs",
    "chutoro-benches/tests/benchmark_smoke.rs",
    "chutoro-compile-contracts/tests/dense_testing_feature.rs",
    "chutoro-compile-contracts/tests/fixtures/dense_testing_with_feature/src/main.rs",
    "chutoro-compile-contracts/tests/trybuild/dense_packed_batch_view_private.rs",
    "chutoro-providers/dense/src/simd/kernels/fearless.rs",
    "chutoro-providers/dense/src/simd/kernels/invocation.rs",
    "chutoro-providers/dense/src/simd/query_partition.rs",
    "chutoro-providers/dense/src/simd/tests/fearless_query_points.rs",
    "chutoro-providers/dense/src/testing/bench.rs",
    "chutoro-providers/dense/src/testing/tests/bench.rs",
    "chutoro-providers/dense/tests/dense_query_points.rs",
    "chutoro-providers/dense/tests/features/dense_query_points.feature",
    "verus/dense_query_points.rs",
    "scripts/bench-dense-distance.py",
    "scripts/bench_dense_distance_matrix.py",
    "scripts/bench_dense_distance_provenance.py",
    "scripts/bench_dense_distance_runner.py",
    "scripts/count-dense-query-maintenance.py",
    "tests/workflow_contracts/bench_dense_distance_driver_test.py",
    "tests/workflow_contracts/bench_dense_distance_matrix_test.py",
    "tests/workflow_contracts/bench_dense_distance_provenance_test.py",
    "tests/workflow_contracts/bench_dense_distance_runner_test.py",
    "tests/workflow_contracts/bench_dense_distance_test_support.py",
    "tests/workflow_contracts/rust_source_reading.py",
    "tests/workflow_contracts/trybuild_override_test.py",
)

#: Query-specific functions counted inside shared files. Every one must exist.
FUNCTION_RANGES = {
    "chutoro-providers/dense/src/simd/mod.rs": (
        "euclidean_distance_query_points",
        "collect_packed_query_distances",
        "should_pack_query_points",
        "should_pack_query_points_for_backend",
    ),
    "chutoro-providers/dense/src/simd/kernels/mod.rs": (
        "euclidean_distance_query_points",
        "query_points_entry",
        "euclidean_distance_query_points_scalar",
        "euclidean_distance_query_points_portable_simd_entry",
        "select_euclidean_query_points_kernel",
        "write_lane_outputs",
        "finalize_distance",
    ),
}

#: Functions added with the retained instrument; absent at the base.
OPTIONAL_FUNCTION_RANGES = {
    "chutoro-providers/dense/src/simd/mod.rs": (
        "selected_backend_name",
        "query_points_kernel",
    ),
}


def manifest_text() -> str:
    """Return the canonical inventory description hashed by ``--digest``."""
    lines = ["whole:" + ",".join(WHOLE_FILES)]
    lines.append("optional-whole:" + ",".join(OPTIONAL_WHOLE_FILES))
    for path, names in FUNCTION_RANGES.items():
        lines.append(f"{path}:" + ",".join(names))
    for path, names in OPTIONAL_FUNCTION_RANGES.items():
        lines.append(f"optional {path}:" + ",".join(names))
    return "\n".join(lines) + "\n"


def manifest_digest() -> str:
    """Return the SHA-256 digest of the canonical inventory description."""
    return hashlib.sha256(manifest_text().encode("utf-8")).hexdigest()


def require_revision(revision: str) -> None:
    """Exit when *revision* does not resolve to a commit.

    Parameters
    ----------
    revision
        Revision supplied on the command line.
    """
    completed = subprocess.run(
        [
            "/usr/bin/git",
            "-C",
            str(ROOT),
            "rev-parse",
            "--verify",
            f"{revision}^{{commit}}",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise SystemExit(f"unknown revision {revision!r}")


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


def _nonblank(text: str) -> int:
    """Return the number of nonblank lines in *text*."""
    return sum(1 for line in text.splitlines() if line.strip())


def _is_noncomment_line(line: str) -> bool:
    """Return whether a non-Rust line carries code rather than a comment."""
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith("#")


def _first_docstring(node: ast.AST) -> ast.Expr | None:
    """Return the docstring expression of a module, class or function."""
    owners = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    if not isinstance(node, owners):
        return None
    body = getattr(node, "body", ())
    if not body:
        return None
    first = body[0]
    value = getattr(first, "value", None)
    if isinstance(first, ast.Expr) and isinstance(value, ast.Constant):
        if isinstance(value.value, str):
            return first
    return None


def _docstring_lines(tree: ast.AST) -> set[int]:
    """Return every line number occupied by a module, class or function docstring."""
    documented: set[int] = set()
    for node in ast.walk(tree):
        first = _first_docstring(node)
        if first is not None:
            start = first.lineno
            end = getattr(first, "end_lineno", start)
            documented.update(range(start, end + 1))
    return documented


def _python_executable_lines(text: str) -> int:
    """Count Python lines outside comments and docstrings."""
    documented = _docstring_lines(ast.parse(text))
    return sum(
        1
        for number, line in enumerate(text.splitlines(), start=1)
        if number not in documented and _is_noncomment_line(line)
    )


def count_text(path: str, text: str) -> int:
    """Return the nonblank executable lines in a source.

    Rust sources are blanked with the repository reader, Python sources
    exclude comments and docstrings, and other sources count nonblank,
    noncomment lines.

    Parameters
    ----------
    path
        Repository-relative source path.
    text
        Source text to count.

    Returns
    -------
    int
        Nonblank executable lines.
    """
    if path.endswith(".rs"):
        return _nonblank(_blank(text, _regions(text)))
    if path.endswith(".py"):
        return _python_executable_lines(text)
    return sum(1 for line in text.splitlines() if _is_noncomment_line(line))


def count_function(text: str, name: str) -> int | None:
    """Return a named function's nonblank lines, or ``None`` when absent."""
    body = function_body(text, name)
    if body is None:
        return None
    return _nonblank(body)


def _absence(revision: str | None) -> str:
    """Describe a source that is absent at *revision*."""
    return f"absent at {revision or 'the working tree'}"


def _whole_file_entry(
    path: str, revision: str | None, *, optional: bool
) -> tuple[int, str]:
    """Count one whole file and return its report line."""
    text = read_source(path, revision)
    if text is None:
        if optional:
            return 0, f"{0:5d} {path} ({_absence(revision)})"
        location = revision or "the working tree"
        raise SystemExit(f"required source {path} is absent at {location}")
    count = count_text(path, text)
    return count, f"{count:5d} {path}"


def _required_range_values(path: str, text: str) -> dict[str, int]:
    """Return every required function's count, failing when one is absent."""
    values = {
        name: count_function(text, name) for name in FUNCTION_RANGES.get(path, ())
    }
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise SystemExit(f"required functions absent in {path}: {', '.join(missing)}")
    return {
        name: count for name, count in values.items() if count is not None
    }


def _optional_range_values(
    path: str, text: str, revision: str | None
) -> tuple[int, list[str]]:
    """Return the optional ranges' total and their absence report lines."""
    values = {
        name: count_function(text, name)
        for name in OPTIONAL_FUNCTION_RANGES.get(path, ())
    }
    count = sum(value for value in values.values() if value is not None)
    absent = [
        f"    - {path}:{name} ({_absence(revision)})"
        for name, value in values.items()
        if value is None
    ]
    return count, absent


def _range_entry(
    path: str, revision: str | None
) -> tuple[int, str, list[str]]:
    """Count one shared file's required and optional ranges."""
    text = read_source(path, revision)
    if text is None:
        location = revision or "the working tree"
        raise SystemExit(f"required source {path} is absent at {location}")
    required = _required_range_values(path, text)
    optional_count, absent = _optional_range_values(path, text, revision)
    count = sum(required.values()) + optional_count
    return count, f"{count:5d} {path} (ranges)", absent


def inventory(revision: str | None) -> tuple[int, list[str]]:
    """Return the total count and per-entry report for one revision."""
    total = 0
    report: list[str] = []
    for path in WHOLE_FILES:
        count, line = _whole_file_entry(path, revision, optional=False)
        total += count
        report.append(line)
    for path in OPTIONAL_WHOLE_FILES:
        count, line = _whole_file_entry(path, revision, optional=True)
        total += count
        report.append(line)
    for path in dict.fromkeys((*FUNCTION_RANGES, *OPTIONAL_FUNCTION_RANGES)):
        count, line, absent = _range_entry(path, revision)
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
    if args.revision is not None:
        require_revision(args.revision)
    total, report = inventory(args.revision)
    for line in report:
        print(line)
    print(f"TOTAL {total}")
    print(f"MANIFEST_SHA256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())