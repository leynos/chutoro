"""List directories for the sweeps that walk this repository's tree.

A sweep queues a directory and lists it later, while other test workers are
free to remove it. This module holds what every such sweep must agree on: the
directories none of them enters, and a listing that survives the removal.

Re-use policy: any contract reader that walks a directory tree recursively
takes its ignored set and its listing from here. Each walker keeps its own
rules for symlinks and pruning, because those differ with what it looks for.
"""

from __future__ import annotations

from pathlib import Path

#: Directories no sweep enters. They hold build output, caches, or another
#: repository's checkout rather than this workspace's sources. Hypothesis's
#: example database, `.hypothesis`, is written concurrently by other test
#: workers and is never source.
IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".hypothesis",
        ".uv-cache",
        ".uv-tools",
        ".verus",
        "node_modules",
        "target",
    }
)


def listed(directory: Path) -> list[Path]:
    """Return the sorted entries of `directory`, or none if it has gone.

    A directory that disappeared, or was replaced by a file, after being queued
    holds nothing to read. Every other failure still raises, so that a sweep
    cannot silently report less than the tree holds.

    Examples
    --------
    >>> listed(Path("no-such-directory"))
    []
    """
    try:
        return sorted(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []
