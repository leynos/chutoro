#!/usr/bin/env python3
"""Extract one telemetry artefact within fixed bounds.

``gh run download`` writes every archive entry before the Rust reader sees the
files, so a hostile artefact named like a lane artefact could exhaust the
collector's disk. This extractor inspects the archive first and refuses one
that exceeds the entry count, the expanded size, or a safe path. The actual
decompressed byte count is checked as entries are written as well, so a
declared size cannot be trusted.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import BinaryIO

#: Largest number of entries one artefact may carry.
MAX_ENTRIES = 64

#: Largest expanded size one artefact may carry.
MAX_EXPANDED_BYTES = 32 * 1024 * 1024

#: File type bits identifying a symbolic link in a ZIP external attribute.
SYMLINK_MODE = 0o120000

#: One decompression chunk.
CHUNK_BYTES = 64 * 1024


def _is_safe(entry: zipfile.ZipInfo) -> bool:
    """Return whether an entry may be written under the destination."""
    name = entry.filename
    if not name or name.startswith("/"):
        return False
    if Path(name).is_absolute():
        return False
    if ".." in Path(name).parts:
        return False
    return entry.external_attr >> 16 & 0o170000 != SYMLINK_MODE


def _validate(bundle: zipfile.ZipFile) -> bool:
    """Return whether every entry is safe and the declared bounds hold."""
    entries = bundle.infolist()
    if len(entries) > MAX_ENTRIES:
        return False
    total = 0
    for entry in entries:
        if not _is_safe(entry):
            return False
        if entry.is_dir():
            continue
        total += entry.file_size
        if total > MAX_EXPANDED_BYTES:
            return False
    return True


def _prepare_target(entry: zipfile.ZipInfo, destination: Path) -> Path | None:
    """Create the entry's parent, or its directory, and return the file path."""
    target = destination / entry.filename
    if entry.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _copy(source: BinaryIO, sink: BinaryIO, remaining: int) -> int:
    """Copy one stream, returning the remaining expanded-size budget."""
    while chunk := source.read(CHUNK_BYTES):
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("expanded size bound exceeded")
        sink.write(chunk)
    return remaining


def _extract(bundle: zipfile.ZipFile, destination: Path) -> None:
    """Write every entry, enforcing the expanded bound on actual bytes."""
    remaining = MAX_EXPANDED_BYTES
    for entry in bundle.infolist():
        target = _prepare_target(entry, destination)
        if target is None:
            continue
        with bundle.open(entry) as source, target.open("wb") as sink:
            remaining = _copy(source, sink, remaining)


def main() -> int:
    """Extract the archive, or return one when it is rejected."""
    if len(sys.argv) != 3:
        print("usage: ci-telemetry-extract.py ARCHIVE DESTINATION", file=sys.stderr)
        return 2
    archive = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    try:
        with zipfile.ZipFile(archive) as bundle:
            if not _validate(bundle):
                print(
                    "ci-telemetry-extract: archive exceeds its bounds",
                    file=sys.stderr,
                )
                return 1
            # A valid ZIP with no entries must still leave an existing
            # destination: the collector measures the directory after a
            # successful extraction, and a missing path aborts the run.
            destination.mkdir(parents=True, exist_ok=True)
            _extract(bundle, destination)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"ci-telemetry-extract: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())