"""Assert a published release's registry metadata and expose the helper CLI.

The shell driver builds the consumer this module's sibling materializes, then
passes Cargo's metadata here. Each linked library, the facade included, must
resolve exactly once from crates.io; the CLI is installed separately at the
same exact version. The public names are re-exported so existing callers keep working.

Behavioural coverage lives in
``scripts/release/tests/test_release_consumer.py``.
"""

import argparse
import json
import pathlib
import sys
import typing as typ

from release_consumer_crate import (
    ARROW_VERSION,
    CLI_CASES,
    LIBRARY_CRATES,
    PUBLISHED_CRATES,
    ConsumerFloor,
    consumer_manifest,
    declared_floor,
    materialize,
)
from release_consumer_crate_roots import external_crate_roots
from release_consumer_documents import (
    DOCUMENTS,
    RUST_EXAMPLES,
    ConsumerError,
    Example,
    documented_example,
    load_examples,
    parse_document,
)

__all__ = [
    "ARROW_VERSION",
    "CLI_CASES",
    "DOCUMENTS",
    "LIBRARY_CRATES",
    "PUBLISHED_CRATES",
    "RUST_EXAMPLES",
    "ConsumerError",
    "ConsumerFloor",
    "Example",
    "assert_registry",
    "consumer_manifest",
    "declared_floor",
    "documented_example",
    "external_crate_roots",
    "load_examples",
    "main",
    "materialize",
    "parse_document",
]

def _packages(metadata: dict[str, typ.Any]) -> list[dict[str, typ.Any]]:
    """Return the resolved packages from Cargo metadata.

    Parameters
    ----------
    metadata
        The decoded ``cargo metadata --format-version 1`` document.

    Returns
    -------
    list[dict[str, typ.Any]]
        Every package entry that is an object.

    Raises
    ------
    ConsumerError
        If the document has no ``packages`` list.
    """
    match metadata:
        case {"packages": list(packages)}:
            return [package for package in packages if isinstance(package, dict)]
        case _:
            message = "cargo metadata carried no packages"
            raise ConsumerError(message)


def _require_manifest_clean(manifest: str) -> None:
    """Refuse a consumer manifest that redirects a requirement locally."""
    for forbidden in ("path =", "[patch", "[replace"):
        if forbidden in manifest:
            message = f"the consumer manifest contains {forbidden!r}"
            raise ConsumerError(message)


def _only_package(
    packages: list[dict[str, typ.Any]], name: str
) -> dict[str, typ.Any]:
    """Return the single resolved package with ``name``."""
    matches = [package for package in packages if package.get("name") == name]
    if len(matches) != 1:
        message = f"expected one {name}, found {len(matches)}"
        raise ConsumerError(message)
    return matches[0]


def _require_version(
    package: dict[str, typ.Any], name: str, version: str
) -> None:
    """Require a resolved package to carry the release version."""
    if package.get("version") != version:
        message = f"{name} resolved as {package.get('version')}, not {version}"
        raise ConsumerError(message)


def _is_crates_io(source: object) -> typ.TypeIs[str]:
    """Return whether ``source`` names the crates.io registry."""
    match source:
        case str(text) if text.startswith("registry+") and "crates.io" in text:
            return True
        case _:
            return False


def _evidence(
    version: str, packages: list[dict[str, typ.Any]], name: str
) -> str:
    """Require one crate's resolution and render its evidence line."""
    package = _only_package(packages, name)
    _require_version(package, name, version)
    source = package.get("source")
    if not _is_crates_io(source):
        message = f"{name} did not resolve from crates.io: {source!r}"
        raise ConsumerError(message)
    return f"{name} {version} from {source}"


def assert_registry(
    version: str, metadata: dict[str, typ.Any], manifest: str
) -> list[str]:
    """Require every linked library to resolve from crates.io at one version.

    Parameters
    ----------
    version
        The exact release version each crate must carry.
    metadata
        The decoded Cargo metadata for the consumer.
    manifest
        The consumer manifest text, checked for local overrides.

    Returns
    -------
    list[str]
        One evidence line per crate.

    Raises
    ------
    ConsumerError
        If a crate is missing, repeated, at another version, or from a path.
    """
    _require_manifest_clean(manifest)
    packages = _packages(metadata)
    return [_evidence(version, packages, name) for name in LIBRARY_CRATES]


def _parser() -> argparse.ArgumentParser:
    """Build the helper's parser."""
    parser = argparse.ArgumentParser(prog="release_consumer")
    commands = parser.add_subparsers(dest="command", required=True)
    materialize_parser = commands.add_parser("materialize")
    materialize_parser.add_argument("--version", required=True)
    materialize_parser.add_argument("--repository-root", required=True, type=pathlib.Path)
    materialize_parser.add_argument("--destination", required=True, type=pathlib.Path)
    materialize_parser.add_argument("--floor-resolver", choices=("2", "3"))
    commands.add_parser("libraries")
    floor_parser = commands.add_parser("floor")
    floor_parser.add_argument("--repository-root", required=True, type=pathlib.Path)
    assert_parser = commands.add_parser("assert-registry")
    assert_parser.add_argument("--version", required=True)
    assert_parser.add_argument("--metadata", required=True, type=pathlib.Path)
    assert_parser.add_argument("--manifest", required=True, type=pathlib.Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one consumer helper command."""
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "materialize":
            materialize(
                arguments.version,
                arguments.repository_root,
                arguments.destination,
                floor_resolver=arguments.floor_resolver,
            )
        elif arguments.command == "libraries":
            print("\n".join(LIBRARY_CRATES))
        elif arguments.command == "floor":
            print(declared_floor(arguments.repository_root))
        else:
            metadata = json.loads(arguments.metadata.read_text(encoding="utf-8"))
            manifest = arguments.manifest.read_text(encoding="utf-8")
            for line in assert_registry(arguments.version, metadata, manifest):
                print(f"registry-consumer: {line}")
    except (ConsumerError, OSError, UnicodeError, json.JSONDecodeError) as error:
        print(f"consumer-smoke: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())