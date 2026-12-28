"""Render the consumer crate and its replayable documented cases.

This module turns the loaded documentation examples into a standalone Cargo
package with exact registry requirements. It writes no evidence of its own;
the registry assertion reads Cargo metadata after the shell driver builds the
package.

Behavioural coverage lives in
``scripts/release/tests/test_release_consumer.py``.
"""

import dataclasses
import pathlib
import re
import tomllib
import typing as typ

from release_consumer_crate_roots import external_crate_roots
from release_consumer_documents import (
    RUST_EXAMPLES,
    ConsumerError,
    Example,
    documented_example,
    load_examples,
)

#: Text-cluster cases whose corpus, command, and printed output are documented.
CLI_CASES: typ.Final[tuple[str, ...]] = ("readme-cli", "guide-cli-text")

#: The library crates the consumer links, each pinned exactly.
LIBRARY_CRATES: typ.Final[tuple[str, ...]] = (
    "chutoro-core",
    "chutoro-providers-dense",
    "chutoro-providers-text",
    "chutoro",
)

#: Every crate a release publishes; the CLI is installed, not linked.
PUBLISHED_CRATES: typ.Final[tuple[str, ...]] = (*LIBRARY_CRATES, "chutoro-cli")

#: Arrow crates the dense provider example names directly.
ARROW_VERSION: typ.Final[str] = "60.2.0"

#: The users' guide example ``guide-memory-limit`` names Rayon directly, to pass
#: the width of the pool that ``run`` executes on to the memory estimate.
RAYON_VERSION: typ.Final[str] = "1.10.0"

_TOOLCHAIN: typ.Final[re.Pattern[str]] = re.compile(r"[0-9]+\.[0-9]+(\.[0-9]+)?")


@dataclasses.dataclass(frozen=True, slots=True)
class ConsumerFloor:
    """Name the minimum compiler a consumer declares, and its Cargo resolver."""

    rust_version: str
    resolver: str


def declared_floor(repository_root: pathlib.Path) -> str:
    """Return the minimum Rust version the root manifest promises readers.

    Parameters
    ----------
    repository_root
        Checkout holding the workspace ``Cargo.toml``.

    Returns
    -------
    str
        The ``workspace.package.rust-version`` value, such as ``1.89.0``.

    Raises
    ------
    ConsumerError
        If the manifest is unreadable, or declares no well-formed version.
    """
    try:
        manifest = tomllib.loads(
            (repository_root / "Cargo.toml").read_text(encoding="utf-8")
        )
        floor = manifest["workspace"]["package"]["rust-version"]
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        message = f"Cargo.toml is not a readable manifest: {error}"
        raise ConsumerError(message) from error
    except (KeyError, TypeError) as error:
        message = "Cargo.toml declares no workspace.package.rust-version"
        raise ConsumerError(message) from error
    if not isinstance(floor, str) or _TOOLCHAIN.fullmatch(floor) is None:
        message = f"workspace.package.rust-version is malformed: {floor!r}"
        raise ConsumerError(message)
    return floor


def _requirement(name: str, version: str) -> str:
    """Pin one library crate, with the features the examples need of it."""
    # The users' guide imports `chutoro::dense`, which the facade offers only
    # with its `dense` feature.
    if name == "chutoro":
        return f'{name} = {{ version = "={version}", features = ["dense"] }}'
    return f'{name} = "={version}"'


def consumer_manifest(version: str, floor: ConsumerFloor | None = None) -> str:
    """Render the consumer manifest with exact registry requirements.

    Parameters
    ----------
    version
        The release version every library requirement pins exactly.
    floor
        The declared compiler floor and resolver, for a floor consumer. Without
        it the manifest leaves both to Cargo's defaults for the edition.

    Returns
    -------
    str
        A standalone consumer manifest with no path or patch entries.
    """
    requirements = "\n".join(
        _requirement(name, version) for name in LIBRARY_CRATES
    )
    rust_version = f'rust-version = "{floor.rust_version}"\n' if floor else ""
    resolver = f'resolver = "{floor.resolver}"\n' if floor else ""
    return (
        "[package]\n"
        'name = "chutoro-release-consumer"\n'
        'version = "0.0.0"\n'
        'edition = "2024"\n'
        f"{rust_version}"
        "publish = false\n"
        "\n"
        "[dependencies]\n"
        f"{requirements}\n"
        f'arrow-array = "{ARROW_VERSION}"\n'
        f'arrow-schema = "{ARROW_VERSION}"\n'
        f'rayon = "{RAYON_VERSION}"\n'
        "\n"
        "[workspace]\n"
        f"{resolver}"
    )


def _install_command(version: str) -> str:
    """Return the one install command both user-facing documents must show."""
    return f"cargo install chutoro-cli@{version}\n"


def _check_install_commands(examples: dict[str, Example], version: str) -> None:
    """Require the documented install commands to name the released CLI."""
    expected = _install_command(version)
    for identifier in ("readme-cli-install", "guide-cli-install"):
        body = documented_example(examples, identifier, "sh").body
        if body != expected:
            message = f"{identifier} should read {expected.strip()!r}"
            raise ConsumerError(message)


def _cli_words(command: str) -> tuple[str, ...]:
    """Split a documented CLI command into its arguments after the program."""
    words = command.split()
    if not words or words[0] != "chutoro-cli":
        message = f"expected a chutoro-cli command, found {command!r}"
        raise ConsumerError(message)
    return tuple(words[1:])


def _require_declared_crates(examples: dict[str, Example], manifest: str) -> None:
    """Refuse an example that names a crate the manifest does not declare."""
    declared = {
        name.replace("-", "_") for name in tomllib.loads(manifest)["dependencies"]
    }
    for identifier in RUST_EXAMPLES:
        body = documented_example(examples, identifier, "rust").body
        missing = sorted(external_crate_roots(body) - declared)
        if missing:
            message = (
                f"{identifier} names crates the consumer manifest does not "
                f"declare: {', '.join(missing)}"
            )
            raise ConsumerError(message)


def materialize(
    version: str,
    repository_root: pathlib.Path,
    destination: pathlib.Path,
    *,
    floor_resolver: str | None = None,
) -> None:
    """Write the consumer crate and its replayable CLI cases.

    Parameters
    ----------
    version
        The exact release version to pin.
    repository_root
        Checkout holding the documented examples.
    destination
        Empty directory that receives the consumer crate and CLI cases.
    floor_resolver
        When given, declare the repository's minimum Rust version in the
        consumer and select this Cargo resolver.

    Raises
    ------
    ConsumerError
        If a documented example the consumer relies on is missing or changed,
        names a crate the consumer does not declare, or a floor consumer is asked for and no floor is declared.
    """
    floor = (
        ConsumerFloor(declared_floor(repository_root), floor_resolver)
        if floor_resolver
        else None
    )
    examples = load_examples(repository_root)
    _check_install_commands(examples, version)
    manifest = consumer_manifest(version, floor)
    _require_declared_crates(examples, manifest)
    (destination / "src" / "bin").mkdir(parents=True, exist_ok=True)
    (destination / "Cargo.toml").write_text(manifest, encoding="utf-8")
    (destination / "bins.txt").write_text(
        "".join(f"{identifier}\n" for identifier in RUST_EXAMPLES), encoding="utf-8"
    )
    for identifier in RUST_EXAMPLES:
        example = documented_example(examples, identifier, "rust")
        (destination / "src" / "bin" / f"{identifier}.rs").write_text(
            example.body, encoding="utf-8"
        )
    for prefix in CLI_CASES:
        _write_cli_case(examples, prefix, destination / "cli" / prefix)


def _write_cli_case(
    examples: dict[str, Example], prefix: str, destination: pathlib.Path
) -> None:
    """Write one documented text-cluster case as replayable files."""
    corpus = documented_example(examples, f"{prefix}-corpus", "text")
    command = documented_example(examples, f"{prefix}-run", "sh")
    printed = documented_example(examples, f"{prefix}-output", "text")
    words = _cli_words(command.body.strip())
    if not words:
        message = f"{prefix}-run names no input file"
        raise ConsumerError(message)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "corpus.txt").write_text(corpus.body, encoding="utf-8")
    (destination / "arguments.txt").write_text(
        "".join(f"{word}\n" for word in words), encoding="utf-8"
    )
    (destination / "expected.txt").write_text(printed.body, encoding="utf-8")
    (destination / "file.txt").write_text(f"{words[-1]}\n", encoding="utf-8")


