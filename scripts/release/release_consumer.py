"""Exercise a published release the way its documentation tells a reader to.

The user-facing Markdown is the source of truth. This module loads the fences
marked ``tested-example`` from the README and users' guide, writes a throwaway
consumer crate outside the checkout with exact registry requirements, and
checks the metadata Cargo resolved. The shell driver, ``consumer-smoke.sh``,
builds and runs each selected example, installs the exact CLI from crates.io,
and replays the documented text-cluster commands against the installed binary.

Nothing here reads the workspace: a path dependency, a patch, or a local
override would make the evidence describe the checkout rather than the
registry.

Behavioural coverage lives in
``scripts/release/tests/test_release_consumer.py``.
"""

import argparse
import dataclasses
import json
import pathlib
import sys
import typing as typ

#: Documents whose fenced examples are released as user-facing contracts.
DOCUMENTS: typ.Final[tuple[str, ...]] = ("README.md", "docs/users-guide.md")

#: Every complete ``fn main`` example in the README and users' guide. Each
#: one asserts its own documented outcome.
RUST_EXAMPLES: typ.Final[tuple[str, ...]] = (
    "readme-library-usage",
    "guide-first-run",
    "guide-min-cluster-size",
    "guide-text-provider",
    "guide-dense-provider",
    "guide-distance-batch",
    "guide-quality-score",
    "guide-error-codes",
    "guide-memory-limit",
    "guide-session",
    "guide-cpu-hnsw",
    "guide-mst-hierarchy",
    "guide-distance-helpers",
    "guide-core-distance",
)

#: Text-cluster cases whose corpus, command, and printed output are documented.
CLI_CASES: typ.Final[tuple[str, ...]] = ("readme-cli", "guide-cli-text")

#: The library crates the consumer links, each pinned exactly.
LIBRARY_CRATES: typ.Final[tuple[str, ...]] = (
    "chutoro-core",
    "chutoro-providers-dense",
    "chutoro-providers-text",
)

#: Every crate a release publishes; the CLI is installed, not linked.
PUBLISHED_CRATES: typ.Final[tuple[str, ...]] = (*LIBRARY_CRATES, "chutoro-cli")

#: Arrow crates the dense provider example names directly.
ARROW_VERSION: typ.Final[str] = "60.2.0"

_MARKER_PREFIX = "<!-- tested-example:"
_MARKER_SUFFIX = "-->"


class ConsumerError(ValueError):
    """Report a consumer that cannot be built, or evidence that is not clean."""


@dataclasses.dataclass(frozen=True, slots=True)
class Example:
    """One marked fenced example from a user-facing document."""

    id: str
    source: str
    language: str
    body: str


def _fence(line: str) -> tuple[str, int, str] | None:
    """Return a fence's delimiter, run length, and info string."""
    if not line or line[0] not in "`~":
        return None
    delimiter = line[0]
    info = line.lstrip(delimiter)
    run = len(line) - len(info)
    return (delimiter, run, info.strip()) if run >= 3 else None


def _marker(line: str) -> str | None:
    """Return a marker's identifier, or ``None`` for another line."""
    if not line.startswith(_MARKER_PREFIX):
        return None
    if not line.endswith(_MARKER_SUFFIX):
        message = f"malformed tested-example marker: {line}"
        raise ConsumerError(message)
    return line[len(_MARKER_PREFIX) : -len(_MARKER_SUFFIX)].strip()


def parse_document(source: str, contents: str) -> tuple[Example, ...]:
    """Load every marked fence in one document.

    Raises
    ------
    ConsumerError
        If a marker is malformed or empty, a fence is unmarked or
        unterminated, or an identifier repeats.
    """
    lines = contents.splitlines()
    examples: list[Example] = []
    seen: set[str] = set()
    index = 0
    while index < len(lines):
        identifier = _marker(lines[index])
        if identifier is None:
            index = _plain_line(source, lines, index)
            continue
        _require_new_identifier(source, identifier, seen, index)
        seen.add(identifier)
        example, index = _read_example(source, identifier, lines, index + 1)
        examples.append(example)
    return tuple(examples)


def _plain_line(source: str, lines: list[str], index: int) -> int:
    """Return the next line after one ordinary line, refusing an unmarked fence."""
    if _fence(lines[index]) is not None:
        message = f"{source}:{index + 1} fence is missing a tested-example marker"
        raise ConsumerError(message)
    return index + 1


def _require_new_identifier(
    source: str, identifier: str, seen: set[str], index: int
) -> None:
    """Refuse an empty or repeated marker identifier."""
    if not identifier:
        message = f"{source}:{index + 1} tested-example identifier is empty"
        raise ConsumerError(message)
    if identifier in seen:
        message = f"{source}:{index + 1} duplicate tested-example {identifier!r}"
        raise ConsumerError(message)


@dataclasses.dataclass(frozen=True, slots=True)
class Fence:
    """Name a marked fence's document and opening."""

    source: str
    identifier: str
    opening: tuple[str, int, str]


def _read_example(
    source: str, identifier: str, lines: list[str], index: int
) -> tuple[Example, int]:
    """Read the fence a marker announces, returning it and the next line."""
    index = _next_content(source, identifier, lines, index)
    opening = _opening(source, identifier, lines, index)
    fence = Fence(source, identifier, opening)
    return _collect_fence(lines, index + 1, fence)


def _next_content(source: str, identifier: str, lines: list[str], index: int) -> int:
    """Skip blank lines after a marker and return the fence's line."""
    while index < len(lines) and not lines[index]:
        index += 1
    if index == len(lines):
        message = f"{source} marker {identifier!r} has no fence"
        raise ConsumerError(message)
    return index


def _opening(
    source: str, identifier: str, lines: list[str], index: int
) -> tuple[str, int, str]:
    """Return the fence opening at ``index``, requiring a language."""
    opening = _fence(lines[index])
    if opening is None or not opening[2]:
        message = f"{source}:{index + 1} expected a language after marker {identifier!r}"
        raise ConsumerError(message)
    return opening


def _collect_fence(
    lines: list[str], index: int, fence: Fence
) -> tuple[Example, int]:
    """Collect the body up to the matching closing fence."""
    delimiter, run, language = fence.opening
    body: list[str] = []
    while index < len(lines):
        closing = lines[index].rstrip()
        if len(closing) >= run and set(closing) == {delimiter}:
            rendered = "\n".join(body) + "\n"
            return Example(fence.identifier, fence.source, language, rendered), index + 1
        body.append(lines[index])
        index += 1
    message = f"{fence.source} fence for {fence.identifier!r} is not terminated"
    raise ConsumerError(message)


def _document_examples(
    repository_root: pathlib.Path, document: str
) -> tuple[Example, ...]:
    """Read one document and parse its marked fences."""
    try:
        contents = (repository_root / document).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        message = f"{document} is not a readable document: {error}"
        raise ConsumerError(message) from error
    return parse_document(document, contents)


def _merge_examples(
    examples: dict[str, Example], document: tuple[Example, ...]
) -> None:
    """Add one document's examples, refusing an identifier used elsewhere."""
    for example in document:
        if example.id in examples:
            message = f"duplicate tested-example {example.id!r}"
            raise ConsumerError(message)
        examples[example.id] = example


def load_examples(repository_root: pathlib.Path) -> dict[str, Example]:
    """Load every marked example from the user-facing documents.

    Parameters
    ----------
    repository_root
        Checkout holding the README and users' guide.

    Returns
    -------
    dict[str, Example]
        Every example, keyed by its stable identifier.

    Raises
    ------
    ConsumerError
        If a document cannot be read, or an identifier repeats across them.
    """
    examples: dict[str, Example] = {}
    for document in DOCUMENTS:
        _merge_examples(examples, _document_examples(repository_root, document))
    return examples


def _example(examples: dict[str, Example], identifier: str, language: str) -> Example:
    """Return one selected example, refusing a missing or wrong-language fence."""
    try:
        example = examples[identifier]
    except KeyError as error:
        message = f"the documentation has no example {identifier!r}"
        raise ConsumerError(message) from error
    if example.language != language:
        message = f"{identifier} should be a {language} fence"
        raise ConsumerError(message)
    return example


def consumer_manifest(version: str) -> str:
    """Render the consumer manifest with exact registry requirements.

    Parameters
    ----------
    version
        The release version every library requirement pins exactly.

    Returns
    -------
    str
        A standalone consumer manifest with no path or patch entries.
    """
    requirements = "\n".join(
        f'{name} = "={version}"' for name in LIBRARY_CRATES
    )
    return (
        "[package]\n"
        'name = "chutoro-release-consumer"\n'
        'version = "0.0.0"\n'
        'edition = "2024"\n'
        "publish = false\n"
        "\n"
        "[dependencies]\n"
        f"{requirements}\n"
        f'arrow-array = "{ARROW_VERSION}"\n'
        f'arrow-schema = "{ARROW_VERSION}"\n'
        "\n"
        "[workspace]\n"
    )


def _install_command(version: str) -> str:
    """Return the one install command both user-facing documents must show."""
    return f"cargo install chutoro-cli@{version}\n"


def _check_install_commands(examples: dict[str, Example], version: str) -> None:
    """Require the documented install commands to name the released CLI."""
    expected = _install_command(version)
    for identifier in ("readme-cli-install", "guide-cli-install"):
        body = _example(examples, identifier, "sh").body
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


def materialize(
    version: str, repository_root: pathlib.Path, destination: pathlib.Path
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

    Raises
    ------
    ConsumerError
        If a documented example the consumer relies on is missing or changed.
    """
    examples = load_examples(repository_root)
    _check_install_commands(examples, version)
    (destination / "src" / "bin").mkdir(parents=True, exist_ok=True)
    (destination / "Cargo.toml").write_text(consumer_manifest(version), encoding="utf-8")
    (destination / "bins.txt").write_text(
        "".join(f"{identifier}\n" for identifier in RUST_EXAMPLES), encoding="utf-8"
    )
    for identifier in RUST_EXAMPLES:
        example = _example(examples, identifier, "rust")
        (destination / "src" / "bin" / f"{identifier}.rs").write_text(
            example.body, encoding="utf-8"
        )
    for prefix in CLI_CASES:
        _write_cli_case(examples, prefix, destination / "cli" / prefix)


def _write_cli_case(
    examples: dict[str, Example], prefix: str, destination: pathlib.Path
) -> None:
    """Write one documented text-cluster case as replayable files."""
    corpus = _example(examples, f"{prefix}-corpus", "text")
    command = _example(examples, f"{prefix}-run", "sh")
    printed = _example(examples, f"{prefix}-output", "text")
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
                arguments.version, arguments.repository_root, arguments.destination
            )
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