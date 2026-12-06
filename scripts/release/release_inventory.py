"""Check a release candidate's packaged archives against its allowlist.

:mod:`release_workspace_manifests` owns the workspace side: the publish order,
the members, the versions, and the dependency requirements. This module owns
the packaged side. It requires ``target/package`` to hold exactly the archives
the candidate names for its version, ignoring a stale build of another
version, and it opens each packaged ``Cargo.toml``, where Cargo has
resolved workspace inheritance and removed path dependencies, to refuse a
dependency on a private crate, a sibling at another version, an unresolved
path, or a missing build input.

The checks run twice: when the candidate is recorded on the packaging runner,
and again in the publishing job before the credential exists. A package built
from a different tree, or a manifest that gained an unpublished dependency,
therefore stops the release before an upload that cannot be undone.

Behavioural coverage lives in
``scripts/release/tests/test_release_inventory.py``.
"""

import collections.abc as cabc
import dataclasses
import pathlib
import tarfile
import tomllib
import typing as typ
import zlib

from release_workspace_manifests import (
    InventoryError,
    Member,
    as_table,
    dependency_name,
    members_by_name,
    requirement_names_version,
    validate_workspace,
)
from workspace_candidate import Candidate, CrateArchive

#: Build inputs a packaged crate must carry, by crate. The core build script
#: reads the users' guide's worked example from inside its own package, so an
#: archive without it fails to compile for a reader.
REQUIRED_ARCHIVE_MEMBERS: typ.Final[dict[str, tuple[str, ...]]] = {
    "chutoro-core": ("docs/session-refresh-example.md",),
}

#: Dependency tables in a normalized manifest.
_DEPENDENCY_TABLES: typ.Final[tuple[str, ...]] = (
    "dependencies",
    "build-dependencies",
    "dev-dependencies",
)


def packaged_manifest(archive: pathlib.Path) -> dict[str, typ.Any]:
    """Read the normalized manifest inside a ``.crate`` archive.

    Raises
    ------
    InventoryError
        If the archive is unreadable or carries no readable ``Cargo.toml``.
    """
    stem = archive.stem
    member = f"{stem}/Cargo.toml"
    try:
        with tarfile.open(archive, "r:gz") as package:
            contents = package.extractfile(member)
            if contents is None:
                message = f"{archive.name} carries no {member}"
                raise InventoryError(message)
            return tomllib.loads(contents.read().decode("utf-8"))
    except (
        OSError,
        tarfile.TarError,
        KeyError,
        EOFError,
        UnicodeError,
        zlib.error,
        tomllib.TOMLDecodeError,
    ) as error:
        message = f"{archive.name} carries no readable manifest: {error}"
        raise InventoryError(message) from error


def _archive_members(archive: pathlib.Path) -> frozenset[str]:
    """Return the file names inside one archive."""
    try:
        with tarfile.open(archive, "r:gz") as package:
            return frozenset(member.name for member in package.getmembers())
    except (OSError, tarfile.TarError, EOFError, zlib.error) as error:
        message = f"{archive.name} is not a readable package archive: {error}"
        raise InventoryError(message) from error


def validate_archives(
    candidate: Candidate,
    package_directory: pathlib.Path,
    members: cabc.Mapping[str, Member] | None = None,
) -> None:
    """Require the packaged archives to be exactly the recorded candidate.

    Raises
    ------
    InventoryError
        If an expected archive is missing, an archive for this release version
        is unexpected, or a packaged manifest names a private crate, another
        version, an unresolved path, or omits a build input.
    """
    expected = {crate.filename for crate in candidate.crates}
    _require_inventory(candidate, package_directory, expected)
    for crate in candidate.crates:
        _validate_archive(crate, package_directory / crate.filename, members or {})


def _require_inventory(
    candidate: Candidate,
    package_directory: pathlib.Path,
    expected: set[str],
) -> None:
    """Require the directory to hold this version's archives and no more."""
    on_disk = {path.name for path in package_directory.glob("*.crate")}
    missing = sorted(expected - on_disk)
    if missing:
        message = f"packaged archives are missing: {missing}"
        raise InventoryError(message)
    at_version = {
        name for name in on_disk if name.endswith(f"-{candidate.version}.crate")
    }
    unexpected = sorted(at_version - expected)
    if unexpected:
        message = f"unexpected archives for {candidate.version}: {unexpected}"
        raise InventoryError(message)


def _validate_archive(
    crate: CrateArchive,
    archive: pathlib.Path,
    members: cabc.Mapping[str, Member],
) -> None:
    """Inspect one archive's manifest and required build inputs."""
    manifest = packaged_manifest(archive)
    package = as_table(manifest.get("package"), f"{crate.filename} package")
    name, version = package.get("name"), package.get("version")
    if (name, version) != (crate.name, crate.version):
        message = (
            f"{crate.filename} names {name} {version}, "
            f"not {crate.name} {crate.version}"
        )
        raise InventoryError(message)
    if not (package.get("license") or package.get("license-file")):
        message = f"{crate.filename} declares no licence"
        raise InventoryError(message)
    if not package.get("description"):
        message = f"{crate.filename} declares no description"
        raise InventoryError(message)
    contents = _archive_members(archive)
    _validate_readme(crate, package, contents)
    _validate_manifest_dependencies(crate, manifest, members)
    _validate_build_inputs(crate, contents)


def _validate_readme(
    crate: CrateArchive, package: dict[str, typ.Any], contents: frozenset[str]
) -> None:
    """Require a declared README to be inside the archive.

    ``readme = false`` means Cargo found no README to declare, so the archive
    is not required to carry one; a declared path must be shipped.
    """
    readme = package.get("readme")
    if not isinstance(readme, str):
        return
    member = f"{crate.name}-{crate.version}/{readme}"
    if member not in contents:
        message = f"{crate.filename} declares readme {readme!r} but does not ship it"
        raise InventoryError(message)


@dataclasses.dataclass(frozen=True, slots=True)
class WorkspaceDependencies:
    """Split the workspace's members into private and published names."""

    private: frozenset[str]
    published: frozenset[str]


def _workspace_dependencies(
    members: cabc.Mapping[str, Member],
) -> WorkspaceDependencies:
    """Index the members by whether a reader can depend on them."""
    return WorkspaceDependencies(
        private=frozenset(
            name for name, member in members.items() if not member.publishable
        ),
        published=frozenset(
            name for name, member in members.items() if member.publishable
        ),
    )


def _validate_manifest_dependencies(
    crate: CrateArchive,
    manifest: dict[str, typ.Any],
    members: cabc.Mapping[str, Member],
) -> None:
    """Refuse a packaged dependency on a private crate or another version."""
    workspace = _workspace_dependencies(members)
    for kind, table_name in _packaged_dependency_tables(manifest):
        for declared, declaration in table_name.items():
            dependency = PackagedDependency(
                dependency_name(declared, declaration),
                declaration,
                f"{crate.filename} {kind} {declared}",
            )
            _validate_packaged_dependency(crate, dependency, workspace)


def _packaged_dependency_tables(
    manifest: dict[str, typ.Any],
) -> typ.Iterator[tuple[str, dict[str, typ.Any]]]:
    """Yield each dependency table in a normalized manifest."""
    yield from _direct_dependency_tables(manifest)
    yield from _target_dependency_tables(manifest)


def _direct_dependency_tables(
    manifest: dict[str, typ.Any],
) -> typ.Iterator[tuple[str, dict[str, typ.Any]]]:
    """Yield the manifest's own dependency tables."""
    for kind in _DEPENDENCY_TABLES:
        table = manifest.get(kind, {})
        if table:
            yield kind, as_table(table, kind)


def _target_dependency_tables(
    manifest: dict[str, typ.Any],
) -> typ.Iterator[tuple[str, dict[str, typ.Any]]]:
    """Yield the dependency tables declared under a target."""
    targets = as_table(manifest.get("target", {}), "target")
    for target, settings in targets.items():
        target_table = as_table(settings, f"target {target}")
        for kind in _DEPENDENCY_TABLES:
            table = target_table.get(kind, {})
            if table:
                yield f"target {target} {kind}", as_table(table, kind)


@dataclasses.dataclass(frozen=True, slots=True)
class PackagedDependency:
    """Name one declared dependency, its declaration, and its context."""

    name: str
    declaration: object
    label: str


def _validate_packaged_dependency(
    crate: CrateArchive,
    dependency: PackagedDependency,
    workspace: WorkspaceDependencies,
) -> None:
    """Refuse one packaged dependency that a reader could not resolve."""
    if dependency.name in workspace.private:
        message = f"{dependency.label} requires the private crate {dependency.name}"
        raise InventoryError(message)
    _require_no_path(dependency)
    if dependency.name in workspace.published:
        _validate_published_dependency(crate, dependency)


def _require_no_path(dependency: PackagedDependency) -> None:
    """Refuse any packaged dependency that still names a local path."""
    if isinstance(dependency.declaration, dict) and "path" in dependency.declaration:
        message = f"{dependency.label} keeps an unresolved path"
        raise InventoryError(message)


def _validate_published_dependency(
    crate: CrateArchive, dependency: PackagedDependency
) -> None:
    """Require a published sibling to keep a resolved, matching requirement."""
    detail = _normalized_dependency(dependency)
    _require_dependency_version(crate, dependency, detail)


def _normalized_dependency(dependency: PackagedDependency) -> dict[str, typ.Any]:
    """Require a normalized dependency table, with no path left behind."""
    if not isinstance(dependency.declaration, dict):
        message = f"{dependency.label} has no normalized version"
        raise InventoryError(message)
    if "path" in dependency.declaration:
        message = f"{dependency.label} keeps an unresolved path"
        raise InventoryError(message)
    return dependency.declaration


def _require_dependency_version(
    crate: CrateArchive,
    dependency: PackagedDependency,
    detail: dict[str, typ.Any],
) -> None:
    """Require the sibling requirement to name the release version."""
    version = detail.get("version")
    if not isinstance(version, str) or not requirement_names_version(
        version, crate.version
    ):
        message = f"{dependency.label} requires {version!r}, not version {crate.version}"
        raise InventoryError(message)


def _validate_build_inputs(crate: CrateArchive, contents: frozenset[str]) -> None:
    """Require the build inputs a packaged crate's build script reads."""
    for required in REQUIRED_ARCHIVE_MEMBERS.get(crate.name, ()):
        member = f"{crate.name}-{crate.version}/{required}"
        if member not in contents:
            message = f"{crate.filename} does not ship the build input {required}"
            raise InventoryError(message)


def validate_candidate(
    candidate: Candidate,
    workspace_root: pathlib.Path,
    package_directory: pathlib.Path,
) -> None:
    """Require a candidate to match both its workspace and its archives."""
    validate_workspace(candidate, workspace_root)
    validate_archives(candidate, package_directory, members_by_name(workspace_root))


__all__ = ["packaged_manifest", "validate_archives", "validate_candidate"]
