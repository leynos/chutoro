"""Check a release candidate against the workspace and its packaged archives.

``lading.toml`` names the crates a release publishes, in publish order. That
list is the one allowlist: this module proves it matches the workspace's
publishable members, that every internal dependency appears earlier in the
order, and that the archives Cargo packaged are exactly the files those names
expect. It then reads each packaged manifest, where Cargo has resolved
workspace inheritance and removed path dependencies, to refuse a dependency on
a private crate, a dependency on another version, or a missing build input.

The checks run twice: when the candidate is recorded on the packaging runner,
and again in the publishing job before the credential exists. A package built
from a different tree, or a manifest that gained an unpublished dependency,
therefore stops the release before an upload cannot be undone.

Behavioural coverage lives in ``scripts/release/tests/test_release_inventory.py``.
"""

import dataclasses
import pathlib
import tarfile
import tomllib
import typing as typ

import workspace_candidate
from workspace_candidate import Candidate, CandidateError, CrateArchive

if typ.TYPE_CHECKING:
    import collections.abc as cabc

#: Build inputs a packaged crate must carry, by crate. The core build script
#: reads the users' guide's worked example from inside its own package, so an
#: archive without it fails to compile for a reader.
REQUIRED_ARCHIVE_MEMBERS: typ.Final[dict[str, tuple[str, ...]]] = {
    "chutoro-core": ("docs/session-refresh-example.md",),
}

#: Dependency tables in a normalized manifest that name publishable edges.
_DEPENDENCY_TABLES: typ.Final[tuple[str, ...]] = (
    "dependencies",
    "build-dependencies",
    "dev-dependencies",
)


class InventoryError(CandidateError):
    """Report a candidate the workspace or its archives do not support."""


@dataclasses.dataclass(frozen=True, slots=True)
class Dependency:
    """Name one declared dependency and the requirement written for it."""

    name: str
    version: str | None
    kind: str


@dataclasses.dataclass(frozen=True, slots=True)
class Member:
    """Describe one workspace member as its own manifest declares it."""

    name: str
    version: str
    publishable: bool
    dependencies: tuple[Dependency, ...]


def _parse_manifest(path: pathlib.Path) -> dict[str, typ.Any]:
    """Parse one TOML manifest.

    Raises
    ------
    InventoryError
        If the file is unreadable, not UTF-8, or not valid TOML.
    """
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        message = f"{path} is not a readable TOML manifest: {error}"
        raise InventoryError(message) from error


def _table(value: object, label: str) -> dict[str, typ.Any]:
    """Return ``value`` as a table, refusing anything else."""
    if isinstance(value, dict):
        return value
    message = f"{label} must be a table"
    raise InventoryError(message)


def _workspace_version(root: dict[str, typ.Any], label: str) -> str:
    """Read ``workspace.package.version`` from the root manifest."""
    workspace = _table(root.get("workspace"), "workspace")
    package = _table(workspace.get("package"), "workspace.package")
    version = package.get("version")
    if isinstance(version, str):
        return version
    message = f"{label} declares no workspace.package.version"
    raise InventoryError(message)


def _member_paths(root: dict[str, typ.Any]) -> tuple[str, ...]:
    """Return the literal member paths, refusing patterns this check cannot resolve."""
    workspace = _table(root.get("workspace"), "workspace")
    members = workspace.get("members")
    if not isinstance(members, list) or not all(
        isinstance(path, str) for path in members
    ):
        message = "Cargo.toml must declare workspace.members as a list of paths"
        raise InventoryError(message)
    for path in members:
        if any(character in path for character in "*?[]"):
            message = f"workspace member pattern {path!r} cannot be checked"
            raise InventoryError(message)
    return tuple(members)


def _package_version(package: dict[str, typ.Any], root: str, label: str) -> str:
    """Resolve an inherited or literal package version."""
    version = package.get("version")
    if isinstance(version, str):
        return version
    if isinstance(version, dict) and version.get("workspace") is True:
        return root
    message = f"{label} declares no package.version"
    raise InventoryError(message)


def _is_publishable(package: dict[str, typ.Any], label: str) -> bool:
    """Interpret the manifest's publish setting."""
    publish = package.get("publish")
    if publish is None or publish is True:
        return True
    if publish is False:
        return False
    if isinstance(publish, list):
        return bool(publish)
    message = f"{label} declares an unsupported publish setting"
    raise InventoryError(message)


def _dependency_version(
    name: str,
    declaration: object,
    workspace_dependencies: dict[str, typ.Any],
    label: str,
) -> str | None:
    """Resolve one dependency's version requirement, or ``None`` when it has none."""
    if isinstance(declaration, str):
        return declaration
    detail = _table(declaration, f"{label} dependency {name}")
    if detail.get("workspace") is True:
        inherited = workspace_dependencies.get(name)
        return _dependency_version(name, inherited, {}, f"workspace {label}") if inherited else None
    version = detail.get("version")
    if version is None:
        return None
    if isinstance(version, str):
        return version
    message = f"{label} dependency {name} has a non-text version"
    raise InventoryError(message)


def _dependency_name(name: str, declaration: object) -> str:
    """Return the package name a renamed dependency actually names."""
    if isinstance(declaration, dict) and isinstance(declaration.get("package"), str):
        return declaration["package"]
    return name


def _dependencies(
    manifest: dict[str, typ.Any],
    workspace_dependencies: dict[str, typ.Any],
    label: str,
) -> tuple[Dependency, ...]:
    """Collect dependencies from every table a member may declare."""
    dependencies = []
    for kind in _DEPENDENCY_TABLES:
        table = manifest.get(kind, {})
        if table:
            dependencies.extend(
                _dependencies_from_table(
                    _table(table, f"{label} {kind}"),
                    workspace_dependencies,
                    kind,
                    f"{label} {kind}",
                )
            )
    for target, settings in manifest.get("target", {}).items():
        target_table = _table(settings, f"{label} target {target}")
        for kind in _DEPENDENCY_TABLES:
            table = target_table.get(kind, {})
            if table:
                dependencies.extend(
                    _dependencies_from_table(
                        _table(table, f"{label} target {target} {kind}"),
                        workspace_dependencies,
                        kind,
                        f"{label} target {target} {kind}",
                    )
                )
    return tuple(dependencies)


def _dependencies_from_table(
    table: dict[str, typ.Any],
    workspace_dependencies: dict[str, typ.Any],
    kind: str,
    label: str,
) -> typ.Iterator[Dependency]:
    """Yield the dependencies in one table."""
    for name, declaration in table.items():
        yield Dependency(
            _dependency_name(name, declaration),
            _dependency_version(name, declaration, workspace_dependencies, label),
            kind,
        )


def workspace_members(workspace_root: pathlib.Path) -> tuple[Member, ...]:
    """Return every workspace member, as declared.

    Raises
    ------
    InventoryError
        If the root manifest or a member manifest cannot be read or resolved,
        or if two members share a name.
    """
    root_manifest = _parse_manifest(workspace_root / "Cargo.toml")
    version = _workspace_version(root_manifest, "Cargo.toml")
    workspace = _table(root_manifest.get("workspace"), "workspace")
    workspace_dependencies = _table(
        workspace.get("dependencies", {}), "workspace.dependencies"
    )
    members = tuple(
        _member(workspace_root / path, version, workspace_dependencies)
        for path in _member_paths(root_manifest)
    )
    names = [member.name for member in members]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        message = f"the workspace names {sorted(duplicates)} more than once"
        raise InventoryError(message)
    return members


def _member(
    directory: pathlib.Path,
    workspace_version: str,
    workspace_dependencies: dict[str, typ.Any],
) -> Member:
    """Read one member manifest."""
    manifest = _parse_manifest(directory / "Cargo.toml")
    package = _table(manifest.get("package"), f"{directory}/Cargo.toml package")
    name = package.get("name")
    if not isinstance(name, str):
        message = f"{directory}/Cargo.toml declares no package.name"
        raise InventoryError(message)
    label = f"{name} manifest"
    return Member(
        name=name,
        version=_package_version(package, workspace_version, label),
        publishable=_is_publishable(package, label),
        dependencies=_dependencies(manifest, workspace_dependencies, label),
    )


def _requirement_names_version(requirement: str, version: str) -> bool:
    """Return whether one requirement names exactly ``version``.

    A plain requirement such as ``0.1.0-beta1`` is Cargo's caret requirement.
    The check is deliberately narrow: it accepts the spellings this workspace
    uses, and refuses a range whose lower bound could resolve elsewhere.

    Examples
    --------
    >>> _requirement_names_version("1.0.0-beta1", "1.0.0-beta1")
    True
    >>> _requirement_names_version("^1.0.0-beta1", "1.0.0-beta1")
    True
    >>> _requirement_names_version(">=1.0.0-beta1", "1.0.0-beta1")
    False
    """
    return requirement in {version, f"={version}", f"^{version}", f"~{version}"}


def validate_workspace(candidate: Candidate, workspace_root: pathlib.Path) -> None:
    """Require the allowlist, the workspace, and the candidate to agree.

    Raises
    ------
    InventoryError
        If the allowlist names missing or extra crates, carries a duplicate,
        publishes a second version, orders a crate before its dependency, or
        writes an internal requirement that does not name the release version.
    """
    members = {member.name: member for member in workspace_members(workspace_root)}
    publishable = tuple(
        member.name for member in members.values() if member.publishable
    )
    allowlist = workspace_candidate.publish_order(workspace_root)
    order = tuple(crate.name for crate in candidate.crates)
    if len(order) != len(set(order)):
        message = "the candidate names a crate more than once"
        raise InventoryError(message)
    if tuple(allowlist) != order:
        message = (
            "the candidate order and lading.toml disagree: "
            f"{list(order)} and {list(allowlist)}"
        )
        raise InventoryError(message)
    missing = sorted(set(publishable) - set(allowlist))
    extra = sorted(set(allowlist) - set(publishable))
    if missing or extra:
        message = f"the publish allowlist and workspace disagree: missing {missing}, extra {extra}"
        raise InventoryError(message)
    for position, name in enumerate(order):
        member = members[name]
        if member.version != candidate.version:
            message = f"{name} declares version {member.version}, not {candidate.version}"
            raise InventoryError(message)
        _validate_dependency_order(
            member, order[:position], set(publishable), candidate.version
        )


def _validate_dependency_order(
    member: Member,
    earlier: tuple[str, ...],
    publishable: set[str],
    version: str,
) -> None:
    """Require an internal dependency to be published earlier at this version."""
    for dependency in member.dependencies:
        if dependency.name not in publishable:
            continue
        if dependency.version is None:
            if dependency.kind == "dev-dependencies":
                continue  # Cargo omits a path-only development dependency.
            message = f"{member.name} requires {dependency.name} without a version"
            raise InventoryError(message)
        if not _requirement_names_version(dependency.version, version):
            message = (
                f"{member.name} requires {dependency.name} "
                f"{dependency.version!r}, not version {version}"
            )
            raise InventoryError(message)
        if dependency.name != member.name and dependency.name not in earlier:
            message = f"{member.name} is ordered before its dependency {dependency.name}"
            raise InventoryError(message)


def packaged_manifest(archive: pathlib.Path) -> dict[str, typ.Any]:
    """Read the normalized manifest inside a ``.crate`` archive.

    Raises
    ------
    InventoryError
        If the archive is unreadable or carries no readable ``Cargo.toml``.
    """
    stem = archive.name.removesuffix(".crate")
    member = f"{stem}/Cargo.toml"
    try:
        with tarfile.open(archive, "r:gz") as package:
            contents = package.extractfile(member)
            if contents is None:
                message = f"{archive.name} carries no {member}"
                raise InventoryError(message)
            return tomllib.loads(contents.read().decode("utf-8"))
    except (OSError, tarfile.TarError, UnicodeError, tomllib.TOMLDecodeError) as error:
        message = f"{archive.name} carries no readable manifest: {error}"
        raise InventoryError(message) from error


def _archive_members(archive: pathlib.Path) -> frozenset[str]:
    """Return the file names inside one archive."""
    try:
        with tarfile.open(archive, "r:gz") as package:
            return frozenset(member.name for member in package.getmembers())
    except (OSError, tarfile.TarError) as error:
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
    expected = {crate.filename: crate for crate in candidate.crates}
    on_disk = {path.name for path in package_directory.glob("*.crate")}
    missing = sorted(set(expected) - on_disk)
    if missing:
        message = f"packaged archives are missing: {missing}"
        raise InventoryError(message)
    at_version = {
        name for name in on_disk if name.endswith(f"-{candidate.version}.crate")
    }
    unexpected = sorted(at_version - set(expected))
    if unexpected:
        message = f"unexpected archives for {candidate.version}: {unexpected}"
        raise InventoryError(message)
    for crate in candidate.crates:
        _validate_archive(crate, package_directory / crate.filename, members or {})


def _validate_archive(
    crate: CrateArchive,
    archive: pathlib.Path,
    members: cabc.Mapping[str, Member],
) -> None:
    """Inspect one archive's manifest and required build inputs."""
    manifest = packaged_manifest(archive)
    package = _table(manifest.get("package"), f"{crate.filename} package")
    name, version = package.get("name"), package.get("version")
    if (name, version) != (crate.name, crate.version):
        message = (
            f"{crate.filename} names {name} {version}, "
            f"not {crate.name} {crate.version}"
        )
        raise InventoryError(message)
    if not (package.get("license") or package.get("license_file")):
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
    """Require a declared README to be inside the archive."""
    readme = package.get("readme")
    if not isinstance(readme, str):
        return
    member = f"{crate.name}-{crate.version}/{readme}"
    if member not in contents:
        message = f"{crate.filename} declares readme {readme!r} but does not ship it"
        raise InventoryError(message)


def _validate_manifest_dependencies(
    crate: CrateArchive,
    manifest: dict[str, typ.Any],
    members: cabc.Mapping[str, Member],
) -> None:
    """Refuse a packaged dependency on a private crate or another version."""
    private = {name for name, member in members.items() if not member.publishable}
    published = {name for name, member in members.items() if member.publishable}
    for kind, table_name in _packaged_dependency_tables(manifest):
        for declared, declaration in table_name.items():
            actual = _dependency_name(declared, declaration)
            label = f"{crate.filename} {kind} {declared}"
            _validate_packaged_dependency(
                crate, actual, declaration, private, published, label
            )


def _packaged_dependency_tables(
    manifest: dict[str, typ.Any],
) -> typ.Iterator[tuple[str, dict[str, typ.Any]]]:
    """Yield each dependency table in a normalized manifest."""
    for kind in _DEPENDENCY_TABLES:
        table = manifest.get(kind, {})
        if table:
            yield kind, _table(table, kind)
    for target, settings in manifest.get("target", {}).items():
        target_table = _table(settings, f"target {target}")
        for kind in _DEPENDENCY_TABLES:
            table = target_table.get(kind, {})
            if table:
                yield f"target {target} {kind}", _table(table, kind)


def _validate_packaged_dependency(
    crate: CrateArchive,
    name: str,
    declaration: object,
    private: set[str],
    published: set[str],
    label: str,
) -> None:
    """Refuse one packaged dependency that a reader could not resolve."""
    if name in private:
        message = f"{label} requires the private crate {name}"
        raise InventoryError(message)
    if name not in published:
        return
    if isinstance(declaration, dict) and "path" in declaration:
        message = f"{label} keeps an unresolved path"
        raise InventoryError(message)
    if not isinstance(declaration, dict):
        message = f"{label} has no normalized version"
        raise InventoryError(message)
    version = declaration.get("version")
    if not isinstance(version, str) or not _requirement_names_version(
        version, crate.version
    ):
        message = f"{label} requires {version!r}, not version {crate.version}"
        raise InventoryError(message)


def _validate_build_inputs(
    crate: CrateArchive, contents: frozenset[str]
) -> None:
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
    validate_archives(candidate, package_directory, _members_by_name(workspace_root))


def _members_by_name(
    workspace_root: pathlib.Path,
) -> dict[str, Member]:
    """Index the workspace members by name for archive validation."""
    return {member.name: member for member in workspace_members(workspace_root)}