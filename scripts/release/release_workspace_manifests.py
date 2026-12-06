"""Read a workspace's members and check them against the publish allowlist.

``lading.toml``'s ``publish.order`` is the one allowlist. This module proves it
matches the workspace's publishable members, that every crate names a single
release version, that an internal dependency appears earlier in the order, and
that its requirement names that version. It reads the manifests only; the
packaged archives are checked by :mod:`release_inventory`.

The parser is deliberately narrow. It resolves the inheritance forms this
repository uses and refuses a member pattern or publish setting it cannot
interpret, rather than guessing at a workspace shape that would make the check
vacuous.

Behavioural coverage lives in
``scripts/release/tests/test_release_inventory.py``.
"""

import dataclasses
import pathlib
import tomllib
import typing as typ

import workspace_candidate
from workspace_candidate import Candidate, CandidateError

#: Dependency tables in a member manifest.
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


def as_table(value: object, label: str) -> dict[str, typ.Any]:
    """Return ``value`` as a table, refusing anything else."""
    if isinstance(value, dict):
        return value
    message = f"{label} must be a table"
    raise InventoryError(message)


def _workspace_version(root: dict[str, typ.Any], label: str) -> str:
    """Read ``workspace.package.version`` from the root manifest."""
    workspace = as_table(root.get("workspace"), "workspace")
    package = as_table(workspace.get("package"), "workspace.package")
    version = package.get("version")
    if isinstance(version, str):
        return version
    message = f"{label} declares no workspace.package.version"
    raise InventoryError(message)


def _member_paths(root: dict[str, typ.Any]) -> tuple[str, ...]:
    """Return the literal member paths, refusing unresolvable patterns."""
    workspace = as_table(root.get("workspace"), "workspace")
    members = _member_list(workspace.get("members"))
    for path in members:
        _require_literal_member(path)
    return tuple(members)


def _member_list(members: object) -> list[str]:
    """Require ``workspace.members`` to be a list of paths."""
    if not isinstance(members, list) or not all(
        isinstance(path, str) for path in members
    ):
        message = "Cargo.toml must declare workspace.members as a list of paths"
        raise InventoryError(message)
    return members


def _require_literal_member(path: str) -> None:
    """Refuse a member pattern this check cannot expand."""
    if any(character in path for character in "*?[]"):
        message = f"workspace member pattern {path!r} cannot be checked"
        raise InventoryError(message)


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


def _resolve_workspace_dependency(
    name: str,
    declaration: object,
    workspace_dependencies: dict[str, typ.Any],
) -> object:
    """Return the declaration a member inherits, or the declared one."""
    if isinstance(declaration, dict) and declaration.get("workspace") is True:
        return workspace_dependencies.get(name, declaration)
    return declaration


def _dependency_version(name: str, declaration: object, label: str) -> str | None:
    """Resolve one dependency's requirement, or ``None`` when it has none."""
    if isinstance(declaration, str):
        return declaration
    detail = as_table(declaration, f"{label} dependency {name}")
    version = detail.get("version")
    if version is None:
        return None
    if isinstance(version, str):
        return version
    message = f"{label} dependency {name} has a non-text version"
    raise InventoryError(message)


def dependency_name(name: str, declaration: object) -> str:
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
    dependencies = list(_table_dependencies(manifest, workspace_dependencies, label))
    dependencies.extend(_target_dependencies(manifest, workspace_dependencies, label))
    return tuple(dependencies)


def _table_dependencies(
    manifest: dict[str, typ.Any],
    workspace_dependencies: dict[str, typ.Any],
    label: str,
) -> typ.Iterator[Dependency]:
    """Yield the dependencies in a manifest's own tables."""
    for kind in _DEPENDENCY_TABLES:
        table = manifest.get(kind, {})
        if table:
            yield from _dependencies_from_table(
                as_table(table, f"{label} {kind}"),
                workspace_dependencies,
                kind,
                f"{label} {kind}",
            )


def _target_dependencies(
    manifest: dict[str, typ.Any],
    workspace_dependencies: dict[str, typ.Any],
    label: str,
) -> typ.Iterator[Dependency]:
    """Yield the dependencies declared under a target."""
    targets = as_table(manifest.get("target", {}), f"{label} target")
    for target, settings in targets.items():
        target_table = as_table(settings, f"{label} target {target}")
        for kind in _DEPENDENCY_TABLES:
            table = target_table.get(kind, {})
            if table:
                yield from _dependencies_from_table(
                    as_table(table, f"{label} target {target} {kind}"),
                    workspace_dependencies,
                    kind,
                    f"{label} target {target} {kind}",
                )


def _dependencies_from_table(
    table: dict[str, typ.Any],
    workspace_dependencies: dict[str, typ.Any],
    kind: str,
    label: str,
) -> typ.Iterator[Dependency]:
    """Yield the dependencies in one table."""
    for name, declaration in table.items():
        resolved = _resolve_workspace_dependency(
            name, declaration, workspace_dependencies
        )
        yield Dependency(
            dependency_name(name, resolved),
            _dependency_version(name, resolved, label),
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
    workspace = as_table(root_manifest.get("workspace"), "workspace")
    workspace_dependencies = as_table(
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
    package = as_table(manifest.get("package"), f"{directory}/Cargo.toml package")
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


def requirement_names_version(requirement: str, version: str) -> bool:
    """Return whether one requirement names exactly ``version``.

    A plain requirement such as ``0.1.0-beta1`` is Cargo's caret requirement.
    The check is deliberately narrow: it accepts the spellings this workspace
    uses, and refuses a range whose lower bound could resolve elsewhere.

    Examples
    --------
    >>> requirement_names_version("1.0.0-beta1", "1.0.0-beta1")
    True
    >>> requirement_names_version("^1.0.0-beta1", "1.0.0-beta1")
    True
    >>> requirement_names_version(">=1.0.0-beta1", "1.0.0-beta1")
    False
    """
    return requirement in {version, f"={version}", f"^{version}", f"~{version}"}


def members_by_name(workspace_root: pathlib.Path) -> dict[str, Member]:
    """Index the workspace members by name."""
    return {member.name: member for member in workspace_members(workspace_root)}


def validate_workspace(candidate: Candidate, workspace_root: pathlib.Path) -> None:
    """Require the allowlist, the workspace, and the candidate to agree.

    Raises
    ------
    InventoryError
        If the allowlist names missing or extra crates, carries a duplicate,
        publishes a second version, orders a crate before its dependency, or
        writes an internal requirement that does not name the release version.
    """
    members = members_by_name(workspace_root)
    publishable = tuple(
        member.name for member in members.values() if member.publishable
    )
    allowlist = workspace_candidate.publish_order(workspace_root)
    order = _require_candidate_order(candidate, allowlist)
    _require_allowlist(allowlist, publishable)
    _validate_member_order(members, order, set(publishable), candidate.version)


def _require_candidate_order(
    candidate: Candidate, allowlist: tuple[str, ...]
) -> tuple[str, ...]:
    """Require the candidate to name the allowlist once, in order."""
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
    return order


def _require_allowlist(
    allowlist: tuple[str, ...], publishable: tuple[str, ...]
) -> None:
    """Require the allowlist and the workspace's publishable set to agree."""
    missing = sorted(set(publishable) - set(allowlist))
    extra = sorted(set(allowlist) - set(publishable))
    if missing or extra:
        message = f"the publish allowlist and workspace disagree: missing {missing}, extra {extra}"
        raise InventoryError(message)


def _validate_member_order(
    members: dict[str, Member],
    order: tuple[str, ...],
    publishable: set[str],
    version: str,
) -> None:
    """Require each member's version and dependency order to agree."""
    for position, name in enumerate(order):
        member = members[name]
        if member.version != version:
            message = f"{name} declares version {member.version}, not {version}"
            raise InventoryError(message)
        _validate_dependency_order(member, order[:position], publishable, version)


def _validate_dependency_order(
    member: Member,
    earlier: tuple[str, ...],
    publishable: set[str],
    version: str,
) -> None:
    """Require an internal dependency to be published earlier at this version."""
    for dependency in member.dependencies:
        if dependency.name in publishable:
            _validate_dependency(member, dependency, earlier, version)


def _validate_dependency(
    member: Member,
    dependency: Dependency,
    earlier: tuple[str, ...],
    version: str,
) -> None:
    """Check one internal dependency's version and position."""
    if dependency.version is None:
        _require_versioned_dependency(member, dependency)
        return
    if not requirement_names_version(dependency.version, version):
        message = (
            f"{member.name} requires {dependency.name} "
            f"{dependency.version!r}, not version {version}"
        )
        raise InventoryError(message)
    if dependency.name != member.name and dependency.name not in earlier:
        message = f"{member.name} is ordered before its dependency {dependency.name}"
        raise InventoryError(message)


def _require_versioned_dependency(member: Member, dependency: Dependency) -> None:
    """Allow a path-only development dependency, which Cargo omits."""
    if dependency.kind == "dev-dependencies":
        return
    message = f"{member.name} requires {dependency.name} without a version"
    raise InventoryError(message)