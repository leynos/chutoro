"""Build workspaces and packaged archives for the candidate tests."""

import dataclasses
import io
import json
import pathlib
import tarfile
import tomllib

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER_COMMIT = "f" * 40
VERSION = "1.2.3-alpha1"
CRATES = ("wireframe", "wireframe_testing")
DESCRIPTION = "A fixture crate for the release contracts."
LICENSE = "ISC"


def write_workspace(root: pathlib.Path, crates: tuple[str, ...] = CRATES) -> None:
    """Write the root manifest and a manifest for every member.

    Each member after the first depends on the one before it, so the fixtures
    exercise both the allowlist and the dependency order.
    """
    members = "\n".join(f'    "{name}",' for name in crates)
    (root / "Cargo.toml").write_text(
        f"[workspace]\nmembers = [\n{members}\n]\n\n"
        f'[workspace.package]\nversion = "{VERSION}"\n'
    )
    order = ", ".join(f'"{name}"' for name in crates)
    (root / "lading.toml").write_text(f"[publish]\norder = [{order}]\n")
    for position, name in enumerate(crates):
        directory = root / name
        directory.mkdir()
        dependency = ""
        if position:
            dependency = (
                f"\n[dependencies.{crates[position - 1]}]\n"
                f'version = "{VERSION}"\n'
            )
        (directory / "Cargo.toml").write_text(
            "[package]\n"
            f'name = "{name}"\n'
            "version.workspace = true\n"
            f'description = "{DESCRIPTION}"\n'
            f'license = "{LICENSE}"\n'
            f"{dependency}"
        )


def write_member(
    root: pathlib.Path, name: str, *, publishable: bool = True
) -> pathlib.Path:
    """Write one extra member manifest and add it to the workspace."""
    directory = root / name
    directory.mkdir()
    publish = "" if publishable else "publish = false\n"
    (directory / "Cargo.toml").write_text(
        "[package]\n"
        f'name = "{name}"\n'
        "version.workspace = true\n"
        f'description = "{DESCRIPTION}"\n'
        f'license = "{LICENSE}"\n'
        f"{publish}"
    )
    root_manifest = tomllib.loads((root / "Cargo.toml").read_text())
    members = [*root_manifest["workspace"]["members"], name]
    rendered = "\n".join(f'    "{member}",' for member in members)
    (root / "Cargo.toml").write_text(
        f"[workspace]\nmembers = [\n{rendered}\n]\n\n"
        f'[workspace.package]\nversion = "{VERSION}"\n'
    )
    return directory


def _packaged_manifest(name: str, dependencies: dict[str, str]) -> str:
    """Render the normalized manifest Cargo writes inside an archive."""
    edges = "".join(
        f"\n[dependencies.{dependency}]\nversion = \"{version}\"\n"
        for dependency, version in dependencies.items()
    )
    return (
        "[package]\n"
        f'name = "{name}"\n'
        f'version = "{VERSION}"\n'
        f'description = "{DESCRIPTION}"\n'
        f'license = "{LICENSE}"\n'
        f"{edges}"
    )


@dataclasses.dataclass(frozen=True, slots=True)
class Packaged:
    """Describe the mutable contents of one fixture archive."""

    payload: bytes = b"source"
    dependencies: dict[str, str] | None = None
    extra: dict[str, bytes] | None = None
    manifest: str | None = None


def write_archive(
    directory: pathlib.Path,
    name: str,
    git: dict[str, object] | None = None,
    contents: Packaged = Packaged(),
) -> pathlib.Path:
    """Write one ``.crate`` whose recorded Git facts are ``git``.

    ``None`` omits the record, as Cargo does outside a repository.
    """
    stem = f"{name}-{VERSION}"
    rendered = contents.manifest or _packaged_manifest(
        name,
        contents.dependencies
        if contents.dependencies is not None
        else _default_dependencies(name),
    )
    files = {
        f"{stem}/Cargo.toml": rendered.encode(),
        f"{stem}/src/lib.rs": contents.payload,
    }
    files.update(contents.extra or {})
    if git is not None:
        files[f"{stem}/.cargo_vcs_info.json"] = json.dumps({"git": git}).encode()
    archive = directory / f"{stem}.crate"
    with tarfile.open(archive, "w:gz") as package:
        for path, body in files.items():
            member = tarfile.TarInfo(path)
            member.size = len(body)
            package.addfile(member, io.BytesIO(body))
    return archive


def _default_dependencies(name: str) -> dict[str, str]:
    """Return the dependency edge the fixture member manifest declares."""
    position = CRATES.index(name) if name in CRATES else 0
    return {CRATES[position - 1]: VERSION} if position else {}


def write_release(root: pathlib.Path) -> pathlib.Path:
    """Write a workspace with every crate packaged, and return the directory."""
    write_workspace(root)
    packages = root / "package"
    packages.mkdir()
    for name in CRATES:
        write_archive(
            packages, name, {"sha1": COMMIT}, Packaged(payload=name.encode())
        )
    return packages