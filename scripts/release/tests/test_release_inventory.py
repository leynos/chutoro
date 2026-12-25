"""Specify the checks that bind a candidate to its workspace and archives."""

import dataclasses
import io
import pathlib
import tarfile
import tempfile

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from release_inventory import (
    packaged_manifest,
    validate_archives,
    validate_candidate,
)
from release_workspace_manifests import (
    InventoryError,
    validate_workspace,
    workspace_members,
)
from workspace_candidate import Candidate, CrateArchive, Expectation, record_candidate
from workspace_candidate_support import (
    COMMIT,
    CRATES,
    DESCRIPTION,
    LICENSE,
    VERSION,
    Packaged,
    write_archive,
    write_member,
    write_workspace,
)

TAGGED = Expectation(COMMIT, f"v{VERSION}")


def _release(
    root: pathlib.Path, crates: tuple[str, ...] = CRATES
) -> tuple[pathlib.Path, Candidate]:
    """Write a workspace and its packaged archives, and record the candidate."""
    write_workspace(root, crates)
    packages = root / "package"
    packages.mkdir()
    dependencies = {
        crates[position]: crates[position - 1] for position in range(1, len(crates))
    }
    for position, name in enumerate(crates):
        edges = (
            {dependencies[name]: VERSION} if position and name in dependencies else {}
        )
        extra = (
            {f"{name}-{VERSION}/docs/session-refresh-example.md": b"example"}
            if name == "chutoro-core"
            else {}
        )
        write_archive(
            packages,
            name,
            {"sha1": COMMIT},
            Packaged(dependencies=edges, extra=extra),
        )
    return packages, record_candidate(root, packages, TAGGED)


def _lading_order(root: pathlib.Path, order: list[str] | tuple[str, ...]) -> None:
    """Write a publish order to the fixture workspace."""
    rendered = ", ".join(f'"{name}"' for name in order)
    (root / "lading.toml").write_text(f"[publish]\norder = [{rendered}]\n")


def _member_manifest(*, dependency: str | None = None) -> str:
    """Render one member manifest, optionally with one dependency requirement."""
    manifest = (
        f"[package]\nname = \"{CRATES[1]}\"\nversion.workspace = true\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n'
    )
    if dependency is not None:
        manifest += f"\n[dependencies.{CRATES[0]}]\n{dependency}\n"
    return manifest


@dataclasses.dataclass(frozen=True, slots=True)
class _Manifest:
    """Describe the optional fields of a fixture packaged manifest."""

    dependency_name: str | None = None
    dependency: str | None = None
    licence: bool = True
    licence_file: str | None = None
    readme: bool = False


def _packaged_manifest(name: str, options: _Manifest = _Manifest()) -> str:
    """Render a normalized manifest for a fixture archive."""
    manifest = (
        f"[package]\nname = \"{name}\"\nversion = \"{VERSION}\"\n"
        f'description = "{DESCRIPTION}"\n'
    )
    if options.licence:
        manifest += f'license = "{LICENSE}"\n'
    if options.licence_file is not None:
        manifest += f'license-file = "{options.licence_file}"\n'
    if options.readme:
        manifest += 'readme = "README.md"\n'
    if options.dependency_name is not None:
        manifest += (
            f"\n[dependencies.{options.dependency_name}]\n{options.dependency}\n"
        )
    return manifest


def _replace_archive(
    packages: pathlib.Path,
    name: str,
    manifest: str,
    *,
    extra: dict[str, bytes] | None = None,
) -> None:
    """Replace one fixture archive with a manifest-driven archive."""
    write_archive(
        packages,
        name,
        {"sha1": COMMIT},
        Packaged(manifest=manifest, extra=extra),
    )


def _members(root: pathlib.Path) -> dict[str, object]:
    """Index the fixture workspace members by name."""
    return {member.name: member for member in workspace_members(root)}


def test_a_candidate_that_matches_its_workspace_and_archives_is_accepted(
    tmp_path: pathlib.Path,
) -> None:
    """The recorded release satisfies every inventory check."""
    packages, candidate = _release(tmp_path)

    validate_candidate(candidate, tmp_path, packages)


def test_a_publishable_member_missing_from_the_allowlist_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """The workspace cannot publish a crate the order never names."""
    _, candidate = _release(tmp_path)
    extra = write_member(tmp_path, "extra")
    (extra / "Cargo.toml").write_text(
        f"[package]\nname = \"extra\"\nversion = \"{VERSION}\"\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n'
    )

    with pytest.raises(InventoryError, match="missing.*extra"):
        validate_workspace(candidate, tmp_path)


def test_the_candidate_must_match_the_current_allowlist(
    tmp_path: pathlib.Path,
) -> None:
    """A manifest edited after packaging no longer describes this candidate."""
    _, candidate = _release(tmp_path)
    _lading_order(tmp_path, [*CRATES, "ghost"])

    with pytest.raises(InventoryError, match="lading.toml disagree"):
        validate_workspace(candidate, tmp_path)


def test_an_extra_allowlisted_crate_is_refused(tmp_path: pathlib.Path) -> None:
    """A crate the workspace never declares cannot be published."""
    _, candidate = _release(tmp_path)
    _lading_order(tmp_path, [*CRATES, "ghost"])
    with_ghost = Candidate(
        candidate.commit,
        candidate.tag,
        (*candidate.crates, CrateArchive("ghost", VERSION, "a" * 64)),
    )

    with pytest.raises(InventoryError, match="extra.*ghost"):
        validate_workspace(with_ghost, tmp_path)


def test_a_private_crate_in_the_allowlist_is_refused(tmp_path: pathlib.Path) -> None:
    """A crate marked publish = false is not part of a release."""
    _, candidate = _release(tmp_path)
    private = write_member(tmp_path, "hidden", publishable=False)
    (private / "Cargo.toml").write_text(
        f"[package]\nname = \"hidden\"\nversion = \"{VERSION}\"\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\npublish = false\n'
    )
    _lading_order(tmp_path, [CRATES[0], "hidden", CRATES[1]])
    with_hidden = Candidate(
        candidate.commit,
        candidate.tag,
        (
            candidate.crates[0],
            CrateArchive("hidden", VERSION, "a" * 64),
            candidate.crates[1],
        ),
    )

    with pytest.raises(InventoryError, match="extra.*hidden"):
        validate_workspace(with_hidden, tmp_path)


def test_a_crate_ordered_before_its_dependency_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """Publishing a dependant first would make Cargo resolve an older crate."""
    _release(tmp_path)
    _lading_order(tmp_path, [CRATES[1], CRATES[0]])
    reversed_candidate = Candidate(
        COMMIT,
        f"v{VERSION}",
        (
            CrateArchive(CRATES[1], VERSION, "a" * 64),
            CrateArchive(CRATES[0], VERSION, "b" * 64),
        ),
    )

    with pytest.raises(InventoryError, match="ordered before its dependency"):
        validate_workspace(reversed_candidate, tmp_path)


@pytest.mark.parametrize(
    ("dependency", "reason"),
    [
        pytest.param('version = "9.9.9"', "not version", id="another-version"),
        pytest.param(
            f'path = "../{CRATES[0]}"', "without a version", id="path-only"
        ),
    ],
)
def test_an_invalid_internal_requirement_is_refused(
    tmp_path: pathlib.Path, dependency: str, reason: str
) -> None:
    """Every internal edge must name the one release version."""
    _, candidate = _release(tmp_path)
    (tmp_path / CRATES[1] / "Cargo.toml").write_text(
        _member_manifest(dependency=dependency), encoding="utf-8"
    )

    with pytest.raises(InventoryError, match=reason):
        validate_workspace(candidate, tmp_path)


def test_a_path_only_development_dependency_is_accepted(
    tmp_path: pathlib.Path,
) -> None:
    """Cargo omits a path-only dev dependency, so it cannot break a reader."""
    _, candidate = _release(tmp_path)
    manifest = (tmp_path / CRATES[0] / "Cargo.toml").read_text(encoding="utf-8")
    (tmp_path / CRATES[0] / "Cargo.toml").write_text(
        manifest
        + f"\n[dev-dependencies.{CRATES[1]}]\npath = \"../{CRATES[1]}\"\n",
        encoding="utf-8",
    )

    validate_workspace(candidate, tmp_path)


def test_a_truncated_archive_is_refused(tmp_path: pathlib.Path) -> None:
    """A truncated .crate is a refused candidate, not a traceback."""
    archive = write_archive(tmp_path, CRATES[0], {"sha1": COMMIT})
    whole = archive.read_bytes()
    archive.write_bytes(whole[: len(whole) // 2])

    with pytest.raises(InventoryError, match="readable"):
        packaged_manifest(archive)


def test_a_malformed_target_table_is_refused(tmp_path: pathlib.Path) -> None:
    """A target value that is not a table is a refused manifest, not a crash."""
    _, candidate = _release(tmp_path)
    manifest = (tmp_path / CRATES[0] / "Cargo.toml").read_text(encoding="utf-8")
    (tmp_path / CRATES[0] / "Cargo.toml").write_text(
        'target = "invalid"\n' + manifest, encoding="utf-8"
    )

    with pytest.raises(InventoryError, match="must be a table"):
        validate_workspace(candidate, tmp_path)


def test_a_member_pattern_is_refused(tmp_path: pathlib.Path) -> None:
    """A pattern this check cannot expand must not pass silently."""
    write_workspace(tmp_path)
    (tmp_path / "Cargo.toml").write_text(
        f'[workspace]\nmembers = ["crates/*"]\n\n'
        f'[workspace.package]\nversion = "{VERSION}"\n'
    )

    with pytest.raises(InventoryError, match="cannot be checked"):
        workspace_members(tmp_path)


def test_an_extra_archive_for_the_release_version_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """An archive no allowlist entry names is not uploaded."""
    packages, candidate = _release(tmp_path)
    write_archive(packages, "stowaway", {"sha1": COMMIT})

    with pytest.raises(InventoryError, match="unexpected archives"):
        validate_archives(candidate, packages)


def test_a_stale_archive_from_another_version_is_ignored(
    tmp_path: pathlib.Path,
) -> None:
    """target/package may hold earlier builds, which are never retained."""
    packages, candidate = _release(tmp_path)
    (packages / "wireframe-0.0.1.crate").write_bytes(b"stale")

    validate_archives(candidate, packages)


def test_a_packaged_dependency_on_a_private_crate_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A published crate must not require a crate that is never published."""
    packages, candidate = _release(tmp_path)
    private = write_member(tmp_path, "hidden", publishable=False)
    (private / "Cargo.toml").write_text(
        f"[package]\nname = \"hidden\"\nversion = \"{VERSION}\"\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\npublish = false\n'
    )
    _replace_archive(
        packages,
        CRATES[0],
        _packaged_manifest(
            CRATES[0],
            _Manifest(dependency_name="hidden", dependency='version = "1.0.0"'),
        ),
    )

    with pytest.raises(InventoryError, match="private crate hidden"):
        validate_archives(candidate, packages, _members(tmp_path))


@pytest.mark.parametrize(
    ("dependency", "reason"),
    [
        pytest.param(
            f'version = "{VERSION}"\npath = "../x"', "unresolved path", id="path"
        ),
        pytest.param('version = "9.9.9"', "not version", id="another-version"),
    ],
)
def test_an_invalid_packaged_sibling_requirement_is_refused(
    tmp_path: pathlib.Path, dependency: str, reason: str
) -> None:
    """The packaged manifest must name the release with no path left behind."""
    packages, candidate = _release(tmp_path)
    _replace_archive(
        packages,
        CRATES[1],
        _packaged_manifest(
            CRATES[1], _Manifest(dependency_name=CRATES[0], dependency=dependency)
        ),
    )

    with pytest.raises(InventoryError, match=reason):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_manifest_may_declare_a_licence_file(
    tmp_path: pathlib.Path,
) -> None:
    """A licence file is as acceptable as an inline licence."""
    packages, candidate = _release(tmp_path)
    _replace_archive(
        packages,
        CRATES[0],
        _packaged_manifest(
            CRATES[0], _Manifest(licence=False, licence_file="LICENSE")
        ),
        extra={f"{CRATES[0]}-{VERSION}/LICENSE": b"ISC"},
    )

    validate_archives(candidate, packages, _members(tmp_path))


def test_an_inherited_renamed_dependency_keeps_its_package_name(
    tmp_path: pathlib.Path,
) -> None:
    """A workspace-inherited rename must not hide a dependency from the order."""
    _, candidate = _release(tmp_path)
    root_manifest = (tmp_path / "Cargo.toml").read_text(encoding="utf-8")
    (tmp_path / "Cargo.toml").write_text(
        root_manifest
        + f'\n[workspace.dependencies.alias]\npackage = "{CRATES[0]}"\n'
        + f'version = "{VERSION}"\n',
        encoding="utf-8",
    )
    (tmp_path / CRATES[1] / "Cargo.toml").write_text(
        f"[package]\nname = \"{CRATES[1]}\"\nversion.workspace = true\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
        "[dependencies.alias]\nworkspace = true\n",
        encoding="utf-8",
    )

    validate_workspace(candidate, tmp_path)

    _lading_order(tmp_path, [CRATES[1], CRATES[0]])
    reversed_candidate = Candidate(
        COMMIT,
        f"v{VERSION}",
        (
            CrateArchive(CRATES[1], VERSION, "a" * 64),
            CrateArchive(CRATES[0], VERSION, "b" * 64),
        ),
    )
    with pytest.raises(InventoryError, match="ordered before its dependency"):
        validate_workspace(reversed_candidate, tmp_path)


def test_a_packaged_external_dependency_with_a_path_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """A packaged archive may not keep a path on any dependency."""
    packages, candidate = _release(tmp_path)
    _replace_archive(
        packages,
        CRATES[0],
        _packaged_manifest(
            CRATES[0],
            _Manifest(
                dependency_name="external",
                dependency='version = "1.0.0"\npath = "../external"',
            ),
        ),
    )

    with pytest.raises(InventoryError, match="unresolved path"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_manifest_without_a_licence_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """crates.io refuses a version with neither licence nor licence file."""
    packages, candidate = _release(tmp_path)
    _replace_archive(
        packages, CRATES[0], _packaged_manifest(CRATES[0], _Manifest(licence=False))
    )

    with pytest.raises(InventoryError, match="no licence"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_declared_readme_must_be_shipped(tmp_path: pathlib.Path) -> None:
    """A readme path that is not in the archive renders as nothing."""
    packages, candidate = _release(tmp_path)
    _replace_archive(
        packages, CRATES[0], _packaged_manifest(CRATES[0], _Manifest(readme=True))
    )

    with pytest.raises(InventoryError, match="does not ship it"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_required_build_input_must_be_shipped(tmp_path: pathlib.Path) -> None:
    """The core build script reads the worked example from its own package."""
    crate = "chutoro-core"
    packages, candidate = _release(tmp_path, (crate,))
    validate_archives(candidate, packages, _members(tmp_path))

    _replace_archive(
        packages,
        crate,
        _packaged_manifest(crate),
        extra={"x": b"y"},
    )
    with pytest.raises(InventoryError, match="build input"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_an_archive_without_a_manifest_is_refused(tmp_path: pathlib.Path) -> None:
    """A damaged archive is a refused candidate, not a traceback."""
    archive = tmp_path / f"{CRATES[0]}-{VERSION}.crate"
    member = tarfile.TarInfo(f"{CRATES[0]}-{VERSION}/src/lib.rs")
    member.size = 1
    with tarfile.open(archive, "w:gz") as package:
        package.addfile(member, io.BytesIO(b"x"))

    with pytest.raises(InventoryError, match="carries no"):
        packaged_manifest(archive)


def test_a_packaged_manifest_can_be_read(tmp_path: pathlib.Path) -> None:
    """The reader returns the normalized manifest."""
    archive = write_archive(tmp_path, CRATES[0], {"sha1": COMMIT})

    manifest = packaged_manifest(archive)

    assert manifest["package"]["name"] == CRATES[0]


@settings(deadline=None)
@given(order=st.permutations(CRATES))
def test_only_a_dependency_order_is_accepted(order: list[str]) -> None:
    """Any order but dependencies-first fails, whatever the permutation."""
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        _release(root)
        _lading_order(root, order)
        candidate = Candidate(
            COMMIT,
            f"v{VERSION}",
            tuple(CrateArchive(name, VERSION, "a" * 64) for name in order),
        )
        if tuple(order) == CRATES:
            validate_workspace(candidate, root)
        else:
            with pytest.raises(InventoryError):
                validate_workspace(candidate, root)