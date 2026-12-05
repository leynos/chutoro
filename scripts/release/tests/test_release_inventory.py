"""Specify the checks that bind a candidate to its workspace and archives."""

import pathlib
import tempfile

import pytest
from hypothesis import given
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
from workspace_candidate import (
    Candidate,
    CrateArchive,
    Expectation,
    record_candidate,
)
from workspace_candidate_support import (
    COMMIT,
    CRATES,
    DESCRIPTION,
    LICENSE,
    VERSION,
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
            packages, name, {"sha1": COMMIT}, dependencies=edges, extra=extra
        )
    return packages, record_candidate(root, packages, TAGGED)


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
    (tmp_path / "lading.toml").write_text(
        '[publish]\norder = ["wireframe", "wireframe_testing", "ghost"]\n'
    )

    with pytest.raises(InventoryError, match="lading.toml disagree"):
        validate_workspace(candidate, tmp_path)


def test_an_extra_allowlisted_crate_is_refused(tmp_path: pathlib.Path) -> None:
    """A crate the workspace never declares cannot be published."""
    _, candidate = _release(tmp_path)
    (tmp_path / "lading.toml").write_text(
        '[publish]\norder = ["wireframe", "wireframe_testing", "ghost"]\n'
    )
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
    (tmp_path / "lading.toml").write_text(
        '[publish]\norder = ["wireframe", "hidden", "wireframe_testing"]\n'
    )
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
    _, _candidate = _release(tmp_path)
    (tmp_path / "lading.toml").write_text(
        f'[publish]\norder = ["{CRATES[1]}", "{CRATES[0]}"]\n'
    )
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


def test_an_internal_requirement_for_another_version_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """Every internal edge must name the one release version."""
    _, candidate = _release(tmp_path)
    (tmp_path / CRATES[1] / "Cargo.toml").write_text(
        f"[package]\nname = \"{CRATES[1]}\"\nversion.workspace = true\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
        f"[dependencies.{CRATES[0]}]\nversion = \"9.9.9\"\n"
    )

    with pytest.raises(InventoryError, match="not version"):
        validate_workspace(candidate, tmp_path)


def test_a_path_only_development_dependency_is_accepted(
    tmp_path: pathlib.Path,
) -> None:
    """Cargo omits a path-only dev dependency, so it cannot break a reader."""
    _, candidate = _release(tmp_path)
    manifest = (tmp_path / CRATES[0] / "Cargo.toml").read_text(encoding="utf-8")
    (tmp_path / CRATES[0] / "Cargo.toml").write_text(
        manifest + "\n[dev-dependencies.hidden]\npath = \"../hidden\"\n",
        encoding="utf-8",
    )

    validate_workspace(candidate, tmp_path)


def test_a_path_only_published_dependency_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """An ordinary path dependency would leave no registry requirement."""
    _, candidate = _release(tmp_path)
    (tmp_path / CRATES[1] / "Cargo.toml").write_text(
        f"[package]\nname = \"{CRATES[1]}\"\nversion.workspace = true\n"
        f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
        f"[dependencies.{CRATES[0]}]\npath = \"../{CRATES[0]}\"\n",
        encoding="utf-8",
    )

    with pytest.raises(InventoryError, match="without a version"):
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
    write_archive(
        packages,
        CRATES[0],
        {"sha1": COMMIT},
        manifest=(
            f"[package]\nname = \"{CRATES[0]}\"\nversion = \"{VERSION}\"\n"
            f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
            '[dependencies.hidden]\nversion = "1.0.0"\n'
        ),
    )

    with pytest.raises(InventoryError, match="private crate hidden"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_path_dependency_is_refused(tmp_path: pathlib.Path) -> None:
    """Cargo must have normalized every path before an upload."""
    packages, candidate = _release(tmp_path)
    write_archive(
        packages,
        CRATES[1],
        {"sha1": COMMIT},
        manifest=(
            f"[package]\nname = \"{CRATES[1]}\"\nversion = \"{VERSION}\"\n"
            f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
            f"[dependencies.{CRATES[0]}]\nversion = \"{VERSION}\"\npath = \"../x\"\n"
        ),
    )

    with pytest.raises(InventoryError, match="unresolved path"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_dependency_on_another_version_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """The packaged manifest must name the release version of each sibling."""
    packages, candidate = _release(tmp_path)
    write_archive(
        packages,
        CRATES[1],
        {"sha1": COMMIT},
        manifest=(
            f"[package]\nname = \"{CRATES[1]}\"\nversion = \"{VERSION}\"\n"
            f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n\n'
            f"[dependencies.{CRATES[0]}]\nversion = \"9.9.9\"\n"
        ),
    )

    with pytest.raises(InventoryError, match="not version"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_manifest_without_a_licence_is_refused(
    tmp_path: pathlib.Path,
) -> None:
    """crates.io refuses a version with neither licence nor licence file."""
    packages, candidate = _release(tmp_path)
    write_archive(
        packages,
        CRATES[0],
        {"sha1": COMMIT},
        manifest=(
            f"[package]\nname = \"{CRATES[0]}\"\n"
            f'version = "{VERSION}"\ndescription = "{DESCRIPTION}"\n'
        ),
    )

    with pytest.raises(InventoryError, match="no licence"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_declared_readme_must_be_shipped(tmp_path: pathlib.Path) -> None:
    """A readme path that is not in the archive renders as nothing."""
    packages, candidate = _release(tmp_path)
    write_archive(
        packages,
        CRATES[0],
        {"sha1": COMMIT},
        manifest=(
            f"[package]\nname = \"{CRATES[0]}\"\nversion = \"{VERSION}\"\n"
            f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n'
            'readme = "README.md"\n'
        ),
    )

    with pytest.raises(InventoryError, match="does not ship it"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_required_build_input_must_be_shipped(tmp_path: pathlib.Path) -> None:
    """The core build script reads the worked example from its own package."""
    crate = "chutoro-core"
    packages, candidate = _release(tmp_path, (crate,))
    validate_archives(candidate, packages, _members(tmp_path))

    write_archive(
        packages,
        crate,
        {"sha1": COMMIT},
        extra={"x": b"y"},
        manifest=(
            f"[package]\nname = \"{crate}\"\nversion = \"{VERSION}\"\n"
            f'description = "{DESCRIPTION}"\nlicense = "{LICENSE}"\n'
        ),
    )
    with pytest.raises(InventoryError, match="build input"):
        validate_archives(candidate, packages, _members(tmp_path))


def test_a_packaged_manifest_can_be_read(tmp_path: pathlib.Path) -> None:
    """The reader returns the normalized manifest."""
    archive = write_archive(tmp_path, CRATES[0], {"sha1": COMMIT})

    manifest = packaged_manifest(archive)

    assert manifest["package"]["name"] == CRATES[0]


@given(order=st.permutations(CRATES))
def test_only_a_dependency_order_is_accepted(order: list[str]) -> None:
    """Any order but dependencies-first fails, whatever the permutation."""
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        _release(root)
        (root / "lading.toml").write_text(
            "[publish]\norder = ["
            + ", ".join(f'"{name}"' for name in order)
            + "]\n"
        )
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


def _members(root: pathlib.Path) -> dict[str, object]:
    """Index the fixture workspace members by name."""
    return {member.name: member for member in workspace_members(root)}