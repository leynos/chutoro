"""Plan and run a one-crate manual first upload from a retained candidate.

Trusted Publishing cannot create a crate's first version: crates.io only
offers an OIDC exchange once the crate exists. This module covers that gap
without a permanent token path. It selects the next crate that crates.io does
not yet serve, writes a lading configuration restricted to that crate, and
drives the same digest-checked uploader the tagged workflow uses. The retained
candidate's digests are what authorize each archive, so a repackaged file that
differs stops the upload before Cargo runs.

The token is never read, stored, or printed here: the caller supplies it to
``make publish-crates`` in the environment, and lading redacts diagnostics.
"""

import collections.abc as cabc
import dataclasses
import functools
import pathlib
import subprocess

import release_inventory
import release_workspace_registry
import verify_crates_io_bytes
import workspace_candidate
from release_reconcile_crates import RegistryState
from release_workspace_policy import verify_published
from workspace_candidate import Candidate, CandidateError

#: The publish section the temporary configuration keeps from ``lading.toml``.
_STAGE_EXCLUDE = '["target", ".uv-cache", ".uv-tools", "tools/lading/.venv"]'


class BootstrapError(CandidateError):
    """Report a bootstrap that cannot safely start or finish."""


def select_next(
    candidate: Candidate,
    states: cabc.Mapping[str, RegistryState],
    requested: str,
) -> str:
    """Return the crate a manual bootstrap may upload next.

    A crate may be uploaded only when every earlier crate is already published
    with identical bytes and every later crate is either absent or already
    published with identical bytes. Selecting a later crate that leaves an
    earlier hole is refused; filling an earlier hole after a later crate was
    published out of order is permitted. A requested crate that already holds identical bytes is a
    verified no-op, so the documented recovery loop can be rerun from its
    first iteration.

    Raises
    ------
    BootstrapError
        If the requested crate is not the next one, or no crate is missing.

    Examples
    --------
    >>> from workspace_candidate import CrateArchive
    >>> candidate = Candidate("a" * 40, "", (
    ...     CrateArchive("core", "1.0.0", "a" * 64),
    ...     CrateArchive("cli", "1.0.0", "b" * 64),
    ... ))
    >>> select_next(candidate, {
    ...     "core": RegistryState.ABSENT,
    ...     "cli": RegistryState.ABSENT,
    ... }, "core")
    'core'
    """
    order = [crate.name for crate in candidate.crates]
    _require_usable_states(order, states)
    if states.get(requested) is RegistryState.IDENTICAL:
        position = order.index(requested)
        _require_published_prefix(order[:position], states)
        _require_unpublished_suffix(order[position + 1 :], states)
        return requested
    selected = _next_absent(order, states)
    _require_requested(requested, selected)
    position = order.index(selected)
    _require_published_prefix(order[:position], states)
    _require_unpublished_suffix(order[position + 1 :], states)
    return selected


def _require_usable_states(
    order: list[str], states: cabc.Mapping[str, RegistryState]
) -> None:
    """Refuse any state that is neither absent nor identical."""
    for name in order:
        state = states.get(name)
        if state not in {RegistryState.ABSENT, RegistryState.IDENTICAL}:
            message = f"{name} is {_state_name(state)}, not absent"
            raise BootstrapError(message)


def _state_name(state: RegistryState | None) -> str:
    """Name a state for a refusal message."""
    return state.value if state else "unknown"


def _next_absent(
    order: list[str], states: cabc.Mapping[str, RegistryState]
) -> str:
    """Return the first crate the registry does not hold."""
    missing = [name for name in order if states.get(name) is RegistryState.ABSENT]
    if not missing:
        message = "every crate in the candidate is already published"
        raise BootstrapError(message)
    return missing[0]


def _require_requested(requested: str, selected: str) -> None:
    """Refuse an explicit selection that skips the next crate."""
    if requested != selected:
        message = f"the next crate to publish is {selected!r}, not {requested!r}"
        raise BootstrapError(message)


def _require_published_prefix(
    earlier: list[str], states: cabc.Mapping[str, RegistryState]
) -> None:
    """Require every earlier crate to hold identical bytes."""
    for name in earlier:
        if states.get(name) is not RegistryState.IDENTICAL:
            message = f"{name} must already be published with identical bytes"
            raise BootstrapError(message)


def _require_unpublished_suffix(
    later: list[str], states: cabc.Mapping[str, RegistryState]
) -> None:
    """Require every later crate to be absent or identical."""
    for name in later:
        state = states.get(name)
        if state not in {RegistryState.ABSENT, RegistryState.IDENTICAL}:
            message = f"{name} is {_state_name(state)}, not absent"
            raise BootstrapError(message)


def config_text(candidate: Candidate, selected: str) -> str:
    """Render a lading configuration that publishes exactly one crate.

    Examples
    --------
    >>> from workspace_candidate import CrateArchive
    >>> candidate = Candidate("a" * 40, "", (
    ...     CrateArchive("core", "1.0.0", "a" * 64),
    ...     CrateArchive("cli", "1.0.0", "b" * 64),
    ... ))
    >>> print(config_text(candidate, "core"))
    [publish]
    order = ["core"]
    exclude = ["cli"]
    strip_patches = "per-crate"
    stage_exclude = ["target", ".uv-cache", ".uv-tools", "tools/lading/.venv"]
    <BLANKLINE>
    [preflight]
    unit_tests_only = true
    <BLANKLINE>
    """
    others = [crate.name for crate in candidate.crates if crate.name != selected]
    excluded = ", ".join(f'"{name}"' for name in others)
    return (
        "[publish]\n"
        f'order = ["{selected}"]\n'
        f"exclude = [{excluded}]\n"
        'strip_patches = "per-crate"\n'
        f"stage_exclude = {_STAGE_EXCLUDE}\n"
        "\n"
        "[preflight]\n"
        "unit_tests_only = true\n"
    )


def filtered_digests(candidate: Candidate, selected: str) -> str:
    """Return the selected crate's digest line for ``--expect-digests``.

    Examples
    --------
    >>> from workspace_candidate import CrateArchive
    >>> crate = CrateArchive("core", "1.0.0", "ab" * 32)
    >>> print(filtered_digests(Candidate("a" * 40, "", (crate,)), "core"), end="")
    abababababababababababababababababababababababababababababababab  core-1.0.0.crate
    """
    return workspace_candidate.expected_digests(
        Candidate(
            candidate.commit,
            candidate.tag,
            tuple(crate for crate in candidate.crates if crate.name == selected),
        )
    )


@dataclasses.dataclass(frozen=True, slots=True)
class BootstrapRequest:
    """Name the candidate, the intended release, and the crate to upload."""

    candidate: Candidate
    package_directory: pathlib.Path
    workspace_root: pathlib.Path
    expectation: workspace_candidate.Expectation
    requested: str


@dataclasses.dataclass(frozen=True, slots=True)
class BootstrapUpload:
    """Carry a planned bootstrap and its two output files."""

    request: BootstrapRequest
    config: pathlib.Path
    digests: pathlib.Path


def plan(
    request: BootstrapRequest, registry: release_workspace_registry.Registry
) -> tuple[str, str, str]:
    """Verify the candidate, survey crates.io, and render the upload plan.

    Returns
    -------
    tuple[str, str, str]
        The selected crate, its lading configuration, and its digest line.

    Raises
    ------
    CandidateError
        If the retained archives no longer match their record or workspace.
    BootstrapError
        If the registry does not permit this crate to go next.
    """
    candidate = request.candidate
    workspace_candidate.check_candidate(
        candidate, request.package_directory, request.expectation
    )
    release_inventory.validate_candidate(
        candidate, request.workspace_root, request.package_directory
    )
    observed = release_workspace_registry.survey(candidate, registry)
    _report_unreadable(observed)
    selected = select_next(
        candidate,
        {name: crate_state.state for name, crate_state in observed.items()},
        request.requested,
    )
    return selected, config_text(candidate, selected), filtered_digests(
        candidate, selected
    )


def _report_unreadable(
    observed: cabc.Mapping[str, release_workspace_registry.CrateState],
) -> None:
    """Refuse a survey that could not read a crate's state."""
    for name, crate_state in observed.items():
        if crate_state.reason:
            message = f"{name}: {crate_state.reason}"
            raise BootstrapError(message)


def _make_command(upload: BootstrapUpload, digests: pathlib.Path) -> list[str]:
    """Render the upload command with an absolute workspace root.

    ``make -C`` changes directory before the recipe runs, so a relative root
    would otherwise reach lading as ``root/root``.
    """
    root = upload.request.workspace_root.resolve()
    digests_path = digests.resolve()
    return [
        "make",
        "-C",
        str(root),
        "publish-crates",
        f"EXPECTED_DIGESTS={digests_path}",
        f"WORKSPACE_ROOT={root}",
        "LADING_DIRTY_FLAG=--no-forbid-dirty",
    ]


def _run_make(upload: BootstrapUpload, digests: pathlib.Path) -> None:
    """Publish the selected crate with the installed lading tool."""
    subprocess.run(_make_command(upload, digests), check=True)


def _worktree_status(root: pathlib.Path) -> str:
    """Return the tracked changes in ``root``, if Git can report them.

    Raises
    ------
    BootstrapError
        If Git cannot report the status, so a dirty tree is never assumed.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        message = f"git could not report the workspace status: {error}"
        raise BootstrapError(message) from error
    return result.stdout


def upload(
    upload: BootstrapUpload,
    *,
    registry: release_workspace_registry.Registry,
    status: cabc.Callable[[pathlib.Path], str] = _worktree_status,
    publish: cabc.Callable[[BootstrapUpload, pathlib.Path], None] = _run_make,
) -> None:
    """Install the temporary configuration, upload one crate, and restore it.

    The working tree must be clean before the configuration is replaced, so
    the only difference lading stages is ``lading.toml``. Every archive still
    has to match the retained candidate's digest, and the published crate is
    downloaded and compared before the report succeeds.

    Raises
    ------
    BootstrapError
        If the tree is dirty, the upload fails, or the published bytes differ.
    """
    _require_clean(upload.request.workspace_root, status)
    original = upload.request.workspace_root / "lading.toml"
    backup = upload.config.with_name("lading.toml.original")
    backup.write_text(original.read_text(encoding="utf-8"), encoding="utf-8")
    try:
        _install_config(upload, original, status)
        _run_upload(upload, publish)
    finally:
        original.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
        backup.unlink(missing_ok=True)
    _verify_upload(upload, registry)


def _require_clean(
    root: pathlib.Path, status: cabc.Callable[[pathlib.Path], str]
) -> None:
    """Require the workspace to have no tracked changes."""
    if status(root).strip():
        message = "the workspace has tracked changes; commit or discard them first"
        raise BootstrapError(message)


def _install_config(
    upload: BootstrapUpload,
    original: pathlib.Path,
    status: cabc.Callable[[pathlib.Path], str],
) -> None:
    """Replace ``lading.toml`` and prove it is the only tracked change."""
    original.write_text(upload.config.read_text(encoding="utf-8"), encoding="utf-8")
    changed = status(upload.request.workspace_root).strip()
    if changed != "M lading.toml":
        message = f"the only permitted change is lading.toml, saw {changed!r}"
        raise BootstrapError(message)


def _run_upload(
    upload: BootstrapUpload,
    publish: cabc.Callable[[BootstrapUpload, pathlib.Path], None],
) -> None:
    """Run the uploader, reporting its exit status without command output."""
    try:
        publish(upload, upload.digests)
    except subprocess.CalledProcessError as error:
        message = f"the upload failed with exit code {error.returncode}"
        raise BootstrapError(message) from error


def _verify_upload(
    upload: BootstrapUpload, registry: release_workspace_registry.Registry
) -> None:
    """Download the uploaded crate and compare its digest."""
    candidate = upload.request.candidate
    chosen = Candidate(
        candidate.commit,
        candidate.tag,
        tuple(
            crate
            for crate in candidate.crates
            if crate.name == upload.request.requested
        ),
    )
    download = functools.partial(
        release_workspace_registry.observe_download, registry=registry
    )
    try:
        for crate in verify_published(chosen, download):
            print(f"{crate.filename}: published bytes match {crate.sha256}")
    except verify_crates_io_bytes.VerificationError as error:
        message = f"the registry does not serve the uploaded bytes: {error}"
        raise BootstrapError(message) from error