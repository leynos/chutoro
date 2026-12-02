"""Observe crates.io versions and archives for workspace release decisions.

Registry reads use the same allowlist and archive retry policy as the separate
transport CLI. Return typed observations to the workspace policy without
writing files or reporting command output.
"""

import dataclasses
import http.client

import crates_io_transport_http
import release_crates_io_adapter
import release_reconcile_crates
import release_registry_response
from release_reconcile_crates import RegistryState
from verify_crates_io_bytes import DownloadObservation, VerificationError
from workspace_candidate import Candidate, CrateArchive


@dataclasses.dataclass(frozen=True, slots=True)
class Registry:
    """Carry the allowlisted opener and injected retry delay."""

    opener: crates_io_transport_http.Opener
    sleeper: crates_io_transport_http.Sleeper


@dataclasses.dataclass(frozen=True, slots=True)
class CrateState:
    """Carry what crates.io holds for one crate, and why when it is unknown.

    ``reason`` is empty unless the registry could not be read; the command
    boundary reports it, so observation itself writes nothing.
    """

    state: RegistryState
    reason: str = ""


def observe_state(crate: CrateArchive, registry: Registry) -> CrateState:
    """Classify what crates.io holds for one crate.

    For example, a registry response with invalid UTF-8 produces an
    indeterminate state. The returned reason explains the unreadable body
    so a caller can report it and refuse to publish.
    """
    try:
        status, body = crates_io_transport_http.probe_response(
            registry.opener, crate.name, crate.version
        )
    except (OSError, http.client.HTTPException) as error:
        reason = f"the registry probe failed: {error}"
        return CrateState(RegistryState.INDETERMINATE, reason)
    try:
        observation = release_registry_response.observe_registry_response(
            status, body.decode("utf-8")
        )
    except (UnicodeError, release_registry_response.RegistryResponseError) as error:
        reason = f"unreadable registry answer: {error}"
        return CrateState(RegistryState.INDETERMINATE, reason)
    return CrateState(
        release_reconcile_crates.classify_registry_state(
            observation, version=crate.version, intended_sha256=crate.sha256
        )
    )


def survey(candidate: Candidate, registry: Registry) -> dict[str, CrateState]:
    """Observe what crates.io holds for every crate in the candidate.

    For a release that stopped between crates, the result may contain an
    identical first archive and an absent second archive.

    Returns
    -------
    dict[str, CrateState]
        Each crate's state, and the reason for any that could not be read.
    """
    return {crate.name: observe_state(crate, registry) for crate in candidate.crates}



def observe_download(crate: CrateArchive, *, registry: Registry) -> DownloadObservation:
    """Observe an archive using the shared bounded polling policy.

    For example, a final HTTP 404 produces an absent observation. A poll
    that ends without a response raises a verification error with its cause.
    """
    result = crates_io_transport_http.poll_published_archive(
        registry.opener, crate.name, crate.version, registry.sleeper
    )
    if result.response is None:
        message = f"{crate.filename}: the download returned no HTTP response"
        if result.last_error is not None:
            message = f"{message}: {result.last_error}"
        raise VerificationError(message) from result.last_error
    status, body = result.response
    return release_crates_io_adapter.observe_download_bytes(status, body)
