"""Plan workspace publication and check archive identity from observed facts.

These operations consume registry states or typed download observations. The
caller supplies the observation function, so the release rules do not know how
a download is performed or how results are reported.
"""

import collections.abc as cabc

import release_reconcile_crates
import verify_crates_io_bytes
from release_reconcile_crates import RegistryState
from verify_crates_io_bytes import DownloadObservation
from workspace_candidate import Candidate, CrateArchive

PUBLISH = "publish"
SKIP = "skip"


class SurveyError(RuntimeError):
    """Report a registry state that does not permit the release."""


def plan_publication(states: cabc.Mapping[str, RegistryState]) -> str:
    """Return whether a workspace still has a crate to publish.

    Parameters
    ----------
    states
        Registry state of every crate, by name.

    Returns
    -------
    str
        ``publish`` when any crate is absent, so an interrupted release
        resumes, or ``skip`` when every crate is already published.

    Raises
    ------
    SurveyError
        If any crate conflicts, is yanked, or could not be observed.

    Examples
    --------
    >>> plan_publication({"a": RegistryState.IDENTICAL, "b": RegistryState.ABSENT})
    'publish'
    >>> plan_publication({"a": RegistryState.IDENTICAL})
    'skip'
    """
    refused = {
        name: state.value
        for name, state in states.items()
        if release_reconcile_crates.plan_crates_action(state) == "fail"
    }
    if refused:
        message = f"the registry does not permit this release: {refused}"
        raise SurveyError(message)
    return PUBLISH if RegistryState.ABSENT in states.values() else SKIP


def plan_rehearsal(states: cabc.Mapping[str, RegistryState]) -> str:
    """Return whether a release of this workspace can be rehearsed.

    A pull request usually carries the last published version with newer
    content, which is a conflict a release would refuse. There is no release to
    rehearse then. A known conflict or yanked version returns ``skip``.

    Raises
    ------
    SurveyError
        If the state of any crate could not be determined.

    Examples
    --------
    >>> plan_rehearsal({"a": RegistryState.CONFLICT, "b": RegistryState.CONFLICT})
    'skip'
    >>> plan_rehearsal({"a": RegistryState.ABSENT, "b": RegistryState.ABSENT})
    'publish'
    """
    observed = set(states.values())
    known_refusals = {RegistryState.CONFLICT, RegistryState.YANKED}
    if known_refusals & observed and RegistryState.INDETERMINATE not in observed:
        return SKIP
    return plan_publication(states)


def verify_published(
    candidate: Candidate,
    observe_download: cabc.Callable[[CrateArchive], DownloadObservation],
) -> cabc.Iterator[CrateArchive]:
    """Verify each recorded digest against the injected archive observations.

    For example, when the first archive matches and the second differs,
    the caller receives the first archive before verification raises.

    Yields
    ------
    CrateArchive
        Each verified crate, in candidate order.

    Raises
    ------
    verify_crates_io_bytes.VerificationError
        If an archive download fails or yields absence, uncertainty or a mismatch.
    """
    for crate in candidate.crates:
        observation = observe_download(crate)
        verify_crates_io_bytes.verify_observation(
            observation=observation,
            crate=crate.name,
            version=crate.version,
            expected_sha256=crate.sha256,
        )
        yield crate
