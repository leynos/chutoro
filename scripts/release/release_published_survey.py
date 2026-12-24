"""Find the newest published release for the scheduled fresh-consumer check.

The check must tell "nothing is published yet" apart from "crates.io could not
be read", so only the registry's absence answer counts as unpublished. The
crates are those ``lading.toml`` publishes. Nothing here takes a credential.

Behavioural coverage lives in
``scripts/release/tests/test_release_published_survey.py``.
"""

import argparse
import http.client
import pathlib
import re
import sys
import typing as typ
import urllib.parse

import crates_io_registry_http
import crates_io_transport_http
import release_crates_io_adapter
import release_registry_response
import workspace_candidate
from release_reconcile_crates import RegistryAbsent, RegistryVersionHistory

#: The version shape a release tag may name. The result becomes a Git ref and a
#: shell argument, so anything else is refused.
_VERSION: typ.Final[re.Pattern[str]] = re.compile(
    r"[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?"
)


class PublishedSurveyError(RuntimeError):
    """Report that the registry gave no usable answer."""


def published_versions(
    opener: crates_io_transport_http.Opener, crate: str
) -> tuple[str, ...]:
    """Return the versions of ``crate`` that crates.io serves and has not yanked.

    Parameters
    ----------
    opener
        Opener for the allowlisted registry boundary.
    crate
        Crate name.

    Returns
    -------
    tuple[str, ...]
        Every unyanked version; empty when the crate was never published.

    Raises
    ------
    PublishedSurveyError
        If the answer is neither absence nor a complete version history.
    """
    url = (
        f"{crates_io_transport_http.REGISTRY_API}/crates/"
        f"{urllib.parse.quote(crate, safe='-_')}"
    )
    request = crates_io_registry_http.build_request(
        url, headers=release_crates_io_adapter.required_headers()
    )
    status, body = crates_io_transport_http.request_bytes(
        opener, request, timeout=crates_io_transport_http.PROBE_TIMEOUT_SECONDS
    )
    observation = release_registry_response.observe_registry_response(
        status, body.decode("utf-8")
    )
    match observation:
        case RegistryAbsent():
            return ()
        case RegistryVersionHistory(records=records):
            return tuple(record.num for record in records if not record.is_yanked)
        case _:
            message = f"{crate}: crates.io answered {status} with no version history"
            raise PublishedSurveyError(message)


def _precedence(version: str) -> tuple[object, ...]:
    """Return a sort key that follows Semantic Versioning precedence.

    Examples
    --------
    >>> _precedence("1.0.0-rc.2") < _precedence("1.0.0-rc.10") < _precedence("1.0.0")
    True
    """
    core, _, prerelease = version.partition("-")
    identifiers = tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in prerelease.split(".")
    )
    return (tuple(map(int, core.split("."))), not prerelease, identifiers)


def latest_published(
    opener: crates_io_transport_http.Opener, crates: tuple[str, ...]
) -> str | None:
    """Return the newest version any of ``crates`` has published, if any.

    A version only some crates hold is still returned, so that the consumer
    check fails on the incomplete release.

    Raises
    ------
    PublishedSurveyError
        If a registry answer is unusable, or names a malformed version.
    """
    versions = {
        version for crate in crates for version in published_versions(opener, crate)
    }
    for version in versions:
        if _VERSION.fullmatch(version) is None:
            message = f"crates.io lists an unexpected version: {version!r}"
            raise PublishedSurveyError(message)
    return max(versions, key=_precedence, default=None)


def _parser() -> argparse.ArgumentParser:
    """Build the survey's parser."""
    parser = argparse.ArgumentParser(prog="release_published_survey")
    parser.add_argument("--workspace-root", default=pathlib.Path(), type=pathlib.Path)
    parser.add_argument("--github-output", required=True, type=pathlib.Path)
    return parser


def main(
    argv: list[str] | None = None,
    *,
    opener: crates_io_transport_http.Opener | None = None,
) -> int:
    """Write ``version=<latest>``, or an empty version when nothing is published.

    Returns
    -------
    int
        Zero for a published or unpublished answer, one when the registry or
        the workspace could not be read.
    """
    arguments = _parser().parse_args(argv)
    try:
        crates = workspace_candidate.publish_order(arguments.workspace_root)
        version = latest_published(
            opener or crates_io_registry_http.default_opener, crates
        )
        with arguments.github_output.open("a", encoding="utf-8") as output:
            output.write(f"version={version or ''}\n")
    except (
        PublishedSurveyError,
        release_registry_response.RegistryResponseError,
        workspace_candidate.CandidateError,
        http.client.HTTPException,
        UnicodeError,
        OSError,
    ) as error:
        print(f"::error title=Fresh consumer::{error}", file=sys.stderr)
        return 1
    if version is None:
        names = ", ".join(crates)
        print(
            "::notice title=Fresh consumer skipped::"
            f"no version of {names} is published on crates.io"
        )
    else:
        print(f"fresh consumer: the newest published version is {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
