"""Record, check, survey, and verify a workspace release candidate.

- ``record`` describes the packaged archives, and retains them beside the record.
- ``check`` requires archives to match a record, before anything is published.
- ``survey`` asks crates.io about every crate and writes the workflow decision.
- ``reconcile`` verifies the bytes of every crate already published.
- ``verify`` downloads the published archives and compares their digests.
- ``digests`` writes the candidate's digests for lading.
- ``check-rehearsal`` requires an acceptable lading outcome for each crate.
- ``bootstrap`` selects the next unpublished crate for a manual first upload.

No command takes a credential: lading publishes, in a step of its own.
Behavioural coverage lives in
``scripts/release/tests/test_release_workspace_cli.py``.
"""

import argparse
import collections.abc as cabc
import functools
import pathlib
import sys
import time
import typing as typ

import crates_io_registry_http
import rehearsal_report
import release_bootstrap
import release_inventory
import verify_crates_io_bytes
import workspace_candidate
from release_reconcile_crates import RegistryState
from release_workspace_policy import (
    SurveyError,
    plan_publication,
    plan_rehearsal,
    verify_published,
)
from release_workspace_registry import CrateState, Registry, observe_download, survey
from workspace_candidate import Candidate, CandidateError, Expectation

EXIT_OK = 0
EXIT_REFUSED = 1


def _live_registry() -> Registry:
    """Return the allowlisted HTTP opener and real retry delay."""
    return Registry(crates_io_registry_http.default_opener, time.sleep)


def _add_package_arguments(command: argparse.ArgumentParser) -> None:
    """Add the packaged-candidate arguments shared by record and check."""
    command.add_argument("--package-directory", required=True, type=pathlib.Path)
    command.add_argument("--commit", required=True)
    command.add_argument("--tag", default="")
    command.add_argument("--workspace-root", default=pathlib.Path(), type=pathlib.Path)


def _add_survey_arguments(command: argparse.ArgumentParser) -> None:
    """Add the survey output path."""
    command.add_argument("--github-output", required=True, type=pathlib.Path)


def _add_verify_arguments(command: argparse.ArgumentParser) -> None:
    """Add the optional crate filter for verification."""
    command.add_argument(
        "--crate",
        action="append",
        default=[],
        help="verify only this crate; repeat for more",
    )


def _add_digests_arguments(command: argparse.ArgumentParser) -> None:
    """Add the digest output path."""
    command.add_argument("--output", required=True, type=pathlib.Path)


def _add_rehearsal_arguments(command: argparse.ArgumentParser) -> None:
    """Add lading's report path."""
    command.add_argument("--report", required=True, type=pathlib.Path)


def _add_bootstrap_arguments(command: argparse.ArgumentParser) -> None:
    """Add the one-crate bootstrap selection and outputs."""
    _add_package_arguments(command)
    command.add_argument("--crate", required=True)
    command.add_argument("--config", required=True, type=pathlib.Path)
    command.add_argument("--digests", required=True, type=pathlib.Path)
    command.add_argument(
        "--upload", action="store_true", help="run the upload, not just write the plan"
    )


def _add_no_arguments(_command: argparse.ArgumentParser) -> None:
    """Add nothing for a command that takes only the candidate."""


#: Every command, its help, and the arguments it adds beyond ``--candidate``.
_COMMANDS: typ.Final[tuple[tuple[str, str, cabc.Callable[[argparse.ArgumentParser], None]], ...]] = (
    ("record", "describe the packaged archives", _add_package_arguments),
    ("check", "require archives to match a record", _add_package_arguments),
    ("survey", "check crates.io and write the decision to --github-output", _add_survey_arguments),
    ("reconcile", "verify crates that are already published", _add_no_arguments),
    ("verify", "compare the published archives with a record", _add_verify_arguments),
    ("digests", "write a record's digests for lading's --expect-digests", _add_digests_arguments),
    ("check-rehearsal", "check lading's archive summary against the candidate", _add_rehearsal_arguments),
    ("bootstrap", "select the next unpublished crate for a manual upload", _add_bootstrap_arguments),
)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser for the workspace release commands."""
    parser = argparse.ArgumentParser(prog="release_workspace_cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary, add_arguments in _COMMANDS:
        command = commands.add_parser(name, help=summary)
        command.add_argument("--candidate", required=True, type=pathlib.Path)
        add_arguments(command)
    return parser


Handler = cabc.Callable[[Candidate, argparse.Namespace, "Registry"], None]


def _run(arguments: argparse.Namespace, registry: Registry) -> None:
    """Run one parsed command."""
    if arguments.command == "record":
        _record(arguments)
        return
    candidate = workspace_candidate.read_candidate(arguments.candidate)
    _HANDLERS[arguments.command](candidate, arguments, registry)


def _record(arguments: argparse.Namespace) -> None:
    """Record and retain the packaged candidate."""
    candidate = workspace_candidate.record_candidate(
        arguments.workspace_root,
        arguments.package_directory,
        Expectation(arguments.commit, arguments.tag),
    )
    release_inventory.validate_candidate(
        candidate, arguments.workspace_root, arguments.package_directory
    )
    workspace_candidate.retain_archives(
        candidate, arguments.package_directory, arguments.candidate.parent
    )
    workspace_candidate.write_candidate(candidate, arguments.candidate)


def _check(
    candidate: Candidate, arguments: argparse.Namespace, _registry: Registry
) -> None:
    """Require the archives and workspace to match the record."""
    workspace_candidate.check_candidate(
        candidate,
        arguments.package_directory,
        Expectation(arguments.commit, arguments.tag),
    )
    release_inventory.validate_candidate(
        candidate, arguments.workspace_root, arguments.package_directory
    )


def _digests(
    candidate: Candidate, arguments: argparse.Namespace, _registry: Registry
) -> None:
    """Write the candidate's digests for lading."""
    text = workspace_candidate.expected_digests(candidate)
    arguments.output.write_text(text, encoding="utf-8")


def _check_rehearsal(
    candidate: Candidate, arguments: argparse.Namespace, _registry: Registry
) -> None:
    """Check lading's archive summary against the candidate."""
    report = arguments.report.read_text(encoding="utf-8")
    rehearsal_report.check_rehearsal_report(candidate, report)


def _survey(
    candidate: Candidate, arguments: argparse.Namespace, registry: Registry
) -> None:
    """Survey crates.io and write the workflow decision."""
    _run_survey(candidate, registry, arguments.github_output)


def _reconcile(
    candidate: Candidate, _arguments: argparse.Namespace, registry: Registry
) -> None:
    """Verify every crate the registry already serves."""
    _run_reconcile(candidate, registry)


def _verify(
    candidate: Candidate, arguments: argparse.Namespace, registry: Registry
) -> None:
    """Download and compare the published archives."""
    download = functools.partial(observe_download, registry=registry)
    chosen = _select_crates(candidate, arguments.crate)
    for crate in verify_published(chosen, download):
        print(f"{crate.filename}: published bytes match {crate.sha256}")


def _select_crates(candidate: Candidate, names: list[str]) -> Candidate:
    """Return the named crates of a candidate, or the whole candidate.

    Raises
    ------
    CandidateError
        If a requested name is not part of the candidate.
    """
    if not names:
        return candidate
    unknown = sorted(set(names) - {crate.name for crate in candidate.crates})
    if unknown:
        message = f"the candidate names no crate {unknown}"
        raise CandidateError(message)
    return Candidate(
        candidate.commit,
        candidate.tag,
        tuple(crate for crate in candidate.crates if crate.name in names),
    )


def _run_reconcile(candidate: Candidate, registry: Registry) -> None:
    """Download and verify every crate the registry already serves.

    A resumed release may not trust the index's checksum alone: the archive
    must hash to the candidate's digest before publication continues.

    Raises
    ------
    SurveyError
        If a crate conflicts, is yanked, or cannot be observed or downloaded.
    """
    observed = survey(candidate, registry)
    plan_publication({name: state.state for name, state in observed.items()})
    for crate in candidate.crates:
        crate_state = observed[crate.name]
        if crate_state.state is RegistryState.ABSENT:
            continue
        if crate_state.reason:
            message = f"{crate.name}: {crate_state.reason}"
            raise SurveyError(message)
        observation = observe_download(crate, registry=registry)
        verify_crates_io_bytes.verify_observation(
            observation=observation,
            crate=crate.name,
            version=crate.version,
            expected_sha256=crate.sha256,
        )
        print(f"{crate.filename}: already published with matching bytes")


def _bootstrap(
    candidate: Candidate, arguments: argparse.Namespace, registry: Registry
) -> None:
    """Write the next-crate plan, and optionally upload it."""
    if not arguments.tag:
        message = "bootstrap requires the release tag it is verifying"
        raise CandidateError(message)
    request = release_bootstrap.BootstrapRequest(
        candidate=candidate,
        package_directory=arguments.package_directory,
        workspace_root=arguments.workspace_root,
        expectation=Expectation(arguments.commit, arguments.tag),
        requested=arguments.crate,
    )
    selected, config, digests = release_bootstrap.plan(request, registry)
    arguments.config.write_text(config, encoding="utf-8")
    arguments.digests.write_text(digests, encoding="utf-8")
    print(f"bootstrap: next crate is {selected}")
    if arguments.upload:
        upload = release_bootstrap.BootstrapUpload(
            request, arguments.config, arguments.digests
        )
        release_bootstrap.upload(upload, registry=registry)


_HANDLERS: typ.Final[dict[str, Handler]] = {
    "check": _check,
    "digests": _digests,
    "check-rehearsal": _check_rehearsal,
    "survey": _survey,
    "reconcile": _reconcile,
    "bootstrap": _bootstrap,
    "verify": _verify,
}


def _report_registry_failures(observed: cabc.Mapping[str, CrateState]) -> None:
    """Explain crates whose registry state could not be determined."""
    for name, crate_state in observed.items():
        if crate_state.reason:
            print(f"{name}: {crate_state.reason}", file=sys.stderr)


def _write_action_output(path: pathlib.Path, *, action: str, version: str) -> None:
    """Append the release decision to GitHub Actions' output file."""
    with path.open("a", encoding="utf-8") as output:
        output.write(f"action={action}\nversion={version}\n")


def _run_survey(
    candidate: Candidate, registry: Registry, github_output: pathlib.Path
) -> None:
    """Survey crates.io, report why any crate was unreadable, and plan the run.

    Raises
    ------
    SurveyError
        If observation fails or the registry refuses a tagged release.
    """
    observed = survey(candidate, registry)
    _report_registry_failures(observed)
    states = {name: crate_state.state for name, crate_state in observed.items()}
    plan = plan_publication if candidate.tag else plan_rehearsal
    action = plan(states)
    logged = {name: state.value for name, state in states.items()}
    print(f"registry states: {logged}; action: {action}")
    _write_action_output(github_output, action=action, version=candidate.version)


def main(argv: list[str] | None = None, *, registry: Registry | None = None) -> int:
    """Run one command and return its exit code.

    Parameters
    ----------
    argv
        Command-line arguments. Defaults to ``sys.argv[1:]``.
    registry
        Network boundary. Defaults to crates.io.

    Returns
    -------
    int
        ``EXIT_OK``, or ``EXIT_REFUSED`` with the reason on standard error.
    """
    arguments = build_parser().parse_args(argv)
    try:
        _run(arguments, registry or _live_registry())
    except (
        CandidateError,
        SurveyError,
        UnicodeError,
        verify_crates_io_bytes.VerificationError,
        OSError,
    ) as error:
        print(f"::error title=Release candidate::{error}", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
