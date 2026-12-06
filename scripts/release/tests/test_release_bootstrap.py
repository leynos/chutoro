"""Specify the one-crate manual bootstrap for the first crates.io upload."""

import dataclasses
import json
import pathlib
import subprocess
import typing as typ

import pytest
from crates_io_transport_support import FakeOpener, FakeResponse, missing_response
from hypothesis import given
from hypothesis import strategies as st
from release_bootstrap import (
    BootstrapError,
    BootstrapRequest,
    BootstrapUpload,
    _make_command,
    config_text,
    filtered_digests,
    plan,
    select_next,
    upload,
)
from release_reconcile_crates import RegistryState
from release_workspace_cli import EXIT_OK, EXIT_REFUSED, main
from release_workspace_registry import Registry
from workspace_candidate import Candidate, CrateArchive, Expectation, record_candidate
from workspace_candidate_support import COMMIT, CRATES, VERSION, write_release

TAGGED = Expectation(COMMIT, f"v{VERSION}")
TAG = f"v{VERSION}"
ALL_ABSENT = dict.fromkeys(CRATES, RegistryState.ABSENT)


def _candidate_of(*names: str) -> Candidate:
    """Return a candidate whose archives are named by ``names``."""
    return Candidate(
        COMMIT,
        "",
        tuple(CrateArchive(name, VERSION, "a" * 64) for name in names),
    )


def _candidate(root: pathlib.Path) -> tuple[pathlib.Path, Candidate]:
    """Return a packaged fixture workspace and its recorded candidate."""
    packages = write_release(root)
    return packages, record_candidate(root, packages, TAGGED)


def _registry(*outcomes: FakeResponse | BaseException) -> Registry:
    """Return a registry driven by queued outcomes."""
    return Registry(FakeOpener(*outcomes), lambda _delay: None)


def _published(crate: CrateArchive, directory: pathlib.Path) -> FakeResponse:
    """Return crates.io serving the candidate's archive bytes."""
    return FakeResponse(200, (directory / crate.filename).read_bytes())


def _absent() -> BaseException:
    """Return crates.io's answer for a version that does not exist."""
    return missing_response("https://crates.io/api/v1/crates/wireframe/1", b"{}")


def _request(
    root: pathlib.Path,
    packages: pathlib.Path,
    candidate: Candidate,
    requested: str = CRATES[0],
) -> BootstrapRequest:
    """Return the request one fixture bootstrap acts on."""
    return BootstrapRequest(candidate, packages, root, TAGGED, requested)


def _prepared_upload(
    root: pathlib.Path,
    packages: pathlib.Path,
    candidate: Candidate,
    requested: str = CRATES[0],
) -> BootstrapUpload:
    """Write a plan's two files and return the upload that consumes them."""
    request = _request(root, packages, candidate, requested)
    config = root / "lading.bootstrap.toml"
    digests = root / "expected-digests"
    config.write_text(config_text(candidate, requested), encoding="utf-8")
    digests.write_text(filtered_digests(candidate, requested), encoding="utf-8")
    return BootstrapUpload(request, config, digests)


def _record_file(root: pathlib.Path, candidate: Candidate) -> pathlib.Path:
    """Write a retained candidate record and return its path."""
    record = root / "retained" / "candidate.json"
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "commit": candidate.commit,
                "tag": candidate.tag,
                "crates": [dataclasses.asdict(crate) for crate in candidate.crates],
            }
        ),
        encoding="utf-8",
    )
    return record


@dataclasses.dataclass(frozen=True, slots=True)
class _Invocation:
    """Describe one bootstrap command-line invocation."""

    record: pathlib.Path
    packages: pathlib.Path
    root: pathlib.Path
    crate: str = CRATES[0]
    commit: str = COMMIT
    tag: str = TAG
    name: str = "config"


def _bootstrap_args(invocation: _Invocation) -> list[str]:
    """Build the arguments the bootstrap command takes."""
    return [
        "bootstrap",
        "--candidate", str(invocation.record),
        "--package-directory", str(invocation.packages),
        "--workspace-root", str(invocation.root),
        "--commit", invocation.commit,
        "--tag", invocation.tag,
        "--crate", invocation.crate,
        "--config", str(invocation.root / f"{invocation.name}-config"),
        "--digests", str(invocation.root / f"{invocation.name}-digests"),
    ]


def test_the_first_absent_crate_is_next() -> None:
    """A first publication starts at the first crate in order."""
    assert select_next(_candidate_of(*CRATES), ALL_ABSENT, CRATES[0]) == CRATES[0]


def test_a_later_crate_cannot_skip_an_absent_dependency() -> None:
    """Selecting a dependant first would leave a hole in the release."""
    with pytest.raises(BootstrapError, match="next crate"):
        select_next(_candidate_of(*CRATES), ALL_ABSENT, CRATES[1])


def test_an_interrupted_bootstrap_resumes_at_the_next_crate() -> None:
    """A published first crate lets the second go next."""
    states = {CRATES[0]: RegistryState.IDENTICAL, CRATES[1]: RegistryState.ABSENT}

    assert select_next(_candidate_of(*CRATES), states, CRATES[1]) == CRATES[1]


def test_a_conflicting_later_crate_stops_the_bootstrap() -> None:
    """A crate with other bytes must never be skipped as if it were fine."""
    states = {CRATES[0]: RegistryState.IDENTICAL, CRATES[1]: RegistryState.CONFLICT}

    with pytest.raises(BootstrapError, match="not absent"):
        select_next(_candidate_of(*CRATES), states, CRATES[1])


def test_a_published_requested_crate_is_a_verified_no_op() -> None:
    """The recovery loop may start again at a crate that already matches."""
    states = {CRATES[0]: RegistryState.IDENTICAL, CRATES[1]: RegistryState.ABSENT}

    assert select_next(_candidate_of(*CRATES), states, CRATES[0]) == CRATES[0]


def test_a_published_later_crate_does_not_block_an_earlier_gap() -> None:
    """Filling an earlier hole is permitted after an out-of-order publication."""
    states = {CRATES[0]: RegistryState.ABSENT, CRATES[1]: RegistryState.IDENTICAL}

    assert select_next(_candidate_of(*CRATES), states, CRATES[0]) == CRATES[0]


def test_a_published_requested_crate_cannot_skip_an_absent_predecessor() -> None:
    """A no-op for a later crate would still leave an earlier hole."""
    states = {CRATES[0]: RegistryState.ABSENT, CRATES[1]: RegistryState.IDENTICAL}

    with pytest.raises(BootstrapError, match="must already be published"):
        select_next(_candidate_of(*CRATES), states, CRATES[1])


def _expected_selection(
    states: dict[str, RegistryState], requested: str
) -> str | None:
    """Return the crate the registry permits, or ``None`` for a refusal."""
    if not all(
        state in {RegistryState.ABSENT, RegistryState.IDENTICAL}
        for state in states.values()
    ):
        return None
    if states[requested] is RegistryState.IDENTICAL:
        return _published_prefix_noop(states, requested)
    absent = [name for name in CRATES if states[name] is RegistryState.ABSENT]
    if absent[:1] != [requested]:
        return None
    return _published_prefix_noop(states, requested)


def _published_prefix_noop(
    states: dict[str, RegistryState], requested: str
) -> str | None:
    """Return the request when every earlier crate already matches."""
    earlier = CRATES[: CRATES.index(requested)]
    if all(states[name] is RegistryState.IDENTICAL for name in earlier):
        return requested
    return None


@given(
    states=st.lists(
        st.sampled_from(list(RegistryState)), min_size=len(CRATES), max_size=len(CRATES)
    ),
    requested=st.sampled_from(CRATES),
)
def test_select_next_matches_every_registry_assignment(
    states: list[RegistryState], requested: str
) -> None:
    """Every assignment of states selects the same crate an oracle permits."""
    named = dict(zip(CRATES, states, strict=True))
    permitted = _expected_selection(named, requested)

    if permitted is None:
        with pytest.raises(BootstrapError):
            select_next(_candidate_of(*CRATES), named, requested)
    else:
        assert select_next(_candidate_of(*CRATES), named, requested) == permitted


def test_a_completed_release_no_ops_every_requested_crate() -> None:
    """Nothing is left to upload once every crate is published."""
    states = dict.fromkeys(CRATES, RegistryState.IDENTICAL)

    for name in CRATES:
        assert select_next(_candidate_of(*CRATES), states, name) == name


def test_the_config_publishes_only_the_selected_crate() -> None:
    """The temporary configuration excludes every sibling."""
    rendered = config_text(_candidate_of(*CRATES), CRATES[0])

    assert 'order = ["wireframe"]' in rendered
    assert 'exclude = ["wireframe_testing"]' in rendered


def test_the_digests_name_only_the_selected_crate() -> None:
    """lading refuses a file that does not cover exactly its publish set."""
    lines = filtered_digests(_candidate_of(*CRATES), CRATES[0]).splitlines()

    assert lines == [f"{'a' * 64}  {CRATES[0]}-{VERSION}.crate"]


def test_planning_selects_the_next_crate_and_its_files(
    tmp_path: pathlib.Path,
) -> None:
    """A survey of absent crates plans the first archive."""
    packages, candidate = _candidate(tmp_path)

    selected, config, digests = plan(
        _request(tmp_path, packages, candidate),
        _registry(_absent(), _absent()),
    )

    assert selected == CRATES[0]
    assert f'order = ["{CRATES[0]}"]' in config
    assert digests.startswith(candidate.crates[0].sha256)


def test_planning_refuses_an_unreadable_registry(tmp_path: pathlib.Path) -> None:
    """An unreadable state is reported before any file is written."""
    packages, candidate = _candidate(tmp_path)

    with pytest.raises(BootstrapError, match="unreadable"):
        plan(
            _request(tmp_path, packages, candidate),
            _registry(_absent(), FakeResponse(200, b"[]")),
        )


def test_the_upload_command_resolves_a_relative_workspace_root(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make changes directory, so a relative root must not reach lading."""
    packages, candidate = _candidate(tmp_path)
    prepared = _prepared_upload(tmp_path, packages, candidate)
    monkeypatch.chdir(tmp_path)
    relative = BootstrapRequest(
        candidate,
        packages,
        pathlib.Path("."),
        TAGGED,
        CRATES[0],
    )
    upload = BootstrapUpload(relative, prepared.config, prepared.digests)

    command = _make_command(upload, prepared.digests)

    root = str(tmp_path.resolve())
    assert command[command.index("-C") + 1] == root
    assert f"WORKSPACE_ROOT={root}" in command
    assert f"EXPECTED_DIGESTS={tmp_path.resolve() / 'expected-digests'}" in command


def test_the_configuration_is_restored_after_a_successful_upload(
    tmp_path: pathlib.Path,
) -> None:
    """A bootstrap leaves the reviewed lading.toml exactly as it found it."""
    packages, candidate = _candidate(tmp_path)
    original = (tmp_path / "lading.toml").read_text(encoding="utf-8")
    prepared = _prepared_upload(tmp_path, packages, candidate)
    seen: list[str] = []

    def publish(actual: BootstrapUpload, _digests: pathlib.Path) -> None:
        """Record the configuration lading would have read."""
        seen.append((actual.request.workspace_root / "lading.toml").read_text())

    upload(
        prepared,
        registry=_registry(_published(candidate.crates[0], packages)),
        status=_status_reader(tmp_path),
        publish=publish,
    )

    assert seen == [config_text(candidate, CRATES[0])]
    assert (tmp_path / "lading.toml").read_text(encoding="utf-8") == original


def test_a_dirty_workspace_stops_before_the_configuration_changes(
    tmp_path: pathlib.Path,
) -> None:
    """Unreviewed changes must not become part of a staged release."""
    packages, candidate = _candidate(tmp_path)
    original = (tmp_path / "lading.toml").read_text(encoding="utf-8")
    prepared = _prepared_upload(tmp_path, packages, candidate)

    with pytest.raises(BootstrapError, match="tracked changes"):
        upload(
            prepared,
            registry=_registry(),
            status=lambda _root: " M src/lib.rs\n",
            publish=lambda _upload, _digests: None,
        )

    assert (tmp_path / "lading.toml").read_text(encoding="utf-8") == original


def test_a_failed_upload_restores_the_configuration_and_reports_the_failure(
    tmp_path: pathlib.Path,
) -> None:
    """A rejected upload is reported without leaking command output."""
    packages, candidate = _candidate(tmp_path)
    original = (tmp_path / "lading.toml").read_text(encoding="utf-8")
    prepared = _prepared_upload(tmp_path, packages, candidate)

    def publish(_upload: BootstrapUpload, _digests: pathlib.Path) -> None:
        """Fail as a rejected registry upload would."""
        raise subprocess.CalledProcessError(7, ["make"])

    with pytest.raises(BootstrapError, match="exit code 7"):
        upload(
            prepared,
            registry=_registry(),
            status=_status_reader(tmp_path),
            publish=publish,
        )

    assert (tmp_path / "lading.toml").read_text(encoding="utf-8") == original


def test_bytes_that_differ_after_upload_fail_the_bootstrap(
    tmp_path: pathlib.Path,
) -> None:
    """A successful command is not enough: the registry must serve the bytes."""
    packages, candidate = _candidate(tmp_path)
    prepared = _prepared_upload(tmp_path, packages, candidate)

    def publish(_upload: BootstrapUpload, _digests: pathlib.Path) -> None:
        """Succeed, leaving the registry's response to decide."""

    with pytest.raises(BootstrapError, match="does not serve"):
        upload(
            prepared,
            registry=_registry(FakeResponse(200, b"different")),
            status=_status_reader(tmp_path),
            publish=publish,
        )


def test_the_bootstrap_command_writes_a_plan_without_a_token(
    tmp_path: pathlib.Path,
) -> None:
    """Planning is read-only apart from its two output files."""
    packages, candidate = _candidate(tmp_path)
    record = _record_file(tmp_path, candidate)

    result = main(
        _bootstrap_args(_Invocation(record, packages, tmp_path)),
        registry=_registry(_absent(), _absent()),
    )

    assert result == EXIT_OK
    config = (tmp_path / "config-config").read_text()
    assert f'order = ["{CRATES[0]}"]' in config
    assert (tmp_path / "config-digests").read_text().startswith(
        candidate.crates[0].sha256
    )


def test_the_bootstrap_command_refuses_another_commit(
    tmp_path: pathlib.Path,
) -> None:
    """A retained candidate must belong to the commit being bootstrapped."""
    packages, candidate = _candidate(tmp_path)
    record = _record_file(tmp_path, candidate)

    result = main(
        _bootstrap_args(_Invocation(record, packages, tmp_path, commit="f" * 40)),
        registry=_registry(),
    )

    assert result == EXIT_REFUSED
    assert not (tmp_path / "config-config").exists()


def test_the_bootstrap_command_requires_a_release_tag(
    tmp_path: pathlib.Path,
) -> None:
    """An untagged rehearsal record cannot authorize a first upload."""
    packages, candidate = _candidate(tmp_path)
    record = _record_file(tmp_path, candidate)

    result = main(
        _bootstrap_args(_Invocation(record, packages, tmp_path, tag="")),
        registry=_registry(),
    )

    assert result == EXIT_REFUSED
    assert not (tmp_path / "config-config").exists()


def test_the_bootstrap_command_refuses_a_later_crate(
    tmp_path: pathlib.Path,
) -> None:
    """An explicit selection that skips a crate is refused."""
    packages, candidate = _candidate(tmp_path)
    record = _record_file(tmp_path, candidate)

    result = main(
        _bootstrap_args(_Invocation(record, packages, tmp_path, crate=CRATES[1])),
        registry=_registry(_absent(), _absent()),
    )

    assert result == EXIT_REFUSED
    assert not (tmp_path / "config-config").exists()


def _status_reader(root: pathlib.Path) -> typ.Callable[[pathlib.Path], str]:
    """Report a clean tree until the bootstrap installs its configuration."""
    original = (root / "lading.toml").read_text(encoding="utf-8")

    def status(_root: pathlib.Path) -> str:
        """Return the one change the bootstrap is allowed to make."""
        current = (root / "lading.toml").read_text(encoding="utf-8")
        return "" if current == original else "M lading.toml"

    return status