"""Specify the one-crate manual bootstrap for the first crates.io upload."""

import dataclasses
import json
import pathlib
import subprocess
import typing as typ

import pytest
from crates_io_transport_support import FakeOpener, FakeResponse, missing_response
from release_bootstrap import (
    BootstrapError,
    BootstrapPaths,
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
STATES = [RegistryState.ABSENT for _ in CRATES]
ALL_ABSENT = dict(zip(CRATES, STATES, strict=True))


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


def test_the_first_absent_crate_is_next(tmp_path: pathlib.Path) -> None:
    """A first publication starts at the first crate in order."""
    assert select_next(Candidate(COMMIT, "", (
        CrateArchive(CRATES[0], VERSION, "a" * 64),
        CrateArchive(CRATES[1], VERSION, "b" * 64),
    )), ALL_ABSENT, CRATES[0]) == CRATES[0]


def test_a_later_crate_cannot_skip_an_absent_dependency() -> None:
    """Selecting a dependant first would leave a hole in the release."""
    candidate = Candidate(COMMIT, "", tuple(
        CrateArchive(name, VERSION, "a" * 64) for name in CRATES
    ))

    with pytest.raises(BootstrapError, match="next crate"):
        select_next(candidate, ALL_ABSENT, CRATES[1])


def test_an_interrupted_bootstrap_resumes_at_the_next_crate() -> None:
    """A published first crate lets the second go next."""
    candidate = Candidate(COMMIT, "", tuple(
        CrateArchive(name, VERSION, "a" * 64) for name in CRATES
    ))
    states = {CRATES[0]: RegistryState.IDENTICAL, CRATES[1]: RegistryState.ABSENT}

    assert select_next(candidate, states, CRATES[1]) == CRATES[1]


def test_a_conflicting_later_crate_stops_the_bootstrap() -> None:
    """A crate with other bytes must never be skipped as if it were fine."""
    candidate = Candidate(COMMIT, "", tuple(
        CrateArchive(name, VERSION, "a" * 64) for name in CRATES
    ))
    states = {CRATES[0]: RegistryState.IDENTICAL, CRATES[1]: RegistryState.CONFLICT}

    with pytest.raises(BootstrapError, match="not absent"):
        select_next(candidate, states, CRATES[1])


def test_a_completed_release_has_no_next_crate() -> None:
    """Nothing is left to upload once every crate is published."""
    candidate = Candidate(COMMIT, "", tuple(
        CrateArchive(name, VERSION, "a" * 64) for name in CRATES
    ))
    states = dict.fromkeys(CRATES, RegistryState.IDENTICAL)

    with pytest.raises(BootstrapError, match="already published"):
        select_next(candidate, states, CRATES[0])


def test_the_config_publishes_only_the_selected_crate() -> None:
    """The temporary configuration excludes every sibling."""
    candidate = Candidate(COMMIT, "", tuple(
        CrateArchive(name, VERSION, "a" * 64) for name in CRATES
    ))

    rendered = config_text(candidate, CRATES[0])

    assert 'order = ["wireframe"]' in rendered
    assert 'exclude = ["wireframe_testing"]' in rendered


def test_the_digests_name_only_the_selected_crate() -> None:
    """lading refuses a file that does not cover exactly its publish set."""
    candidate = Candidate(COMMIT, "", (
        CrateArchive(CRATES[0], VERSION, "a" * 64),
        CrateArchive(CRATES[1], VERSION, "b" * 64),
    ))

    lines = filtered_digests(candidate, CRATES[0]).splitlines()

    assert lines == [f"{'a' * 64}  {CRATES[0]}-{VERSION}.crate"]


def test_planning_selects_the_next_crate_and_its_files(
    tmp_path: pathlib.Path,
) -> None:
    """A survey of absent crates plans the first archive."""
    packages, candidate = _candidate(tmp_path)

    selected, config, digests = plan(
        candidate,
        packages,
        tmp_path,
        CRATES[0],
        _registry(_absent(), _absent()),
        TAGGED,
    )

    assert selected == CRATES[0]
    assert f'order = ["{CRATES[0]}"]' in config
    assert digests.startswith(candidate.crates[0].sha256)


def test_planning_refuses_an_unreadable_registry(tmp_path: pathlib.Path) -> None:
    """An unreadable state is reported before any file is written."""
    packages, candidate = _candidate(tmp_path)

    with pytest.raises(BootstrapError, match="unreadable"):
        plan(
            candidate,
            packages,
            tmp_path,
            CRATES[0],
            _registry(_absent(), FakeResponse(200, b"[]")),
            TAGGED,
        )


def test_the_configuration_is_restored_after_a_successful_upload(
    tmp_path: pathlib.Path,
) -> None:
    """A bootstrap leaves the reviewed lading.toml exactly as it found it."""
    packages, candidate = _candidate(tmp_path)
    original = (tmp_path / "lading.toml").read_text(encoding="utf-8")
    paths = _paths(tmp_path, packages)
    paths.config.write_text(config_text(candidate, CRATES[0]), encoding="utf-8")
    paths.digests.write_text(filtered_digests(candidate, CRATES[0]), encoding="utf-8")
    seen: list[str] = []

    def publish(actual: BootstrapPaths, digest_file: pathlib.Path) -> None:
        """Record the configuration lading would have read."""
        del digest_file
        seen.append((actual.workspace_root / "lading.toml").read_text())

    upload(
        paths,
        candidate,
        CRATES[0],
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
    paths = _paths(tmp_path, packages)
    paths.config.write_text(config_text(candidate, CRATES[0]), encoding="utf-8")

    with pytest.raises(BootstrapError, match="tracked changes"):
        upload(
            paths,
            candidate,
            CRATES[0],
            registry=_registry(),
            status=lambda _root: " M src/lib.rs\n",
            publish=lambda _paths, _digests: None,
        )

    assert (tmp_path / "lading.toml").read_text(encoding="utf-8") == original


def test_a_failed_upload_restores_the_configuration_and_reports_the_failure(
    tmp_path: pathlib.Path,
) -> None:
    """A rejected upload is reported without leaking command output."""
    packages, candidate = _candidate(tmp_path)
    original = (tmp_path / "lading.toml").read_text(encoding="utf-8")
    paths = _paths(tmp_path, packages)
    paths.config.write_text(config_text(candidate, CRATES[0]), encoding="utf-8")

    def publish(_paths: BootstrapPaths, _digests: pathlib.Path) -> None:
        """Fail as a rejected registry upload would."""
        raise subprocess.CalledProcessError(7, ["make"])

    with pytest.raises(BootstrapError, match="exit code 7"):
        upload(
            paths,
            candidate,
            CRATES[0],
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
    paths = _paths(tmp_path, packages)
    paths.config.write_text(config_text(candidate, CRATES[0]), encoding="utf-8")

    def publish(_paths: BootstrapPaths, _digests: pathlib.Path) -> None:
        """Succeed, leaving the registry's response to decide."""

    with pytest.raises(BootstrapError, match="does not serve"):
        upload(
            paths,
            candidate,
            CRATES[0],
            registry=_registry(FakeResponse(200, b"different")),
            status=_status_reader(tmp_path),
            publish=publish,
        )


def test_the_bootstrap_command_writes_a_plan_without_a_token(
    tmp_path: pathlib.Path,
) -> None:
    """Planning is read-only apart from its two output files."""
    packages, candidate = _candidate(tmp_path)
    record = tmp_path / "retained" / "candidate.json"
    record.parent.mkdir()
    record.write_text(json.dumps({
        "commit": candidate.commit,
        "tag": candidate.tag,
        "crates": [dataclasses.asdict(crate) for crate in candidate.crates],
    }), encoding="utf-8")
    config = tmp_path / "lading.bootstrap.toml"
    digests = tmp_path / "expected-digests"

    result = main(
        [
            "bootstrap",
            "--candidate",
            str(record),
            "--package-directory",
            str(packages),
            "--workspace-root",
            str(tmp_path),
            "--commit",
            COMMIT,
            "--tag",
            TAG,
            "--crate",
            CRATES[0],
            "--config",
            str(config),
            "--digests",
            str(digests),
        ],
        registry=_registry(_absent(), _absent()),
    )

    assert result == EXIT_OK
    assert f'order = ["{CRATES[0]}"]' in config.read_text()
    assert digests.read_text().startswith(candidate.crates[0].sha256)


def test_the_bootstrap_command_refuses_another_commit(
    tmp_path: pathlib.Path,
) -> None:
    """A retained candidate must belong to the commit being bootstrapped."""
    packages, candidate = _candidate(tmp_path)
    record = tmp_path / "retained" / "candidate.json"
    record.parent.mkdir()
    record.write_text(json.dumps({
        "commit": candidate.commit,
        "tag": candidate.tag,
        "crates": [dataclasses.asdict(crate) for crate in candidate.crates],
    }), encoding="utf-8")

    result = main(
        [
            "bootstrap",
            "--candidate",
            str(record),
            "--package-directory",
            str(packages),
            "--workspace-root",
            str(tmp_path),
            "--commit",
            "f" * 40,
            "--crate",
            CRATES[0],
            "--config",
            str(tmp_path / "config"),
            "--digests",
            str(tmp_path / "digests"),
        ],
        registry=_registry(),
    )

    assert result == EXIT_REFUSED
    assert not (tmp_path / "config").exists()


def test_the_bootstrap_command_refuses_a_later_crate(
    tmp_path: pathlib.Path,
) -> None:
    """An explicit selection that skips a crate is refused."""
    packages, candidate = _candidate(tmp_path)
    record = tmp_path / "retained" / "candidate.json"
    record.parent.mkdir()
    record.write_text(json.dumps({
        "commit": candidate.commit,
        "tag": candidate.tag,
        "crates": [dataclasses.asdict(crate) for crate in candidate.crates],
    }), encoding="utf-8")

    result = main(
        [
            "bootstrap",
            "--candidate",
            str(record),
            "--package-directory",
            str(packages),
            "--workspace-root",
            str(tmp_path),
            "--commit",
            COMMIT,
            "--tag",
            TAG,
            "--crate",
            CRATES[1],
            "--config",
            str(tmp_path / "config"),
            "--digests",
            str(tmp_path / "digests"),
        ],
        registry=_registry(_absent(), _absent()),
    )

    assert result == EXIT_REFUSED
    assert not (tmp_path / "config").exists()


def _paths(root: pathlib.Path, packages: pathlib.Path) -> BootstrapPaths:
    """Return the paths one bootstrap touches."""
    return BootstrapPaths(
        candidate=root / "candidate.json",
        package_directory=packages,
        workspace_root=root,
        config=root / "lading.bootstrap.toml",
        digests=root / "expected-digests",
    )


def _status_reader(root: pathlib.Path) -> typ.Callable[[pathlib.Path], str]:
    """Report a clean tree until the bootstrap installs its configuration."""
    original = (root / "lading.toml").read_text(encoding="utf-8")

    def status(_root: pathlib.Path) -> str:
        """Return the one change the bootstrap is allowed to make."""
        current = (root / "lading.toml").read_text(encoding="utf-8")
        return "" if current == original else "M lading.toml"

    return status