"""Validate Dependabot sources and root Rust toolchain manifest contracts.

Path-aware YAML/TOML readers protect Cargo, GitHub Actions and toolchain
updates. Run with ``make test-workflow-contracts``; workflow parsing stays in
``workflow_support.py``.
"""

from __future__ import annotations

import copy
import re
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from strict_yaml import StrictYamlLoader

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEPENDABOT_PATH = REPOSITORY_ROOT / ".github" / "dependabot.yml"
RUST_TOOLCHAIN_MANIFEST = REPOSITORY_ROOT / "rust-toolchain.toml"
# Thursday-dated nightlies only: the Thursday nightly is published by about
# 01:15 UTC, so Dependabot must start no earlier than 02:00 UTC on Thursday. Start
# times are spread across repositories, so the exact time is not pinned.
THURSDAY_SCHEDULE = {
    "interval": "weekly",
    "day": "thursday",
    "timezone": "Etc/UTC",
}
EARLIEST_TOOLCHAIN_TIME = "02:00"


class RepositoryConfigReadError(OSError):
    """Report a missing, unreadable, undecodable or invalid config file."""


def read_configuration_text(path: Path, *, description: str) -> str:
    """Read a UTF-8 repository config file and contextualize input failures.

    Parameters
    ----------
    path : Path
        Filesystem path to the configuration file.
    description : str
        Human-readable name included in any read error.

    Returns
    -------
    str
        The file's UTF-8 decoded contents.

    Raises
    ------
    RepositoryConfigReadError
        If the file is missing, unreadable or not valid UTF-8.

    Examples
    --------
    >>> read_configuration_text(
    ...     Path(".github/dependabot.yml"), description="Dependabot configuration"
    ... ).startswith("version:")
    True
    """
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        message = f"{description} is missing: {path}"
        raise RepositoryConfigReadError(message) from error
    except OSError as error:
        message = f"{description} could not be read: {path}: {error}"
        raise RepositoryConfigReadError(message) from error
    except UnicodeDecodeError as error:
        message = f"{description} is not UTF-8 text: {path}: {error}"
        raise RepositoryConfigReadError(message) from error


def read_dependabot_document(path: Path) -> dict[str, Any]:
    """Read a Dependabot YAML file and require a top-level mapping.

    Parameters
    ----------
    path : Path
        Filesystem path to the Dependabot YAML file.

    Returns
    -------
    dict[str, Any]
        The parsed top-level YAML mapping.

    Raises
    ------
    RepositoryConfigReadError
        If the file cannot be read, contains invalid YAML or parses to a
        non-mapping value.

    Examples
    --------
    >>> read_dependabot_document(Path(".github/dependabot.yml"))["version"]
    2
    """
    text = read_configuration_text(path, description="Dependabot configuration")
    try:
        # This SafeLoader subclass retains PyYAML protections and rejects duplicate
        # mapping keys.
        document = yaml.load(text, Loader=StrictYamlLoader)
    except yaml.YAMLError as error:
        message = f"Dependabot configuration is not YAML: {path}: {error}"
        raise RepositoryConfigReadError(message) from error
    match document:
        case {**mapping}:
            return mapping
        case _:
            message = f"Dependabot configuration must parse to a mapping: {path}"
            raise RepositoryConfigReadError(message)


def _is_pinned_channel(channel: str) -> bool:
    """Return whether a Rust channel is an exact version or dated release.

    Examples
    --------
    >>> _is_pinned_channel("1.93.1")
    True
    >>> _is_pinned_channel("nightly-2026-10-13")
    True
    >>> _is_pinned_channel("stable")
    False
    """
    if re.fullmatch(
        r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)",
        channel,
    ):
        return True

    dated_channel = re.fullmatch(
        r"(?:nightly|beta)-(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})",
        channel,
    )
    if dated_channel is None:
        return False

    try:
        date.fromisoformat(dated_channel.group("date"))
    except ValueError:
        return False
    return True


def read_rust_toolchain_manifest(path: Path) -> dict[str, Any]:
    """Read TOML and require a versioned or date-pinned channel.

    Parameters
    ----------
    path : Path
        Filesystem path to the Rust toolchain TOML file.

    Returns
    -------
    dict[str, Any]
        The parsed TOML document, with an exact versioned or dated channel.

    Raises
    ------
    RepositoryConfigReadError
        If the file cannot be read, contains invalid TOML or lacks a pinned
        channel. Accepted channels are exact ``X.Y.Z`` versions or dated
        nightly and beta releases.

    Examples
    --------
    >>> manifest = read_rust_toolchain_manifest(Path("rust-toolchain.toml"))
    >>> manifest["toolchain"]["channel"].startswith("nightly-")
    True
    """
    text = read_configuration_text(path, description="Rust toolchain manifest")
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        message = f"Rust toolchain manifest is not TOML: {path}: {error}"
        raise RepositoryConfigReadError(message) from error

    match document:
        case {"toolchain": {"channel": str() as channel}}:
            if _is_pinned_channel(channel):
                return document
            message = (
                "Rust toolchain manifest toolchain.channel must use a pinned "
                f"version or date: {path}"
            )
        case _:
            message = f"Rust toolchain manifest must declare toolchain.channel: {path}"
    raise RepositoryConfigReadError(message)


@pytest.fixture(scope="module")
def dependabot_config() -> dict[str, Any]:
    """Parse the repository's Dependabot configuration once per module."""
    return read_dependabot_document(DEPENDABOT_PATH)


def _assert_rust_toolchain_entry(config: dict[str, Any]) -> dict[str, Any]:
    """Assert the root toolchain update contract and return its entry.

    Examples
    --------
    >>> entry = {
    ...     "package-ecosystem": "rust-toolchain",
    ...     "directory": "/",
    ...     "open-pull-requests-limit": 5,
    ...     "labels": ["dependencies", "rust-toolchain"],
    ...     "schedule": {**THURSDAY_SCHEDULE, "time": EARLIEST_TOOLCHAIN_TIME},
    ... }
    >>> _assert_rust_toolchain_entry({"updates": [entry]})[
    ...     "package-ecosystem"
    ... ]
    'rust-toolchain'
    """
    updates = config.get("updates")
    assert isinstance(updates, list), "Dependabot updates must be a list"
    entries = [
        update
        for update in updates
        if isinstance(update, dict)
        and update.get("package-ecosystem") == "rust-toolchain"
    ]
    assert len(entries) == 1, "expected exactly one rust-toolchain update entry"

    entry = entries[0]
    assert entry.get("directory") == "/", (
        "rust-toolchain updates must target the repository root"
    )
    assert entry.get("open-pull-requests-limit") == 5, (
        "rust-toolchain updates must limit open pull requests to five"
    )
    labels = entry.get("labels")
    assert isinstance(labels, list) and len(labels) == 2 and set(labels) == {
        "dependencies",
        "rust-toolchain",
    }, "rust-toolchain updates must carry the dependency and toolchain labels"
    schedule = entry.get("schedule")
    assert isinstance(schedule, dict), "rust-toolchain updates must declare a schedule"
    time = schedule.get("time")
    assert {k: v for k, v in schedule.items() if k != "time"} == THURSDAY_SCHEDULE, (
        "rust-toolchain updates must run weekly on Thursday in Etc/UTC"
    )
    assert isinstance(time, str) and time >= EARLIEST_TOOLCHAIN_TIME, (
        f"rust-toolchain updates must start at {EARLIEST_TOOLCHAIN_TIME} UTC or "
        f"later, after the nightly is published; found {time!r}"
    )
    assert "cooldown" not in entry, "weekly rust-toolchain updates need no cooldown"
    return entry


def test_dependabot_ecosystems_are_unique_and_expected(
    dependabot_config: dict[str, Any],
) -> None:
    """Require one entry each for Cargo, Actions and the Rust toolchain."""
    updates = dependabot_config["updates"]
    ecosystems = [update["package-ecosystem"] for update in updates]

    assert len(ecosystems) == len(set(ecosystems)), (
        "each Dependabot ecosystem must have exactly one update entry"
    )
    assert set(ecosystems) == {"cargo", "github-actions", "rust-toolchain"}


def test_rust_toolchain_entry_tracks_the_root_manifest_on_thursdays(
    dependabot_config: dict[str, Any],
) -> None:
    """Keep the pinned root toolchain manifest under weekly Thursday Dependabot updates."""
    _assert_rust_toolchain_entry(dependabot_config)

    read_rust_toolchain_manifest(RUST_TOOLCHAIN_MANIFEST)


@pytest.mark.parametrize(
    ("file_kind", "contents", "expected_message"),
    [
        pytest.param("missing", None, "is missing", id="missing-file"),
        pytest.param("directory", None, "could not be read", id="unreadable-path"),
        pytest.param("file", b"\xff", "not UTF-8 text", id="non-utf8-file"),
        pytest.param("file", b"updates: [\n", "is not YAML", id="malformed-yaml"),
        pytest.param(
            "file", b"version: 2\nversion: 2\n", "is not YAML", id="duplicate-yaml-key"
        ),
        pytest.param("file", b"[]\n", "must parse to a mapping", id="not-a-mapping"),
    ],
)
def test_dependabot_reader_reports_input_failures(
    tmp_path: Path,
    file_kind: str,
    contents: bytes | None,
    expected_message: str,
) -> None:
    """Name missing, unreadable, undecodable and invalid YAML inputs."""
    path = tmp_path / "dependabot.yml"
    if file_kind == "directory":
        path.mkdir()
    elif file_kind == "file":
        path.write_bytes(contents or b"")

    with pytest.raises(RepositoryConfigReadError, match=expected_message):
        read_dependabot_document(path)


@pytest.mark.parametrize(
    ("contents", "expected_message"),
    [
        pytest.param(None, "is missing", id="missing-manifest"),
        pytest.param(b"toolchain = [\n", "is not TOML", id="malformed-toml"),
        pytest.param(
            b"[toolchain]\ncomponents = []\n",
            "must declare toolchain.channel",
            id="missing-channel",
        ),
    ],
)
def test_toolchain_manifest_reader_reports_input_failures(
    tmp_path: Path, contents: bytes | None, expected_message: str
) -> None:
    """Distinguish missing and invalid root manifest inputs."""
    path = tmp_path / "rust-toolchain.toml"
    if contents is not None:
        path.write_bytes(contents)

    with pytest.raises(RepositoryConfigReadError, match=expected_message):
        read_rust_toolchain_manifest(path)


@pytest.mark.parametrize(
    ("channel", "is_pinned"),
    [
        pytest.param("1.2.3", True, id="versioned-release"),
        pytest.param("nightly-2024-01-02", True, id="dated-nightly"),
        pytest.param("beta-2024-01-02", True, id="dated-beta"),
        pytest.param("stable", False, id="floating-stable"),
        pytest.param("beta", False, id="floating-beta"),
        pytest.param("nightly", False, id="floating-nightly"),
        pytest.param("1.2", False, id="floating-patch-version"),
        pytest.param("nightly-2024-02-30", False, id="invalid-date"),
    ],
)
def test_toolchain_manifest_requires_a_pinned_channel(
    tmp_path: Path, channel: str, is_pinned: bool
) -> None:
    """Accept versioned or dated channels and reject floating channels."""
    path = tmp_path / "rust-toolchain.toml"
    path.write_text(f'[toolchain]\nchannel = "{channel}"\n', encoding="utf-8")

    if is_pinned:
        assert read_rust_toolchain_manifest(path)["toolchain"]["channel"] == channel
    else:
        with pytest.raises(RepositoryConfigReadError, match="pinned version or date"):
            read_rust_toolchain_manifest(path)


@pytest.mark.parametrize(
    ("defect", "expected_message"),
    [
        pytest.param("missing", "exactly one rust-toolchain", id="missing-entry"),
        pytest.param("duplicate", "exactly one rust-toolchain", id="duplicate-entry"),
        pytest.param("directory", "repository root", id="wrong-directory"),
        pytest.param("schedule", "weekly on Thursday", id="wrong-schedule"),
        pytest.param("early-time", "start at 02:00 UTC or later", id="before-nightly"),
        pytest.param("no-time", "start at 02:00 UTC or later", id="missing-time"),
        pytest.param("odd-time", "start at 02:00 UTC or later", id="non-string-time"),
        pytest.param("cooldown", "need no cooldown", id="cooldown"),
        pytest.param("limit", "limit open pull requests to five", id="wrong-limit"),
        pytest.param(
            "missing-label", "dependency and toolchain labels", id="missing-label"
        ),
        pytest.param(
            "wrong-label", "dependency and toolchain labels", id="wrong-label"
        ),
        pytest.param(
            "duplicate-label", "dependency and toolchain labels", id="duplicate-label"
        ),
    ],
)
def test_rust_toolchain_contract_rejects_invalid_entries(
    dependabot_config: dict[str, Any], defect: str, expected_message: str
) -> None:
    """Reject missing or malformed toolchain update entries."""
    config = copy.deepcopy(dependabot_config)
    updates = config["updates"]
    entry = next(
        update
        for update in updates
        if update["package-ecosystem"] == "rust-toolchain"
    )

    match defect:
        case "missing":
            config["updates"] = [
                update
                for update in updates
                if update["package-ecosystem"] != "rust-toolchain"
            ]
        case "duplicate":
            updates.append(copy.deepcopy(entry))
        case "directory":
            entry["directory"] = "/crates"
        case "schedule":
            entry["schedule"]["interval"] = "daily"
        case "early-time":
            entry["schedule"]["time"] = "01:59"
        case "no-time":
            del entry["schedule"]["time"]
        case "odd-time":
            entry["schedule"]["time"] = 130
        case "cooldown":
            entry["cooldown"] = {"default-days": 7}
        case "limit":
            entry["open-pull-requests-limit"] = 4
        case "missing-label":
            entry["labels"].remove("rust-toolchain")
        case "wrong-label":
            entry["labels"][1] = "cargo"
        case "duplicate-label":
            entry["labels"][1] = entry["labels"][0]
        case _:
            pytest.fail(f"unknown test defect: {defect}")

    with pytest.raises(AssertionError, match=expected_message):
        _assert_rust_toolchain_entry(config)
