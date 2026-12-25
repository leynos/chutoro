"""Fixtures shared by the workflow-contract modules.

Pytest makes a fixture defined in one test module invisible to another, so the
two Kani tier contracts would otherwise each have to read the same Makefile
targets. These fixtures read them once per module and hand the same text to
both: what a tier's commands say, and what happens when they run.

Re-use policy: import no module here; a fixture is requested by name.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from hypothesis import settings

from kani_recipe_reading import (
    KANI_FULL_TARGET_RE,
    KANI_TARGET_RE,
    KANI_MAKEFILE_PATH,
    recipe,
)
from kani_reader_support import _write_package
from resource_sampler_support import prepare, run_action

# Hypothesis's default 200 ms deadline measures wall-clock time, so on a loaded
# host it fails properties whose logic is correct. These suites check logic,
# not latency. A per-test settings(...) still overrides this profile, so a test
# that needs its own deadline keeps it. The profile is registered here, not in
# each module, so a new property test inherits it without asking.
settings.register_profile("chutoro-no-deadline", deadline=None)
settings.load_profile("chutoro-no-deadline")


@pytest.fixture(scope="module")
def makefile() -> str:
    """Return the Kani fragment's text."""
    return KANI_MAKEFILE_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def fast_recipe(makefile: str) -> str:
    """Return the recipe body of the ``kani:`` target."""
    return recipe(makefile, KANI_TARGET_RE, "kani")


@pytest.fixture(scope="module")
def full_recipe(makefile: str) -> str:
    """Return the recipe body of the ``kani-full:`` target."""
    return recipe(makefile, KANI_FULL_TARGET_RE, "kani-full")


@pytest.fixture
def write_package(tmp_path):
    """Return a function that writes one package under this test's tmp_path.

    The reader contracts build a package for nearly every case, so binding the
    root here keeps the source text the only argument each test supplies. A
    case that needs a custom layout still calls the shared writer with an
    explicit root.
    """

    def write(source: str, name: str = "fixture"):
        """Write one package with `source` as its library root."""
        return _write_package(tmp_path, source, name)

    return write


@pytest.fixture
def start_sampler(
    tmp_path: Path,
) -> Iterator[Callable[..., dict[str, str]]]:
    """Return a function that starts a sampler and registers its cleanup.

    The grid of controlled readings each case needs is too varied for one
    fixture value, but the cleanup is not: every sampler a case starts must
    be reported even when an assertion or a fixture-file write fails before
    the case's own report. The returned function starts one sampler, records
    its environment, and the teardown reports every recorded environment.
    """
    environments: list[dict[str, str]] = []

    def start(
        *,
        root: Path | None = None,
        total_kib: int = 1_000_000,
        used_kib: int = 300_000,
        free_kib: int = 120_000,
        interval: str = "3600",
        corrupt: Callable[[Path], None] | None = None,
        gap_marker: str | None = None,
    ) -> dict[str, str]:
        """Start a sampler on the requested controlled readings.

        ``root`` defaults to this test's ``tmp_path``. A property-driven case
        passes its own directory for each generated example, because
        Hypothesis does not reset function-scoped fixtures between examples
        and a shared summary would let one example satisfy another's
        assertions. ``corrupt`` runs after the readings are written and
        before the first sample, so a case can prove that an unusable reading
        is refused. ``gap_marker`` names a file the script touches whenever
        a sample records a gap, so a case can wait for that acknowledgement.
        """
        directory = root if root is not None else tmp_path
        environment = prepare(
            directory, total_kib=total_kib, used_kib=used_kib, free_kib=free_kib
        )
        if corrupt is not None:
            corrupt(directory)
        if gap_marker is not None:
            environment["SAMPLER_GAP_MARKER"] = gap_marker
        environment["SAMPLER_INTERVAL_SECONDS"] = interval
        # Register before starting: a start that launches a loop but fails to
        # record it must still be reported by teardown, and an exception from
        # the start itself must not leak the loop either.
        environments.append(environment)
        started = run_action("start", environment)
        assert started.returncode == 0, started.stderr
        state = Path(environment["SAMPLER_STATE_ROOT"]) / environment["GITHUB_JOB"]
        assert (state / "sampler.pid").is_file(), (
            "the fixture's start recorded no pid"
        )
        assert (state / "sampler.ready").is_file(), (
            "the fixture's start never became ready"
        )
        return environment

    yield start

    for environment in reversed(environments):
        run_action("report", environment)
