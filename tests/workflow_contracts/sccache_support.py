"""Shared vocabulary for the compiler-cache contracts.

The wiring contracts and the cache-entry contracts ask different questions
of the same workflows, and both need the same handful of names: which
wrapper, which directory, which installer, which job may write. Restating
them in each module is how two contracts come to disagree about what the
arrangement is.

The measurements behind those choices are in the developers guide, under
"The compiler cache".
"""

from __future__ import annotations

import functools
import re
import typing as typ

from workflow_support import (
    declared_cache_paths,
    jobs,
    load_workflow,
    run_script,
    steps,
    uses_reference,
    workflow_names,
)

#: The wrapper every instrumented job must name. The installer puts the
#: binary in ~/.cargo/bin, which is on PATH, so the bare name resolves.
EXPECTED_WRAPPER = "sccache"

#: The directory holding the cache. It sits inside the workspace so
#: `actions/cache`'s relative path resolves and .gitignore keeps it out of
#: the tree coverage and CodeScene read.
EXPECTED_CACHE_DIR = "${{ github.workspace }}/.sccache"

#: The installer that resolves the pinned, checksum-verified archive.
INSTALLER = "scripts/install-sccache.sh"

#: The jobs that must name the wrapper. This is a list rather than a sweep
#: because a sweep over "jobs that set RUSTC_WRAPPER" quietly shrinks to
#: nothing when someone removes the variable, which is the exact regression
#: worth catching. Only the two jobs sharing the build-test key are here:
#: they are the pair with a reader and a writer. The property suites,
#: benchmark jobs and nightly jobs deliberately carry no compiler cache,
#: which the coverage of `test_no_job_installs_a_cache_it_cannot_store`
#: keeps honest.
WRAPPER_REQUIRED = (
    ("ci.yml", "build-test"),
    ("coverage-main.yml", "coverage-upload"),
)

#: The one job allowed to write the compiler-cache key, and the event that
#: may trigger the write. A dispatch restores and never saves, so a manual
#: re-run cannot overwrite the entry a real merge produced.
EXPECTED_WRITER = ("coverage-main.yml", "coverage-upload")
EXPECTED_WRITE_EVENT = "github.event_name == 'push'"

#: A step that actually compiles something. The statistics are meaningless
#: unless one of these runs between the reset and the report. Compilation
#: also happens inside shared actions, so those count as build steps too.
BUILD_COMMAND = re.compile(r"\bcargo\s+(nextest|test|build|clippy|llvm-cov)\b")
BUILD_ACTIONS = ("/actions/generate-coverage@", "/actions/rust-build-release@")

#: The shared action that republishes Ubicloud's cache-proxy credentials.
#: It exists to let a `run:`-started sccache server reach the proxy's v1
#: cache service, which only the abandoned GitHub Actions backend needed.
#: `actions/cache` reaches the proxy natively from an action step, so no
#: job here should be exporting anything.
EXPORT_ACTION = (
    "leynos/shared-actions/.github/actions/export-ubicloud-cache-credentials@"
)

#: The shared action whose sccache install must stay switched off. It runs
#: mozilla-actions/sccache-action, whose last act is to write
#: ACTIONS_CACHE_SERVICE_V2 and GitHub's results URL and token to GITHUB_ENV,
#: clobbering any earlier cache-endpoint export for the rest of the job.
SETUP_RUST = "/actions/setup-rust@"


def is_build_step(step: dict[str, typ.Any]) -> bool:
    """Report whether a step's text names a Rust compilation command.

    A step counts as a build when its ``run`` text contains ``cargo``
    followed by ``nextest``, ``test``, ``build``, ``clippy``, or
    ``llvm-cov``, or when its ``uses`` text names a shared action that
    compiles on the caller's behalf. This is a textual reading, not a
    parse of the shell: ``echo cargo build`` matches even though it
    compiles nothing. The reading exists to order the cache reset, the
    build, and the statistics report, so it must include compilations
    hidden inside actions.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    bool
        True when the step's ``run`` text names a Rust compilation
        command, or its ``uses`` text names a recognized build action.

    Examples
    --------
    >>> is_build_step({"run": "cargo nextest run --all-targets"})
    True
    >>> is_build_step(
    ...     {
    ...         "uses": (
    ...             "leynos/shared-actions/.github/actions/"
    ...             "generate-coverage@abc123"
    ...         )
    ...     }
    ... )
    True
    >>> is_build_step({"run": "echo cargo build"})
    True
    >>> is_build_step({"run": "cargo fmt --check"})
    False
    """
    if BUILD_COMMAND.search(run_script(step)):
        return True
    reference = uses_reference(step)
    return any(action in reference for action in BUILD_ACTIONS)


def is_sccache_cache_step(step: dict[str, typ.Any]) -> bool:
    """Report whether a step's text caches the compiler-cache directory.

    The step's ``uses`` value must begin with ``actions/cache``, which
    also matches ``actions/cache/restore`` and ``actions/cache/save``,
    and its declared ``path`` values must include
    :data:`EXPECTED_CACHE_DIR`. The ``uses`` test is a prefix match, not
    a name comparison, so a reference such as
    ``actions/cache-other@v1`` also matches. A cache step for any other
    directory is not the compiler cache, and a script that mentions the
    directory is not a cache step at all.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    bool
        True when the step uses an ``actions/cache*`` action and
        declares :data:`EXPECTED_CACHE_DIR` among its paths.

    Examples
    --------
    >>> is_sccache_cache_step(
    ...     {
    ...         "uses": "actions/cache@v4",
    ...         "with": {"path": EXPECTED_CACHE_DIR},
    ...     }
    ... )
    True
    >>> is_sccache_cache_step(
    ...     {"uses": "actions/cache@v4", "with": {"path": "~/.cargo"}}
    ... )
    False
    >>> is_sccache_cache_step({"run": "echo " + EXPECTED_CACHE_DIR})
    False
    """
    if not uses_reference(step).startswith("actions/cache"):
        return False
    return EXPECTED_CACHE_DIR in declared_cache_paths(step)


#: One job, as (workflow file name, job name, job definition).
JobEntry = tuple[str, str, dict[str, typ.Any]]


@functools.cache
def all_jobs() -> tuple[JobEntry, ...]:
    r"""Return every job in every workflow.

    The result is cached and is a tuple rather than a list. The
    parametrization decorators in both contract modules call this at
    collection time, and :func:`all_job_ids`, :func:`wrapper_jobs`, and
    :func:`wrapper_job_ids` each call it again; without the cache the
    workflow directory would be parsed about a dozen times per run.

    Returns
    -------
    tuple[JobEntry, ...]
        ``(workflow file name, job name, job definition)`` for every job,
        in workflow-name order and then declaration order.

    Raises
    ------
    OSError
        If a workflow cannot be read.
    UnicodeDecodeError
        If a workflow is not UTF-8 text.
    yaml.YAMLError
        If a workflow is not YAML.
    AssertionError
        If a workflow document or its jobs value is not a mapping.

    Notes
    -----
    The tuple is what makes the cache safe to share: a caller cannot
    append to it and change what the next caller sees. The job
    definitions inside are still the shared parsed mappings, and no
    contract mutates them. A contract that needs to mutate one must copy
    it first, rather than treating the cached value as owned.

    Examples
    --------
    >>> from workflow_reading import _temporary_workflow_directory
    >>> all_jobs.cache_clear()
    >>> with _temporary_workflow_directory(
    ...     {"ci.yml": "jobs:\n  build: {}\n"}
    ... ):
    ...     entries = all_jobs()
    >>> all_jobs.cache_clear()
    >>> entries
    (('ci.yml', 'build', {}),)
    """
    return tuple(
        (workflow_name, job_name, definition)
        for workflow_name in workflow_names()
        for job_name, definition in jobs(load_workflow(workflow_name)).items()
    )


def _job_ids(entries: tuple[JobEntry, ...]) -> list[str]:
    """Return ``"<workflow>:<job>"`` identifiers for the supplied entries."""
    return [f"{workflow}:{name}" for workflow, name, _ in entries]


def all_job_ids() -> list[str]:
    r"""Return stable identifiers for the whole-estate parametrization.

    Each identifier is ``"<workflow>:<job>"``, matching the order of
    :func:`all_jobs`. The list is built fresh on every call and is safe
    for pytest to use as parameter identifiers.

    Returns
    -------
    list[str]
        One identifier for every job in every workflow.

    Raises
    ------
    OSError
        If a workflow cannot be read.
    UnicodeDecodeError
        If a workflow is not UTF-8 text.
    yaml.YAMLError
        If a workflow is not YAML.
    AssertionError
        If a workflow document or its jobs value is not a mapping.

    Examples
    --------
    >>> from workflow_reading import _temporary_workflow_directory
    >>> all_jobs.cache_clear()
    >>> with _temporary_workflow_directory(
    ...     {
    ...         "ci.yml": "jobs:\n  build: {}\n",
    ...         "release.yaml": "jobs:\n  test: {}\n",
    ...     }
    ... ):
    ...     identifiers = all_job_ids()
    >>> all_jobs.cache_clear()
    >>> identifiers
    ['ci.yml:build', 'release.yaml:test']
    """
    return _job_ids(all_jobs())


@functools.cache
def wrapper_jobs() -> tuple[JobEntry, ...]:
    r"""Return every job that names a compiler wrapper.

    A job qualifies when its ``env`` mapping names ``RUSTC_WRAPPER``.
    The value is not checked here; the wiring contracts test that it is
    :data:`EXPECTED_WRAPPER`.

    Returns
    -------
    tuple[JobEntry, ...]
        The matching ``(workflow file name, job name, job definition)``
        entries, in :func:`all_jobs` order.

    Raises
    ------
    OSError
        If a workflow cannot be read.
    UnicodeDecodeError
        If a workflow is not UTF-8 text.
    yaml.YAMLError
        If a workflow is not YAML.
    AttributeError
        If a job definition is not a mapping, so its ``env`` cannot be
        read.
    AssertionError
        If a workflow document or its jobs value is not a mapping.

    Notes
    -----
    Like :func:`all_jobs`, this result is cached and is a tuple rather
    than a list. A shared cached list would be a caller-visible mutation
    hazard whose failure would present as a test-ordering bug. The job
    definitions inside are shared parsed mappings, and no contract
    mutates them; a contract that needs to mutate one must copy it
    first.

    Examples
    --------
    >>> from workflow_reading import _temporary_workflow_directory
    >>> all_jobs.cache_clear()
    >>> wrapper_jobs.cache_clear()
    >>> with _temporary_workflow_directory(
    ...     {
    ...         "ci.yml": (
    ...             "jobs:\n  build:\n    env:\n"
    ...             "      RUSTC_WRAPPER: sccache\n"
    ...         )
    ...     }
    ... ):
    ...     entries = wrapper_jobs()
    >>> wrapper_jobs.cache_clear()
    >>> all_jobs.cache_clear()
    >>> entries
    (('ci.yml', 'build', {'env': {'RUSTC_WRAPPER': 'sccache'}}),)
    """
    return tuple(
        (workflow_name, job_name, definition)
        for workflow_name, job_name, definition in all_jobs()
        if isinstance(definition.get("env"), dict)
        and "RUSTC_WRAPPER" in definition["env"]
    )


def wrapper_job_ids() -> list[str]:
    r"""Return stable identifiers for the wrapper-job parametrization.

    Each identifier is ``"<workflow>:<job>"``, matching the order of
    :func:`wrapper_jobs`. The list is built fresh on every call.

    Returns
    -------
    list[str]
        One identifier for each job whose ``env`` names
        ``RUSTC_WRAPPER``.

    Raises
    ------
    OSError
        If a workflow cannot be read.
    UnicodeDecodeError
        If a workflow is not UTF-8 text.
    yaml.YAMLError
        If a workflow is not YAML.
    AttributeError
        If a job definition is not a mapping, so its ``env`` cannot be
        read.
    AssertionError
        If a workflow document or its jobs value is not a mapping.

    Examples
    --------
    >>> from workflow_reading import _temporary_workflow_directory
    >>> all_jobs.cache_clear()
    >>> wrapper_jobs.cache_clear()
    >>> with _temporary_workflow_directory(
    ...     {
    ...         "ci.yml": "jobs:\n  build:\n    env:\n"
    ...         "      RUSTC_WRAPPER: sccache\n",
    ...         "release.yaml": "jobs:\n  package:\n    env:\n"
    ...         "      RUSTC_WRAPPER: sccache\n",
    ...     }
    ... ):
    ...     identifiers = wrapper_job_ids()
    >>> wrapper_jobs.cache_clear()
    >>> all_jobs.cache_clear()
    >>> identifiers
    ['ci.yml:build', 'release.yaml:package']
    """
    return _job_ids(wrapper_jobs())


def step_index(
    definition: dict[str, typ.Any],
    predicate: typ.Callable[[dict[str, typ.Any]], bool],
) -> int | None:
    """Return the index of the first step satisfying a predicate.

    The index counts only mapping steps, because
    :func:`workflow_support.steps` drops anything else, so it can be
    compared with indices read from the same job's steps. ``None`` means
    no step matched; callers use that to report a missing step rather
    than to assume one exists.

    Parameters
    ----------
    definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.
    predicate : typing.Callable[[dict[str, typing.Any]], bool]
        A test applied to each step in turn.

    Returns
    -------
    int | None
        The zero-based index of the first matching step, or ``None``.

    Examples
    --------
    >>> definition = {
    ...     "steps": [{"run": "install"}, {"run": "build"}, {"run": "report"}]
    ... }
    >>> step_index(definition, lambda step: step["run"] == "build")
    1
    >>> step_index(definition, lambda step: step["run"] == "missing") is None
    True
    """
    return next(
        (index for index, step in enumerate(steps(definition)) if predicate(step)),
        None,
    )
