"""Shared helpers for the workflow contract tests.

The runner-placement, tool-install, and cache-ownership contracts all parse
the same eight workflow files, so the parsing and the small vocabulary they
share (what counts as a GitHub-hosted label, which shared action owns which
cache path) live here rather than being restated in each module.
"""

from __future__ import annotations

import re
import typing as typ
from pathlib import Path

import yaml

from strict_yaml import parse_workflow_text

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
ACTIONLINT_CONFIG = ROOT / ".github" / "actionlint.yaml"

#: actions/cache v6.1.0. Ubicloud's transparent cache proxy is confirmed to
#: intercept this version's traffic, which is what makes the deprecated
#: ubicloud/cache fork unnecessary. That is a compatibility fact about a
#: specific release, not a floating preference, so this pin is asserted by
#: value: a Dependabot bump must be revalidated against the proxy and this
#: constant updated deliberately. See the developers guide, "Workflow pins
#: and Dependabot".
CACHE_ACTION_SHA = "55cc8345863c7cc4c66a329aec7e433d2d1c52a9"

#: Labels served by GitHub's own hosted runner pool.
GITHUB_HOSTED_LABELS = frozenset(
    {
        "ubuntu-latest",
        "ubuntu-24.04",
        "ubuntu-22.04",
        "windows-latest",
        "macos-latest",
    }
)

#: Cache paths each shared action owns when its cache is left enabled. A
#: caller that also declares one of these paths would give it two owners
#: with competing keys, so the contract tests check both sides together.
SHARED_ACTION_OWNED_PATHS: typ.Final[dict[str, tuple[str, ...]]] = {
    "setup-rust": ("~/.cargo/registry", "~/.cargo/git", "~/.cache/uv"),
    "generate-coverage": (
        "~/.cargo/registry",
        "~/.cargo/git",
        "~/.cargo/bin/cargo-binstall",
        "~/.cargo/bin/cargo-llvm-cov",
        "~/.cargo/bin/cargo-nextest",
    ),
    "install-whitaker": (
        "~/.cargo/bin/whitaker-installer",
        "~/.local/share/whitaker",
    ),
}


#: GitHub accepts either extension for a workflow file. Matching only one
#: would let a workflow escape every contract below without failing a test.
WORKFLOW_SUFFIXES = ("*.yml", "*.yaml")


class WorkflowReadError(OSError):
    """Raised when a workflow file or directory cannot be read.

    Reading a workflow is fallible in ways that look nothing alike from
    the caller: the directory may be absent, a file may be missing, its
    bytes may not decode, or its text may not be YAML. Letting each
    raise its own type made the filesystem boundary invisible in the
    readings above it, which reported an unreadable file with whatever
    exception the failure happened to produce. One type, naming the
    path, is what lets a contract say it could not read a workflow
    rather than fail somewhere unrelated.
    """


def workflow_paths() -> list[Path]:
    """Return every workflow file, sorted for stable test identifiers.

    Both workflow suffixes are read, because GitHub accepts either and a
    contract that saw only one would let the other file escape every
    check. Sorting by full path is what keeps parametrized test
    identifiers in a stable order between runs.

    Returns
    -------
    list[pathlib.Path]
        The workflow files under :data:`WORKFLOW_DIR`, or an empty list
        when that directory holds none.

    Examples
    --------
    >>> paths = workflow_paths()
    >>> paths == sorted(paths)
    True
    >>> all(path.parent == WORKFLOW_DIR for path in paths)
    True
    >>> all(path.suffix in {".yml", ".yaml"} for path in paths)
    True
    """
    return sorted(
        path for suffix in WORKFLOW_SUFFIXES for path in WORKFLOW_DIR.glob(suffix)
    )


def read_workflow_text(path: Path) -> str:
    """Return one workflow file's raw text, or raise `WorkflowReadError`.

    Use this when a contract must see what the parser drops, such as a
    rule named only in a comment. The read and the decode both fail at
    this boundary, and both failures become :class:`WorkflowReadError`
    naming the path, so a contract can say it could not read a workflow
    rather than fail somewhere unrelated.

    Parameters
    ----------
    path : pathlib.Path
        The workflow file to read.

    Returns
    -------
    str
        The file's contents, decoded as UTF-8.

    Raises
    ------
    WorkflowReadError
        If the file cannot be read, or its bytes are not UTF-8 text.

    Examples
    --------
    >>> text = read_workflow_text(workflow_paths()[0])
    >>> isinstance(text, str) and bool(text)
    True
    >>> try:
    ...     read_workflow_text(WORKFLOW_DIR / "missing.yml")
    ... except WorkflowReadError:
    ...     print("unreadable")
    unreadable
    """
    # The failures are converted here rather than left to the caller: a
    # query that reads the filesystem is where the contract loses the
    # ability to name the file at fault.
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        message = f"{path} could not be read: {error}"
        raise WorkflowReadError(message) from error
    except UnicodeDecodeError as error:
        message = f"{path} is not UTF-8 text: {error}"
        raise WorkflowReadError(message) from error


def read_workflow_document(path: Path) -> object:
    """Return one workflow file's parsed document, or raise.

    The text is read first through :func:`read_workflow_text`, so a
    missing or undecodable file fails as :class:`WorkflowReadError`
    rather than as the exception the read happened to produce. A parse
    failure is converted at the same boundary, because a bare
    `yaml.YAMLError` does not say which workflow carried the fault.

    Parameters
    ----------
    path : pathlib.Path
        The workflow file to read and parse.

    Returns
    -------
    object
        The parsed top-level document, which a caller normally expects
        to be a mapping.

    Raises
    ------
    WorkflowReadError
        If the file cannot be read, is not UTF-8, or is not YAML.

    Examples
    --------
    >>> document = read_workflow_document(workflow_paths()[0])
    >>> isinstance(document, dict)
    True
    """
    text = read_workflow_text(path)
    try:
        return parse_workflow_text(text)
    except yaml.YAMLError as error:
        message = f"{path} is not YAML: {error}"
        raise WorkflowReadError(message) from error


def all_workflow_documents(
    directory: Path = WORKFLOW_DIR,
) -> dict[str, dict[str, typ.Any]]:
    """Return every workflow document in a directory, keyed by file name.

    The directory is checked before it is read. ``Path.glob`` yields
    nothing for a missing path and for a path that is not a directory, so
    without that guard this reading would return an empty mapping and
    every contract above it would pass having read no workflow at all.
    Documents whose top level is not a mapping are omitted, since there
    is no job or trigger to inspect in a scalar or list.

    Parameters
    ----------
    directory : pathlib.Path, optional
        The directory to read. Defaults to :data:`WORKFLOW_DIR`.

    Returns
    -------
    dict[str, dict[str, typing.Any]]
        Parsed workflow documents keyed by file name.

    Raises
    ------
    WorkflowReadError
        If the directory is missing or is not a directory, or if a
        workflow in it cannot be read or parsed.

    Examples
    --------
    >>> documents = all_workflow_documents()
    >>> set(documents) == set(workflow_names())
    True
    >>> try:
    ...     all_workflow_documents(WORKFLOW_DIR / "missing")
    ... except WorkflowReadError:
    ...     print("no directory")
    no directory
    """
    # `Path.glob` yields nothing for a missing path and for a path that
    # is not a directory, so without this guard the reading would return
    # an empty mapping and every contract above it would pass having
    # read no workflow at all.
    if not directory.is_dir():
        message = f"{directory} is not a directory, so no workflow was read"
        raise WorkflowReadError(message)
    paths = sorted(
        path for suffix in WORKFLOW_SUFFIXES for path in directory.glob(suffix)
    )
    documents: dict[str, dict[str, typ.Any]] = {}
    for path in paths:
        parsed = read_workflow_document(path)
        if isinstance(parsed, dict):
            documents[path.name] = parsed
    return documents


def workflow_names() -> list[str]:
    """Return every workflow file name, for parametrization.

    The names follow the order of :func:`workflow_paths`, so they are
    stable between runs. Parametrizing over this list is what makes a
    newly added workflow join the contracts without another edit.

    Returns
    -------
    list[str]
        Workflow file names, without their directory.

    Examples
    --------
    >>> names = workflow_names()
    >>> names == sorted(names)
    True
    >>> all(name.endswith((".yml", ".yaml")) for name in names)
    True
    """
    return [path.name for path in workflow_paths()]


def load_workflow(name: str) -> dict[str, typ.Any]:
    """Parse one workflow file into a mapping.

    The file is read from :data:`WORKFLOW_DIR` by name. The top level
    must be a mapping, because every contract below this one reads jobs
    or triggers from it; a scalar or list document is a defect in the
    workflow rather than something to skip.

    Parameters
    ----------
    name : str
        The workflow file name, such as ``"ci.yml"``. Callers are
        expected to pass a bare file name under :data:`WORKFLOW_DIR`;
        an absolute path replaces that directory, because the lookup
        joins with ``/``.

    Returns
    -------
    dict[str, typing.Any]
        The parsed workflow document.

    Raises
    ------
    OSError
        If the file cannot be read.
    yaml.YAMLError
        If the text is not YAML.
    AssertionError
        If the document's top level is not a mapping.

    Examples
    --------
    >>> workflow = load_workflow(workflow_names()[0])
    >>> isinstance(workflow, dict)
    True
    >>> isinstance(jobs(workflow), dict)
    True
    """
    workflow = parse_workflow_text((WORKFLOW_DIR / name).read_text(encoding="utf-8"))
    if not isinstance(workflow, dict):
        msg = f"{name} must parse to a mapping"
        raise AssertionError(msg)
    return workflow


def triggers(workflow: dict[str, typ.Any]) -> dict[str, typ.Any]:
    """Return the ``on:`` mapping (PyYAML parses a bare ``on`` as True).

    A workflow may spell the key either as the string ``"on"`` or as an
    unquoted ``on``, which YAML 1.1 reads as the boolean ``True``. Both
    spellings are accepted here so a contract asks what triggers a
    workflow without also depending on how the key was quoted.

    Parameters
    ----------
    workflow : dict[str, typing.Any]
        A parsed workflow document.

    Returns
    -------
    dict[str, typing.Any]
        The trigger mapping keyed by event name.

    Raises
    ------
    AssertionError
        If the workflow declares no ``on`` key or its value is not a
        mapping, such as the single scalar ``on: push``.

    Examples
    --------
    >>> triggers({"on": {"push": {}}})
    {'push': {}}
    >>> triggers({True: {"pull_request": {}}})
    {'pull_request': {}}
    """
    found = workflow.get("on", workflow.get(True))
    if not isinstance(found, dict):
        msg = "the workflow must declare an on: mapping"
        raise AssertionError(msg)
    return found


def jobs(workflow: dict[str, typ.Any]) -> dict[str, dict[str, typ.Any]]:
    """Return the workflow's jobs mapping.

    Parameters
    ----------
    workflow : dict[str, typing.Any]
        A parsed workflow document.

    Returns
    -------
    dict[str, dict[str, typing.Any]]
        Job definitions keyed by job name.

    Raises
    ------
    AssertionError
        If the workflow declares no ``jobs`` key or its value is not a
        mapping.

    Examples
    --------
    >>> jobs({"jobs": {"build": {"runs-on": "ubuntu-latest"}}})
    {'build': {'runs-on': 'ubuntu-latest'}}
    """
    found = workflow.get("jobs")
    if not isinstance(found, dict):
        msg = "the workflow must declare jobs"
        raise AssertionError(msg)
    return found


def job(workflow_name: str, job_name: str) -> dict[str, typ.Any]:
    """Load one named job from a workflow.

    Parameters
    ----------
    workflow_name : str
        The workflow file name, such as ``"ci.yml"``.
    job_name : str
        The job's key under ``jobs:``.

    Returns
    -------
    dict[str, typing.Any]
        The named job definition.

    Raises
    ------
    AssertionError
        If the workflow has no such job, or the job is not a mapping.
    OSError
        If the workflow cannot be read.
    yaml.YAMLError
        If the workflow is not YAML.

    Examples
    --------
    >>> definition = job("ci.yml", "build-test")
    >>> isinstance(definition, dict)
    True
    """
    found = jobs(load_workflow(workflow_name)).get(job_name)
    if not isinstance(found, dict):
        msg = f"{workflow_name} must declare {job_name}"
        raise AssertionError(msg)
    return found


def steps(job_definition: dict[str, typ.Any]) -> list[dict[str, typ.Any]]:
    """Return a job's steps, or an empty list for a reusable-workflow call.

    Only mapping entries are returned. A reusable workflow call declares
    ``uses`` and no ``steps``, so it reads as having none without the
    caller needing a second test for that shape.

    Parameters
    ----------
    job_definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.

    Returns
    -------
    list[dict[str, typing.Any]]
        The job's step mappings, in declaration order; empty when the job
        declares no steps.

    Examples
    --------
    >>> steps({"steps": [{"run": "true"}, "a note", {"run": "false"}]})
    [{'run': 'true'}, {'run': 'false'}]
    >>> steps({"uses": "org/repo/.github/workflows/ci.yml@main"})
    []
    """
    found = job_definition.get("steps", [])
    return [step for step in found if isinstance(step, dict)]


def runner_labels(job_definition: dict[str, typ.Any]) -> list[str]:
    """Return a job's ``runs-on`` labels as a list.

    A scalar becomes a one-element list and a list keeps only its string
    entries. Any other shape, including a runner group mapping or a
    missing key, reads as no labels. A conditional ``runs-on``
    expression is returned as one raw string here; use
    :func:`conditional_runner` to read the labels its arms choose
    between.

    Parameters
    ----------
    job_definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.

    Returns
    -------
    list[str]
        The declared labels, in order, or an empty list when ``runs-on``
        cannot be read as labels.

    Examples
    --------
    >>> runner_labels({"runs-on": "ubuntu-latest"})
    ['ubuntu-latest']
    >>> runner_labels({"runs-on": ["self-hosted", "linux", 1]})
    ['self-hosted', 'linux']
    >>> runner_labels({"runs-on": {"group": "estate"}})
    []
    >>> runner_labels({})
    []
    """
    runs_on = job_definition.get("runs-on")
    if isinstance(runs_on, str):
        return [runs_on]
    if isinstance(runs_on, list):
        return [label for label in runs_on if isinstance(label, str)]
    return []


#: The guard that keeps a scheduled run of a lane off a paid runner.
PULL_REQUEST_EVENT_GUARD = "pull-request event"

#: The guard that keeps a fork's pull request off a paid runner. A fork
#: cannot obtain one at all, so the lane would not start without it.
NON_FORK_GUARD = "non-fork head"

#: The guard that keeps a Dependabot pull request off a paid runner. Hosted
#: minutes cost nothing on a public repository, and Dependabot opens many
#: pull requests.
NON_DEPENDABOT_GUARD = "non-Dependabot author"

#: The whole of a conditional ``runs-on``: one condition, then the label
#: taken when it holds and the label taken when it does not. Parsing the
#: outer shape and the condition separately is what lets the contracts ask
#: which guards a lane carries rather than merely whether it is paid.
CONDITIONAL_RUNS_ON = re.compile(
    r"^\$\{\{\s*(?P<condition>.+?)\s*"
    r"&&\s*'(?P<when_true>[^']+)'\s*"
    r"\|\|\s*'(?P<when_false>[^']+)'\s*\}\}$"
)

#: The fork test, written the one way the estate writes it.
_FORK_TEST = "github.event.pull_request.head.repo.fork"

#: The Dependabot test: the pull request's author, not ``github.actor``. The
#: actor is whoever triggered the run, so a person pushing to a Dependabot
#: branch would flip the runner.
_DEPENDABOT_TEST = "github.event.pull_request.user.login == 'dependabot[bot]'"
_NOT_DEPENDABOT_TEST = "github.event.pull_request.user.login != 'dependabot[bot]'"

#: The condition a lane that only ever runs on pull requests carries.
_HOSTED_TEST = f"({_FORK_TEST} || {_DEPENDABOT_TEST})"

#: Each condition atom the contracts recognize, and the guard it supplies.
#: Exact strings, not patterns: a looser match would accept a condition
#: that tests a sibling field and report it as the guard it is not.
_GUARD_ATOMS: typ.Final[dict[str, str]] = {
    "github.event_name == 'pull_request'": PULL_REQUEST_EVENT_GUARD,
    f"!{_FORK_TEST}": NON_FORK_GUARD,
    _NOT_DEPENDABOT_TEST: NON_DEPENDABOT_GUARD,
}


class ConditionalRunner(typ.NamedTuple):
    """The two labels a conditional ``runs-on`` chooses between."""

    paid: str
    otherwise: str
    guards: frozenset[str]


def _parse_guards(condition: str) -> frozenset[str] | None:
    """Return the guards a positive condition supplies, or ``None``."""
    atoms = [atom.strip() for atom in condition.split("&&")]
    guards = {_GUARD_ATOMS.get(atom) for atom in atoms}
    if None in guards:
        return None
    return frozenset(typ.cast("set[str]", guards))


def _runner_from_arms(
    condition: str, when_true: str, when_false: str
) -> ConditionalRunner | None:
    """Return the runner a recognized condition and its two arms describe.

    The fork-or-Dependabot condition puts the hosted label first, so the paid
    label is the falsy arm; the positive event conditions put it first.
    """
    if condition == _HOSTED_TEST:
        return ConditionalRunner(
            when_false,
            when_true,
            frozenset({NON_FORK_GUARD, NON_DEPENDABOT_GUARD}),
        )
    guards = _parse_guards(condition)
    if guards is None:
        return None
    return ConditionalRunner(when_true, when_false, guards)


def conditional_runner(
    job_definition: dict[str, typ.Any],
) -> ConditionalRunner | None:
    """Return the labels and guards of a conditional ``runs-on``.

    Two shapes are recognized, and only two. A lane that runs only on pull
    requests names the fork and Dependabot tests first, because those are the
    cases that must fall back; a lane that also serves a schedule names the positive
    conditions first and joins them with ``&&``. Both are normalized here
    to the label a non-fork pull request takes, the label everything else
    takes, and the guards the condition actually supplies, so a contract
    can require a guard rather than infer it from the shape.

    Anything else returns ``None``, including a condition that tests a
    sibling field. That narrowness is the point: a parser that accepted
    any condition would report its arms as though these guards had chosen
    them.

    Parameters
    ----------
    job_definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.

    Returns
    -------
    ConditionalRunner | None
        The paid label, the fallback label and the guards; ``None`` when
        ``runs-on`` names a label outright or uses an unrecognized
        condition, so the caller can fall back to :func:`runner_labels`.

    Examples
    --------
    A lane that only ever runs on a pull request guards the fork and the
    Dependabot author:

    >>> both = conditional_runner(
    ...     {
    ...         "runs-on": "${{ (github.event.pull_request.head.repo.fork"
    ...         " || github.event.pull_request.user.login == 'dependabot[bot]')"
    ...         " && 'ubuntu-latest' || 'ubicloud-standard-2' }}"
    ...     }
    ... )
    >>> both.paid, sorted(both.guards)
    ('ubicloud-standard-2', ['non-Dependabot author', 'non-fork head'])

    A lane that also serves a cron guards both, and the guards are what a
    contract reads:

    >>> cron = conditional_runner(
    ...     {
    ...         "runs-on": "${{ github.event_name == 'pull_request'"
    ...         " && !github.event.pull_request.head.repo.fork"
    ...         " && github.event.pull_request.user.login != 'dependabot[bot]'"
    ...         " && 'ubicloud-standard-2' || 'ubuntu-latest' }}"
    ...     }
    ... )
    >>> cron.paid, sorted(cron.guards)
    ('ubicloud-standard-2', ['non-Dependabot author', 'non-fork head', 'pull-request event'])

    A plain label, or a condition on some other field, is not one of these:

    >>> conditional_runner({"runs-on": "ubuntu-latest"}) is None
    True

    Neither is a declaration whose expression carries a line break, which a
    folded scalar produces when its continuation is indented deeper than
    its key. The break is written with ``chr(10)`` rather than an escape,
    because a docstring holding the escape would end this example's line:

    >>> broken = (
    ...     "${{ (github.event.pull_request.head.repo.fork"
    ...     + chr(10)
    ...     + "|| github.event.pull_request.user.login == 'dependabot[bot]')"
    ...     + " && 'ubuntu-latest' || 'ubicloud-standard-2' }}"
    ... )
    >>> conditional_runner({"runs-on": broken}) is None
    True
    """
    runs_on = job_definition.get("runs-on")
    if not isinstance(runs_on, str) or "\n" in runs_on.strip():
        # A value carrying a line break reads as no conditional runner at
        # all, so `test_no_runs_on_declaration_carries_a_line_break`
        # reports it rather than this reader parsing through it. The
        # pattern's inter-token whitespace class would otherwise absorb
        # the break and return the right labels and the right guard for a
        # declaration nobody meant to write.
        return None
    match = CONDITIONAL_RUNS_ON.match(runs_on.strip())
    if match is None:
        return None
    return _runner_from_arms(
        match.group("condition"), match.group("when_true"), match.group("when_false")
    )


def is_reusable_call(job_definition: dict[str, typ.Any]) -> bool:
    """Report whether the job delegates to a reusable workflow.

    The test is the presence of a ``uses`` key. GitHub does not allow
    ``steps`` alongside it, so a reusable caller legitimately has no
    steps and no runner of its own.

    Parameters
    ----------
    job_definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.

    Returns
    -------
    bool
        True when the job calls a reusable workflow.

    Examples
    --------
    >>> is_reusable_call({"uses": "org/repo/.github/workflows/ci.yml@main"})
    True
    >>> is_reusable_call({"runs-on": "ubuntu-latest"})
    False
    """
    return "uses" in job_definition


def is_pull_request_only(job_definition: dict[str, typ.Any]) -> bool:
    """Report whether a job's condition names the pull-request event.

    The test is a substring match on the ``if`` value, not a parse. It
    answers True whenever ``github.event_name == 'pull_request'``
    appears, including in a condition that also names another event, so
    it is a reading of how the condition was written rather than a proof
    that no other event can reach the job. A missing or non-string
    condition is not pull-request-only.

    Parameters
    ----------
    job_definition : dict[str, typing.Any]
        One job, as parsed from a workflow document.

    Returns
    -------
    bool
        True when the condition text contains the pull-request event
        test.

    Examples
    --------
    >>> is_pull_request_only({"if": "github.event_name == 'pull_request'"})
    True
    >>> is_pull_request_only({"if": "github.event_name == 'push'"})
    False
    >>> is_pull_request_only({})
    False
    """
    condition = job_definition.get("if")
    if not isinstance(condition, str):
        return False
    return "github.event_name == 'pull_request'" in condition


def declared_cache_paths(step: dict[str, typ.Any]) -> list[str]:
    """Return the paths a cache step declares, one per line.

    ``actions/cache`` accepts a multi-line ``path`` input, and a step
    may declare several archives at once. Blank lines are dropped and
    surrounding whitespace is stripped, so the returned strings compare
    as written rather than as indented YAML.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    list[str]
        The declared paths, in declaration order; empty when the step
        has no ``with.path``.

    Examples
    --------
    >>> path = chr(10).join(["~/.cargo/bin", "~/.cache/uv", ""])
    >>> declared_cache_paths({"with": {"path": path}})
    ['~/.cargo/bin', '~/.cache/uv']
    >>> declared_cache_paths({"with": {"key": "cache-key"}})
    []
    """
    with_block = step.get("with")
    if not isinstance(with_block, dict):
        return []
    path = with_block.get("path")
    if not isinstance(path, str):
        return []
    return [line.strip() for line in path.splitlines() if line.strip()]


def uses_reference(step: dict[str, typ.Any]) -> str:
    """Return a step's ``uses`` value, or the empty string.

    A step that runs a script has no ``uses`` value, and returning an
    empty string rather than ``None`` lets a caller test, match, or split
    the reference without first testing its type.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    str
        The action reference, or ``""`` when the step declares none.

    Examples
    --------
    >>> uses_reference({"uses": "actions/cache@v4"})
    'actions/cache@v4'
    >>> uses_reference({"run": "make test"})
    ''
    """
    reference = step.get("uses")
    return reference if isinstance(reference, str) else ""


def run_script(step: dict[str, typ.Any]) -> str:
    """Return a step's ``run`` script, or the empty string.

    An action step has no script, and returning an empty string rather
    than ``None`` lets a caller search or compare the text without first
    testing its type.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    str
        The script text, or ``""`` when the step declares none.

    Examples
    --------
    >>> run_script({"run": "make test"})
    'make test'
    >>> run_script({"uses": "actions/cache@v4"})
    ''
    """
    script = step.get("run")
    return script if isinstance(script, str) else ""


#: The shared action that installs the provers, which a prover job must call.
INSTALL_PROVER_ACTION = "leynos/shared-actions/.github/actions/install-prover-tools"


def installs_prover(step: dict[str, typ.Any], tool: str) -> bool:
    """Return whether a step installs *tool* through the shared action, SHA-pinned.

    The action must be :data:`INSTALL_PROVER_ACTION`, its ref must be a
    full forty-character commit SHA, and ``tool`` must appear in the
    space-separated ``with.tools`` input. Requiring the SHA here is what
    keeps a floating tag from passing as a reviewed installer.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.
    tool : str
        The prover name the step must install, such as ``"kani"``.

    Returns
    -------
    bool
        True when every part of that contract holds.

    Examples
    --------
    >>> sha = "a" * 40
    >>> installs_prover(
    ...     {
    ...         "uses": f"{INSTALL_PROVER_ACTION}@{sha}",
    ...         "with": {"tools": "kani verus"},
    ...     },
    ...     "kani",
    ... )
    True
    >>> installs_prover(
    ...     {
    ...         "uses": f"{INSTALL_PROVER_ACTION}@main",
    ...         "with": {"tools": "kani"},
    ...     },
    ...     "kani",
    ... )
    False
    >>> installs_prover(
    ...     {
    ...         "uses": f"{INSTALL_PROVER_ACTION}@{sha}",
    ...         "with": {"tools": "verus"},
    ...     },
    ...     "kani",
    ... )
    False
    """
    action, _, pin = uses_reference(step).partition("@")
    inputs = step.get("with")
    tools = str(inputs.get("tools", "")).split() if isinstance(inputs, dict) else []
    return (
        action == INSTALL_PROVER_ACTION
        and re.fullmatch(r"[0-9a-f]{40}", pin) is not None
        and tool in tools
    )


def shared_action_name(reference: str) -> str | None:
    """Return the shared action's directory name, if the step uses one.

    The shared-actions repository nests its actions under
    ``leynos/shared-actions/.github/actions/``. Only that prefix is
    recognized; an unrelated action, even one with the same final
    directory name, returns ``None`` so a cache-ownership rule cannot
    mistake it for a shared action.

    Parameters
    ----------
    reference : str
        A step's ``uses`` value.

    Returns
    -------
    str | None
        The action directory name, or ``None`` when the reference is
        not a shared action.

    Examples
    --------
    >>> shared_action_name(
    ...     "leynos/shared-actions/.github/actions/setup-rust@abc123"
    ... )
    'setup-rust'
    >>> shared_action_name("actions/cache@v4") is None
    True
    """
    prefix = "leynos/shared-actions/.github/actions/"
    if not reference.startswith(prefix):
        return None
    return reference.removeprefix(prefix).split("@", 1)[0]


def cache_is_enabled(step: dict[str, typ.Any]) -> bool:
    """Report whether a shared action step left its own cache enabled.

    A shared action caches by default when it has a cache at all, so a
    step with no ``with`` block is enabled. ``cache-provider: external``
    hands the cache to a step the caller writes, and the boolean
    ``enable-cache: false`` switches it off. The comparison is against
    the boolean, so a quoted ``"false"`` from YAML is not read as
    disabling the cache.

    Parameters
    ----------
    step : dict[str, typing.Any]
        One step, as parsed from a workflow document.

    Returns
    -------
    bool
        True when the action's own cache remains enabled.

    Examples
    --------
    >>> cache_is_enabled({})
    True
    >>> cache_is_enabled({"with": {"cache-provider": "external"}})
    False
    >>> cache_is_enabled({"with": {"enable-cache": False}})
    False
    """
    with_block = step.get("with")
    if not isinstance(with_block, dict):
        return True
    if with_block.get("cache-provider") == "external":
        return False
    return with_block.get("enable-cache") is not False
