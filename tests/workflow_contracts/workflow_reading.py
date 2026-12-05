"""Read the workflow files the contract tests inspect.

This is the one filesystem and YAML boundary for the workflow contracts.
It exists apart from the in-memory vocabulary in ``workflow_support`` so
the fallible input/output, the parsed-document types, and the rest of the
contract helpers each carry one responsibility. ``workflow_support``
re-exports these names so callers keep a single import site.
"""

from __future__ import annotations

import typing as typ
from pathlib import Path

import yaml

from strict_yaml import parse_workflow_text

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = ROOT / ".github" / "workflows"
ACTIONLINT_CONFIG = ROOT / ".github" / "actionlint.yaml"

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
    """
    workflow = parse_workflow_text((WORKFLOW_DIR / name).read_text(encoding="utf-8"))
    if not isinstance(workflow, dict):
        msg = f"{name} must parse to a mapping"
        raise AssertionError(msg)
    return workflow
