"""Read the collector's shell commands and interpreter invocations.

The collector must never execute content downloaded from an artefact. The
workflow and its extracted scripts are plain shell, so the contract reads
every command position and reports the ones that hand a file to an
interpreter. Keeping the scan here lets the workflow and script text share
one implementation, including command substitutions.

Re-use policy: import no test module here; the collector contract imports
this module. It is a support module, not a fixture collection.
"""

from __future__ import annotations

import re
import typing as typ

from ci_telemetry_support import COLLECTOR_SCRIPT_PATHS
from workflow_support import jobs, run_script, steps

#: Words that would execute downloaded content if handed a file to run.
INTERPRETER_COMMANDS = frozenset(
    {
        ".",
        "bash",
        "dash",
        "eval",
        "exec",
        "ksh",
        "node",
        "perl",
        "pwsh",
        "python",
        "python3",
        "ruby",
        "sh",
        "source",
        "zsh",
    }
)

#: Shell keywords and the negation operator that may precede the executable.
SHELL_KEYWORDS = frozenset(
    {"!", "do", "done", "elif", "else", "fi", "for", "if", "then", "until", "while"}
)

#: Scripts the collector may run through an interpreter on purpose.
TRUSTED_INTERPRETER_SCRIPTS = frozenset({"scripts/ci-telemetry-extract.py"})


def _is_assignment(token: str) -> bool:
    """Return whether a token is a leading shell variable assignment."""
    return "=" in token and not token.startswith(("$", "("))


def _is_prefix_token(token: str) -> bool:
    """Return whether a token is a shell keyword or an assignment."""
    return token in SHELL_KEYWORDS or _is_assignment(token)


def _skip_prefix_tokens(tokens: list[str]) -> list[str]:
    """Drop shell keywords and environment assignments before the command."""
    index = 0
    while index < len(tokens):
        if not _is_prefix_token(tokens[index]):
            return tokens[index:]
        index += 1
    return []


def _command_pair(tokens: list[str]) -> tuple[str, str]:
    """Return the command word and its first argument."""
    command = tokens[0].strip("'\"").removeprefix("./")
    argument = tokens[1].strip("'\"") if len(tokens) > 1 else ""
    return command, argument


def command_words(line: str) -> list[tuple[str, str]]:
    """Return the first word and argument of each simple command on a line.

    The split treats command substitutions as their own command position, so
    an interpreter hidden inside ``$(...)`` is still seen. Words in an echo
    message are not command positions and are not returned.
    """
    words = []
    for segment in re.split(r"\|\||&&|[|;]|\$\(", line):
        tokens = segment.strip(" \t()").split()
        if not tokens or tokens[0].startswith("#"):
            continue
        tokens = _skip_prefix_tokens(tokens)
        if tokens:
            words.append(_command_pair(tokens))
    return words


def script_lines(workflow: dict[str, typ.Any]) -> list[tuple[str, object, str]]:
    """Return every (job, step name, line) the collector executes.

    The workflow delegates its collection and publication programs to
    ``scripts/ci-telemetry-*.sh``, so the scan must follow those files as
    well as the inline steps. Otherwise moving a command out of the workflow
    would silently remove it from the downloaded-content check.
    """
    inline: list[tuple[str, object, str]] = [
        (name, step.get("name"), line)
        for name, definition in jobs(workflow).items()
        for step in steps(definition)
        for line in run_script(step).splitlines()
    ]
    extracted: list[tuple[str, object, str]] = [
        (path.name, path.name, line)
        for path in COLLECTOR_SCRIPT_PATHS
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return inline + extracted