"""Run the supply-chain Make target against recording stubs.

`make deny` is the gate, so the contract that matters is the argv that
reaches cargo-deny and the status make reports. This module builds the two
stand-ins and runs the target; `deny_gate_test.py` keeps the assertions and
the policy checks, which keeps both files inside the 400-line limit
`AGENTS.md` sets.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from workflow_support import ROOT

#: Records each cargo-deny invocation, one argument per line, then exits with
#: the status the caller asks for.
CARGO_DENY_STUB = r"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" >> "$STUB_LOG"
exit "${STUB_STATUS:-0}"
"""

#: Stands in for `cargo`, dropping the `deny` subcommand name and handing the
#: rest to the recording cargo-deny, as cargo itself would.
CARGO_STUB = r"""#!/usr/bin/env bash
set -euo pipefail
[[ "${1:-}" == deny ]] || {
  printf 'unexpected cargo invocation: %s\n' "$*" >&2
  exit 64
}
shift
exec "$STUB_CARGO_DENY" "$@"
"""


def write_stub(path: Path, body: str) -> None:
    """Write an executable script at `path`."""
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


@dataclass(frozen=True)
class GateInvocation:
    """The argv cargo-deny received and the make process that sent it."""

    argv: list[str]
    completed: subprocess.CompletedProcess[str]


def run_make_deny(tmp_path: Path, status: int) -> GateInvocation:
    """Run `make deny` against stubs that record the cargo-deny argv.

    ``status`` is the exit status the cargo-deny stub reports, which lets a
    contract prove make does not mask a failure. The environment drops
    ``MAKEFLAGS`` and ``MFLAGS`` so an inherited ``-n`` cannot turn the run
    into a dry run, and drops ``CARGO`` so the recipe must use the stub named
    on the command line.

    Examples
    --------
    >>> run_make_deny(Path("/tmp/gate-example"), 0).argv[0]  # doctest: +SKIP
    '--locked'
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_stub(bin_dir / "cargo", CARGO_STUB)
    write_stub(bin_dir / "cargo-deny", CARGO_DENY_STUB)
    log = tmp_path / "invocations"
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"MAKEFLAGS", "MFLAGS", "CARGO"}
    }
    env |= {
        "STUB_CARGO_DENY": str(bin_dir / "cargo-deny"),
        "STUB_LOG": str(log),
        "STUB_STATUS": str(status),
    }
    completed = subprocess.run(
        ["make", "--no-print-directory", f"CARGO={bin_dir / 'cargo'}", "deny"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    argv = log.read_text(encoding="utf-8").splitlines()
    return GateInvocation(argv, completed)
