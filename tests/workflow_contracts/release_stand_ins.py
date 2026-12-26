"""Write executable stand-ins that record the arguments they receive."""

import shlex
import stat
from pathlib import Path

#: A ``cargo`` stand-in fragment. For each path patch in ``argv`` it records the
#: patch, whether that directory holds a manifest while Cargo runs, and the
#: working directory, to ``$MANIFESTS/patches``.
RECORD_PATCHES = (
    'for argument in "${argv[@]}"; do\n'
    "  [[ $argument == patch.crates-io.* ]] || continue\n"
    '  path=${argument#*path=\\"}; path=${path%\\"}; state=missing\n'
    "  [[ ! -f $path/Cargo.toml ]] || state=unpacked\n"
    '  printf "%s\\t%s\\t%s\\n" "$argument" "$state" "$PWD" >>"$MANIFESTS/patches"\n'
    "done\n"
)


def stand_in(directory: Path, name: str, log: Path, body: str = "") -> None:
    """Write an executable that records its arguments, then runs ``body``."""
    script = directory / name
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s %s\\n" {shlex.quote(name)} "$*" >>{shlex.quote(str(log))}\n'
        f"{body}\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
