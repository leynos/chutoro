"""Write executable stand-ins that record the arguments they receive."""

import shlex
import stat
from pathlib import Path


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
