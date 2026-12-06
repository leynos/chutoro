"""Persist registry observations for the offline release checks.

crates_io_transport_cli supplies response bodies, status codes and retry
diagnostics. This adapter writes them to the caller's paths so offline
policy can inspect the evidence without contacting crates.io.
"""

import json
import typing as typ

if typ.TYPE_CHECKING:
    import pathlib


def save_response(
    status_path: pathlib.Path,
    body_path: pathlib.Path,
    status: int,
    body: bytes,
) -> None:
    """Write response bytes and status for the offline policy CLI.

    Parameters
    ----------
    status_path, body_path : pathlib.Path
        Destinations for the HTTP status and response body.
    status : int
        HTTP status to record.
    body : bytes
        Response bytes to preserve.

    """
    body_path.write_bytes(body)
    status_path.write_text(f"{status}\n", encoding="ascii")


def save_download_report(
    report_path: pathlib.Path,
    *,
    attempts: int,
    status_class: str,
    elapsed_ms: int,
) -> None:
    """Write bounded archive-polling diagnostics without response data.

    Parameters
    ----------
    report_path : pathlib.Path
        Destination for the machine-readable retry summary.
    attempts : int
        Number of HTTP attempts made by the bounded polling loop.
    status_class : str
        Last received HTTP status class or the fixed ``unknown`` value.
    elapsed_ms : int
        Total monotonic duration of the polling loop in milliseconds.
    """
    report_path.write_text(
        json.dumps(
            {
                "attempts": attempts,
                "status_class": status_class,
                "elapsed_ms": elapsed_ms,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="ascii",
    )
