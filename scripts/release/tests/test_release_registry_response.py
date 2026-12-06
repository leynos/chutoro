"""Test the crates.io response parser at the HTTP status and schema boundary."""

import json

import pytest
from release_reconcile_crates import RegistryIndeterminate
from release_registry_response import RegistryResponseError, observe_registry_response

CHECKSUM = "f" * 64


def test_success_without_a_body_is_indeterminate() -> None:
    """Require a readable body before drawing a conclusion from HTTP 200."""
    assert isinstance(observe_registry_response(200, None), RegistryIndeterminate)


def test_a_history_without_a_stated_total_is_indeterminate() -> None:
    """A partial history cannot be classified as a complete absence."""
    body = json.dumps(
        {"crate": {}, "versions": [{"num": "1.0.0", "checksum": CHECKSUM}]}
    )

    assert isinstance(observe_registry_response(200, body), RegistryIndeterminate)


def test_history_rejects_a_non_object_record() -> None:
    """Never discard an unreadable entry that could be the intended version."""
    body = json.dumps({
        "crate": {"num_versions": 2},
        "versions": [{"num": "1.0.0", "checksum": CHECKSUM}, None],
    })

    with pytest.raises(RegistryResponseError, match="version record is not an object"):
        observe_registry_response(200, body)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"version": {"checksum": CHECKSUM}}, id="single-version"),
        pytest.param(
            {"crate": {"num_versions": 1}, "versions": [{"checksum": CHECKSUM}]},
            id="history",
        ),
    ],
)
def test_a_record_without_a_version_number_is_refused(
    payload: dict[str, object],
) -> None:
    """Refuse an unnumbered record rather than treating it as absent."""
    with pytest.raises(RegistryResponseError, match="no usable number"):
        observe_registry_response(200, json.dumps(payload))
