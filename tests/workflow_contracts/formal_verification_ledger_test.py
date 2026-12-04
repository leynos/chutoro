"""Contract binding the formal-verification ledger to the proof surface.

``docs/formal-verification-ledger.md`` records the production symbol, model,
representation relation, assumptions, substitutions, domain, tier or CI route,
connection check, and evidence class for every proof and model. This contract
checks only that the ledger and the repository still name the same surface:
every ``#[kani::proof]`` declaration has one row, every row names a real
declaration, each recorded tier matches the ``kani:`` recipe, and every default
Verus root appears in the ledger.

It cannot check semantic correspondence. A row can describe a connection that
does not exist, and this contract would still pass; that is why the ledger is
written as prose with an explicit evidence class rather than generated from the
manifest.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import collections
import re

import pytest

from kani_harness_reading import Inventory, discover
from kani_manifest_test import _entries
from kani_recipe_reading import selections
from workflow_support import ROOT

#: The ledger that this contract protects.
LEDGER_PATH = ROOT / "docs" / "formal-verification-ledger.md"

#: The Makefile that selects the default Verus roots.
MAKEFILE_PATH = ROOT / "Makefile"

#: The Kani table's columns, in their written order.
KANI_COLUMNS = (
    "package",
    "harness",
    "production",
    "model",
    "relation",
    "assumptions",
    "substitutions",
    "domain",
    "tier",
    "connection",
    "evidence",
)

#: The Verus table's columns, in their written order.
VERUS_COLUMNS = (
    "root",
    "production",
    "model",
    "relation",
    "assumptions",
    "connection",
    "evidence",
)

#: The tier values the ledger may record.
TIERS = frozenset({"fast", "full"})

#: The evidence classes the ledger may use.
EVIDENCE_CLASSES = frozenset(
    {
        "proved",
        "exhaustively tested over enumerated cases",
        "sampled",
        "not connected",
    }
)

#: A row that belongs to the Kani table: its first cell names a package.
KANI_ROW_PREFIX = "| `chutoro-"

#: A row that belongs to the Verus table: its first cell names a proof root.
VERUS_ROW_PREFIX = "| `verus/"

#: One default Verus root in the Makefile's assignment block.
VERUS_ROOT_RE = re.compile(r"verus/[A-Za-z0-9_./-]+\.rs")


class LedgerError(ValueError):
    """Raised when a ledger row cannot be read as the table it claims to be."""


def _ledger_text() -> str:
    """Return the ledger document."""
    return LEDGER_PATH.read_text(encoding="utf-8")


def _cells(line: str) -> list[str]:
    """Return one table row's cells, stripped and without the outer pipes."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _kani_rows(text: str) -> list[dict[str, str]]:
    """Return every Kani-table row as a column mapping.

    Rows with the wrong number of cells are rejected rather than skipped, so a
    cell containing an accidental pipe cannot hide a harness from the
    comparison.
    """
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.strip().startswith(KANI_ROW_PREFIX):
            continue
        cells = _cells(line)
        if len(cells) != len(KANI_COLUMNS):
            raise LedgerError(
                f"Kani ledger row has {len(cells)} cells, expected "
                f"{len(KANI_COLUMNS)}: {line!r}"
            )
        rows.append(dict(zip(KANI_COLUMNS, cells, strict=True)))
    return rows


def _verus_rows(text: str) -> list[dict[str, str]]:
    """Return every Verus-table row as a column mapping.

    A prose mention of a root is not a row: the entry must carry the
    production symbol, model, assumptions, connection check, and evidence
    class in the table's columns.
    """
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.strip().startswith(VERUS_ROW_PREFIX):
            continue
        cells = _cells(line)
        if len(cells) != len(VERUS_COLUMNS):
            raise LedgerError(
                f"Verus ledger row has {len(cells)} cells, expected "
                f"{len(VERUS_COLUMNS)}: {line!r}"
            )
        rows.append(dict(zip(VERUS_COLUMNS, cells, strict=True)))
    return rows


def _unquote(cell: str) -> str:
    """Return a backticked cell's value without its backticks."""
    return cell.strip().strip("`")


def _identity(row: dict[str, str]) -> tuple[str, str]:
    """Return a Kani row's package-and-harness identity."""
    return _unquote(row["package"]), _unquote(row["harness"])


def _default_verus_roots() -> list[str]:
    """Return the default ``VERUS_PROOF_FILES`` roots from the Makefile."""
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    start = text.index("VERUS_PROOF_FILES ?=")
    end = text.index("\n\n", start)
    return VERUS_ROOT_RE.findall(text[start:end])


@pytest.fixture(scope="module")
def inventory() -> Inventory:
    """Return the proof surface read from the tree once for the module."""
    return discover()


@pytest.fixture(scope="module")
def kani_rows() -> list[dict[str, str]]:
    """Return the ledger's Kani rows, validated for shape."""
    rows = _kani_rows(_ledger_text())
    assert rows, "the ledger must record at least one Kani harness"
    return rows


@pytest.fixture(scope="module")
def verus_rows() -> list[dict[str, str]]:
    """Return the ledger's Verus rows, validated for shape."""
    rows = _verus_rows(_ledger_text())
    assert rows, "the ledger must record at least one Verus root as a table row"
    return rows


@pytest.fixture(scope="module")
def manifest_tiers() -> dict[tuple[str, str], str]:
    """Return each manifest harness identity and its tier."""
    return {
        (entry["package"], entry["pretty_name"]): entry["tier"]
        for entry in _entries()
    }


def test_ledger_and_declarations_describe_the_same_harnesses(
    inventory: Inventory, kani_rows: list[dict[str, str]]
) -> None:
    """Every declaration has one row, and every row names a declaration.

    The two directions are reported separately: a missing row leaves a proof
    without a stated connection, while an undeclared row documents a proof
    that does not exist.
    """
    declared = {(proof.package, proof.pretty_name) for proof in inventory.proofs}
    listed = [_identity(row) for row in kani_rows]
    duplicates = sorted(
        identity
        for identity, count in collections.Counter(listed).items()
        if count > 1
    )
    assert not duplicates, (
        "the ledger records these harnesses more than once: "
        f"{duplicates!r}"
    )
    only_declared = sorted(declared - set(listed))
    only_listed = sorted(set(listed) - declared)
    assert not only_declared, (
        "these proof declarations have no ledger row, so their production "
        f"connection is unstated: {only_declared!r}"
    )
    assert not only_listed, (
        "these ledger rows name harnesses the tree does not declare: "
        f"{only_listed!r}"
    )


def test_ledger_tiers_match_the_kani_recipe(
    kani_rows: list[dict[str, str]],
    fast_recipe: str,
    manifest_tiers: dict[tuple[str, str], str],
) -> None:
    """The recorded tier must be the tier ``make kani`` actually runs.

    The fast set is compared directly with the recipe's selectors, not only
    with the manifest, so a ledger that agrees with the manifest while the
    recipe disagrees cannot pass.
    """
    recorded = {_identity(row): row["tier"] for row in kani_rows}
    assert set(recorded.values()) <= TIERS, (
        f"the ledger records an unknown tier: {sorted(set(recorded.values()) - TIERS)!r}"
    )

    selected = {
        (package, name)
        for package, names in selections(fast_recipe)
        for name in names
    }
    recorded_fast = {
        identity for identity, tier in recorded.items() if tier == "fast"
    }
    assert recorded_fast == selected, (
        "the ledger's fast tier must be exactly the kani: recipe's selectors; "
        f"missing {sorted(recorded_fast - selected)!r}, "
        f"unexpected {sorted(selected - recorded_fast)!r}"
    )

    disagreements = sorted(
        identity
        for identity, tier in recorded.items()
        if manifest_tiers.get(identity) != tier
    )
    assert not disagreements, (
        "the ledger's tiers must match the manifest's classification for these "
        f"harnesses: {disagreements!r}"
    )


def test_ledger_evidence_classes_are_known(
    kani_rows: list[dict[str, str]],
) -> None:
    """Every row states one of the four defined evidence classes."""
    unknown = sorted(
        {
            row["evidence"]
            for row in kani_rows
            if row["evidence"] not in EVIDENCE_CLASSES
        }
    )
    assert not unknown, (
        f"the ledger uses undefined evidence classes: {unknown!r}"
    )


def test_ledger_lists_every_default_verus_root(
    verus_rows: list[dict[str, str]],
) -> None:
    """Every root the Makefile passes to Verus has a full ledger row.

    A prose reference is not an entry: the row must carry the production
    symbol, model, assumptions, connection check, and evidence class.
    """
    roots = _default_verus_roots()
    assert roots, "the Makefile must select at least one default Verus root"
    listed = [_unquote(row["root"]) for row in verus_rows]
    duplicates = sorted(
        root for root, count in collections.Counter(listed).items() if count > 1
    )
    assert not duplicates, (
        f"the ledger records these Verus roots more than once: {duplicates!r}"
    )
    missing = sorted(set(roots) - set(listed))
    unexpected = sorted(set(listed) - set(roots))
    assert not missing, (
        f"these default Verus roots have no ledger row: {missing!r}"
    )
    assert not unexpected, (
        f"these Verus rows name roots the Makefile does not select: {unexpected!r}"
    )


def test_ledger_states_the_maintenance_rule() -> None:
    """The ledger tells a future author to record a new proof in the same change."""
    text = _ledger_text()
    assert "## Maintenance rule" in text, (
        "the ledger must keep a maintenance rule for new proofs"
    )
    assert "#[kani::proof]" in text, (
        "the maintenance rule must name the Kani declaration it covers"
    )