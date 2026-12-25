"""Pin how a bare call resolves across the modules of one source file.

:mod:`rust_call_graph` carries a spawn's cost from a helper to its callers.
These cases hold that resolution to the caller's lexical scope.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
from rust_test_discovery import compile_contract_tests

#: A module holding a costly ``check``, beside a cheap one at the file's root.
ISOLATED = (
    'mod isolated {\n    fn check() { Command::new("cargo"); }\n}\nfn check() {}\n'
)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            ISOLATED + "#[test]\nfn caller() { check(); }",
            [],
            id="a-namesake-in-another-module-lends-no-cost",
        ),
        pytest.param(
            "mod costly {\n"
            '    fn check() { Command::new("cargo"); }\n'
            "    #[test]\n"
            "    fn caller() { check(); }\n"
            "}\n"
            "fn check() {}\n",
            ["caller"],
            id="a-call-reaches-the-helper-of-its-own-module",
        ),
        pytest.param(
            'fn check() { Command::new("cargo"); }\n'
            "mod outer {\n"
            "    mod tests {\n"
            "        use super::super::*;\n"
            "        #[test]\n"
            "        fn caller() { check(); }\n"
            "    }\n"
            "}\n",
            ["caller"],
            id="a-call-falls-back-through-enclosing-modules",
        ),
        pytest.param(
            'fn check() { Command::new("cargo"); }\n'
            "mod cheap {\n"
            "    fn check() {}\n"
            "    #[test]\n"
            "    fn caller() { check(); }\n"
            "}\n",
            [],
            id="the-nearest-declaration-wins",
        ),
        pytest.param(
            "mod first {\n"
            '    const OPEN: &str = "mod x { {";\n'
            '    fn check() { Command::new("cargo"); }\n'
            "}\n"
            "mod second {\n"
            "    #[test]\n"
            "    fn caller() { check(); }\n"
            "}\n",
            [],
            id="a-quoted-brace-does-not-move-a-module-boundary",
        ),
    ],
)
def test_a_bare_call_resolves_by_module_scope(source: str, expected: list[str]) -> None:
    """Cost follows the declaration in scope, not every one of its name."""
    assert compile_contract_tests(source) == expected, (
        f"the discovery must read {expected!r} from this source:\n{source}"
    )
