"""Pin how :func:`rust_source_reading.function_body` picks a declaration.

A trait may declare a function without a body before an implementation, or a
free function, supplies one.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import pytest
from rust_source_reading import function_body

#: A trait method declared without a body.
BODYLESS = "trait Check {\n    fn check();\n}\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            BODYLESS + "impl Check for Unit {\n    fn check() { work(); }\n}\n",
            "{ work(); }",
            id="an-implementation-after-a-bodyless-declaration",
        ),
        pytest.param(
            BODYLESS + "fn check() { work(); }\n",
            "{ work(); }",
            id="a-free-function-after-a-bodyless-declaration",
        ),
        pytest.param(BODYLESS, None, id="only-a-bodyless-declaration"),
        pytest.param(
            "fn check(x: [u8; { 1 + 1 }]) { work(); }",
            "{ work(); }",
            id="a-constant-expression-brace-in-the-parameters",
        ),
    ],
)
def test_the_body_read_is_the_declarations_own(
    source: str, expected: str | None
) -> None:
    """The body read is that of the first declaration that has one."""
    assert function_body(source, "check") == expected, (
        f"`check` must read as {expected!r} from this source:\n{source}"
    )
