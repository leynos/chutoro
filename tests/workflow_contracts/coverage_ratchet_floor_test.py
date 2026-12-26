"""Contract for the coverage ratchet floor and the retarget trigger.

The coverage ratchet compares a branch's whole-tree measurement with the
baseline written on a push to ``main``. A stacked branch lags trunk, so its
branch can sit below that baseline before its own work lands. The workflows
therefore resolve ``ratchet-floor`` to ``85`` for a pull request whose base is
not ``main`` and to ``0`` otherwise, keeping the strict dead-band on trunk and
for main-targeted pull requests. This module evaluates the expression as
written against the contexts that decide it, checks both workflows carry the
same expression, and checks that a retarget re-runs CI.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import re
import typing as typ

import pytest
from hypothesis import given
from hypothesis import strategies as st

from workflow_support import all_workflow_documents, jobs, triggers

#: One ``${{ ... }}`` expression, capturing its body.
_EXPRESSION = re.compile(r"\$\{\{\s*(.*?)\s*\}\}")

#: One token the floor expression uses: an operator, a quoted literal, or a
#: dotted context path. The leading whitespace belongs to the token so the
#: parser can require that the tokens cover the whole body.
_TOKEN = re.compile(
    r"\s*(\|\||&&|==|!=|\(|\)|'[^']*'|[A-Za-z_][A-Za-z0-9_.-]*)"
)

#: Run contexts and the floor each must resolve to.
_FLOOR_CONTEXTS = (
    ({"github.event_name": "pull_request", "github.base_ref": "main"}, "0"),
    (
        {
            "github.event_name": "pull_request",
            "github.base_ref": "10-1-2-shared-download-primitives",
        },
        "85",
    ),
    # Actions ignores case, so this base takes the strict comparison too.
    ({"github.event_name": "pull_request", "github.base_ref": "Main"}, "0"),
    ({"github.event_name": "push", "github.base_ref": ""}, "0"),
    ({"github.event_name": "workflow_dispatch", "github.base_ref": ""}, "0"),
)


class UnmodelledExpressionError(AssertionError):
    """Raised when an expression uses a form this contract does not model."""


def coverage_step(workflow: dict[str, typ.Any]) -> dict[str, typ.Any]:
    """Return the ``with`` mapping of a workflow's generate-coverage step.

    Parameters
    ----------
    workflow
        One parsed workflow document.

    Returns
    -------
    dict
        The generate-coverage step's inputs.

    Raises
    ------
    AssertionError
        If the workflow calls no generate-coverage step or gives it no inputs.
    """
    for job in jobs(workflow).values():
        for step in job.get("steps", []):
            if "generate-coverage" not in str(step.get("uses", "")):
                continue
            with_block = step.get("with")
            if not isinstance(with_block, dict):
                message = "generate-coverage must declare a with mapping"
                raise AssertionError(message)
            return with_block
    message = "the workflow must call generate-coverage"
    raise AssertionError(message)


def ratchet_floor_expression(workflow: dict[str, typ.Any]) -> str:
    """Return the generate-coverage ``ratchet-floor`` expression.

    Parameters
    ----------
    workflow
        One parsed workflow document.

    Returns
    -------
    str
        The expression exactly as written.

    Raises
    ------
    AssertionError
        If the step does not set a string ``ratchet-floor``.
    """
    value = coverage_step(workflow).get("ratchet-floor")
    if not isinstance(value, str):
        message = "generate-coverage must set a string ratchet-floor"
        raise AssertionError(message)
    return value


def evaluate(expression: str, context: dict[str, str]) -> str:
    """Return what a GitHub expression yields for one run context.

    Models the subset the floor uses: ``==``, ``!=``, ``&&``, ``||``,
    parentheses, quoted literals, and dotted context paths. As in Actions,
    ``&&`` returns its first falsey operand or its last operand, and ``||``
    returns its first truthy operand or its last. A non-empty string is
    truthy. String comparisons ignore case.

    Parameters
    ----------
    expression
        One ``${{ ... }}`` expression.
    context
        Context paths mapped to the values Actions would supply.

    Returns
    -------
    str
        The expression's string result.

    Raises
    ------
    UnmodelledExpressionError
        If the expression holds a form this model does not cover.

    Examples
    --------
    >>> context = {"github.event_name": "pull_request", "github.base_ref": "main"}
    >>> evaluate("${{ (github.event_name == 'pull_request' && github.base_ref != 'main') && '85' || '0' }}", context)
    '0'
    """
    parser = _Parser(_tokens(expression), context)
    value = parser.parse()
    if not isinstance(value, str):
        message = f"the expression yielded {value!r}, not a string"
        raise UnmodelledExpressionError(message)
    return value


def _tokens(expression: str) -> list[str]:
    """Return the expression body's tokens, refusing unmodelled text.

    Examples
    --------
    >>> _tokens("${{ a == 'b' && '85' }}")
    ['a', '==', "'b'", '&&', "'85'"]
    """
    match = _EXPRESSION.fullmatch(expression.strip())
    if match is None:
        message = f"not one ${{{{ ... }}}} expression: {expression!r}"
        raise UnmodelledExpressionError(message)
    body = match.group(1)
    tokens: list[str] = []
    position = 0
    while position < len(body):
        token = _TOKEN.match(body, position)
        if token is None:
            message = f"unmodelled text at {position} in {body!r}"
            raise UnmodelledExpressionError(message)
        tokens.append(token.group(1))
        position = token.end()
    return tokens


class _Parser:
    """Evaluate the token stream of one floor expression."""

    def __init__(self, tokens: list[str], context: dict[str, str]) -> None:
        """Start at the first token with the context used to resolve paths."""
        self._tokens = tokens
        self._context = context
        self._index = 0

    def parse(self) -> str | bool:
        """Return the expression's value, consuming every token."""
        value = self._or()
        if self._index != len(self._tokens):
            message = f"trailing tokens at {self._index}: {self._tokens!r}"
            raise UnmodelledExpressionError(message)
        return value

    def _or(self) -> str | bool:
        """Evaluate ``&&`` operands joined by ``||``."""
        value = self._and()
        while self._peek() == "||":
            self._advance()
            right = self._and()
            value = value if _truthy(value) else right
        return value

    def _and(self) -> str | bool:
        """Evaluate atoms joined by ``&&``."""
        value = self._atom()
        while self._peek() == "&&":
            self._advance()
            right = self._atom()
            value = right if _truthy(value) else value
        return value

    def _atom(self) -> str | bool:
        """Evaluate a group, a literal, a context path, or a comparison."""
        token = self._advance()
        if token == "(":
            value = self._or()
            closing = self._advance()
            if closing != ")":
                message = f"expected ')', found {closing!r}"
                raise UnmodelledExpressionError(message)
            return value
        left = _literal(token) if token.startswith("'") else self._context.get(token, "")
        operator = self._peek()
        if operator in ("==", "!="):
            self._advance()
            right = self._atom()
            is_equal = _fold_case(left) == _fold_case(right)
            return is_equal if operator == "==" else not is_equal
        return left

    def _peek(self) -> str | None:
        """Return the next token without consuming it, or None at the end."""
        if self._index >= len(self._tokens):
            return None
        return self._tokens[self._index]

    def _advance(self) -> str:
        """Consume and return the next token."""
        if self._index >= len(self._tokens):
            message = "the expression ended where another token was required"
            raise UnmodelledExpressionError(message)
        token = self._tokens[self._index]
        self._index += 1
        return token


def _literal(token: str) -> str:
    """Return the text inside a single-quoted string literal."""
    return token[1:-1]


def _fold_case(value: str | bool) -> str | bool:
    """Return a value as Actions compares it, ignoring ASCII letter case.

    Examples
    --------
    >>> [_fold_case(value) for value in ("Main", "main", True)]
    ['main', 'main', True]
    """
    if isinstance(value, bool):
        return value
    return re.sub("[A-Z]", lambda letter: letter.group().lower(), value)


def _truthy(value: str | bool) -> bool:
    """Return whether a GitHub expression value is truthy.

    Examples
    --------
    >>> [_truthy(value) for value in ("85", "", True, False)]
    [True, False, True, False]
    """
    return value if isinstance(value, bool) else value != ""


@pytest.mark.parametrize(
    ("context", "expected"),
    _FLOOR_CONTEXTS,
    ids=["main-target", "stacked-target", "case-variant", "push", "dispatch"],
)
def test_the_floor_is_strict_on_trunk_and_main_targets(
    context: dict[str, str], expected: str
) -> None:
    """A non-main pull request gets the floor; every other run is strict."""
    documents = all_workflow_documents()
    expression = ratchet_floor_expression(documents["ci.yml"])
    actual = evaluate(expression, context)
    assert actual == expected, (
        f"ci.yml gives a floor of {actual!r} for {context}, not {expected!r}"
    )


def test_the_publisher_carries_the_same_expression() -> None:
    """cv005 compares the raw text, so a divergence must fail here too."""
    documents = all_workflow_documents()
    publisher = ratchet_floor_expression(documents["coverage-main.yml"])
    gate = ratchet_floor_expression(documents["ci.yml"])
    assert publisher == gate, (
        f"coverage-main.yml has the floor {publisher!r}, but ci.yml has {gate!r}"
    )


def test_a_retarget_reruns_ci() -> None:
    """``edited`` covers a base-branch change, so a retarget re-runs the gate."""
    pull_request = triggers(all_workflow_documents()["ci.yml"])["pull_request"]
    assert isinstance(pull_request, dict), "pull_request must declare types"
    types = pull_request.get("types", [])
    assert "edited" in types, (
        f"ci.yml must run when a pull request is retargeted, but has types {types}"
    )


@pytest.fixture(scope="module")
def floor_expression() -> str:
    """Parse the workflow once, outside the per-example timing window."""
    return ratchet_floor_expression(all_workflow_documents()["ci.yml"])


@given(
    event=st.one_of(st.just("pull_request"), st.text()),
    base=st.one_of(st.sampled_from(("main", "Main", "MAIN")), st.text()),
)
def test_floor_for_arbitrary_event_and_base(
    floor_expression: str, event: str, base: str
) -> None:
    """Only stacked pull requests may relax the coverage comparison."""
    context = {"github.event_name": event, "github.base_ref": base}
    flags = re.ASCII | re.IGNORECASE
    is_pull_request = re.fullmatch("pull_request", event, flags) is not None
    is_trunk = re.fullmatch("main", base, flags) is not None
    expected = "85" if is_pull_request and not is_trunk else "0"
    actual = evaluate(floor_expression, context)
    assert actual == expected, (
        f"ci.yml gives a floor of {actual!r} for {context}, not {expected!r}"
    )
