"""Property-test how nested-build discovery follows local helper chains.

The example cases in :mod:`rust_test_discovery_test` pin particular shapes.
These generate acyclic chains of any length, declared in any order, so the
fixed point in :mod:`rust_test_discovery` is held to the rule itself: a test
pays a build's cost only when bare calls lead from it to a spawn.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

from hypothesis import given, settings
from hypothesis import strategies as st
from rust_test_discovery import compile_contract_tests

#: Mentions of a helper that are not a bare call of it.
DECOYS: typ.Final[tuple[str, ...]] = (
    "value.{name}();",
    "value. {name}();",
    "value.\n{name}();",
    "value.{name}::<()>();",
    "other::{name}();",
    "other::{name}::<(u8,)>();",
    "Self::{name}();",
    'let message = "{name}(";',
)


#: Generic arguments a bare call may carry, including none.
TURBOFISH: typ.Final[tuple[str, ...]] = (
    "",
    "::<()>",
    "::<(u8,)>",
    "::<Vec<(u8, u8)>>",
    "::<fn() -> u8>",
)


class Link(typ.NamedTuple):
    """How one caller refers to the next helper in the chain."""

    is_called: bool
    decoys: list[str]
    turbofish: str

    def body(self, name: str) -> str:
        """Render the statements that refer to the helper called ``name``."""
        call = [f"{name}{self.turbofish}();"] if self.is_called else []
        return " ".join([decoy.format(name=name) for decoy in self.decoys] + call)


#: A link per caller: the test first, then every helper but the innermost.
LINKS = st.lists(
    st.builds(
        Link,
        is_called=st.sampled_from((True, True, True, False)),
        decoys=st.lists(st.sampled_from(DECOYS), max_size=3),
        turbofish=st.sampled_from(TURBOFISH),
    ),
    min_size=1,
    max_size=6,
)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(links=LINKS, leaf_spawns=st.booleans(), order=st.randoms())
def test_only_bare_calls_carry_a_spawn_up_a_helper_chain(
    links: list[Link], leaf_spawns: bool, order: typ.Any
) -> None:
    """The outer test is found exactly when bare calls reach a spawn."""
    names = [f"helper_{depth}" for depth in range(len(links))]
    leaf = 'Command::new("cargo");' if leaf_spawns else "assert!(true);"
    declarations = [f"#[test]\nfn outer() {{ {links[0].body(names[0])} }}"]
    declarations += [
        f"fn {name}() {{ {link.body(callee)} }}"
        for name, link, callee in zip(names, links[1:], names[1:])
    ]
    declarations.append(f"fn {names[-1]}() {{ {leaf} }}")
    order.shuffle(declarations)
    source = "\n".join(declarations)

    reaches_spawn = leaf_spawns and all(link.is_called for link in links)

    found = compile_contract_tests(source)
    assert found == (["outer"] if reaches_spawn else []), (
        f"read {found!r} from this source:\n{source}"
    )
