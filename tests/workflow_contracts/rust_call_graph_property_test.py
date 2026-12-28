"""Property-test how a bare call resolves across nested modules.

The example cases in :mod:`rust_call_graph_test` pin particular layouts. These
generate inline ``mod`` trees whose modules declare same-named free functions,
some costly and some cheap, and compare the discovery with a small model of
lexical scope written here.

Run via ``make test-workflow-contracts``.
"""

from __future__ import annotations

import typing as typ

from hypothesis import given, settings
from hypothesis import strategies as st
from rust_test_discovery import compile_contract_tests

#: Few names, so that modules declare namesakes often.
NAMES: typ.Final[tuple[str, ...]] = ("alpha", "beta", "gamma")


class Helper(typ.NamedTuple):
    """A free function: whether it spawns, and the names it calls bare."""

    spawns: bool
    calls: frozenset[str]


class Module(typ.NamedTuple):
    """One module's helpers, its test's calls and its child modules."""

    helpers: dict[str, Helper]
    test_calls: frozenset[str]
    children: list[Module]


CALLS = st.frozensets(st.sampled_from(NAMES), max_size=2)
HELPERS = st.dictionaries(
    st.sampled_from(NAMES),
    st.builds(Helper, spawns=st.booleans(), calls=CALLS),
)
MODULES = st.recursive(
    st.builds(Module, HELPERS, CALLS, st.just([])),
    lambda children: st.builds(Module, HELPERS, CALLS, st.lists(children, max_size=2)),
    max_leaves=5,
)

#: A module's ancestors and itself, the file's root first.
type Path = tuple[Module, ...]


def _paths(path: Path) -> typ.Iterator[Path]:
    """Yield the path to every module at or below the end of ``path``."""
    yield path
    for child in path[-1].children:
        yield from _paths((*path, child))


def _nearest(path: Path, name: str) -> Path | None:
    """Return the path to the nearest enclosing module declaring ``name``."""
    lengths = range(len(path), 0, -1)
    return next((path[:n] for n in lengths if name in path[n - 1].helpers), None)


def _reaches_spawn(
    path: Path, calls: frozenset[str], seen: set[tuple[int, str]]
) -> bool:
    """Report whether bare calls made at ``path`` lead to a spawn.

    ``seen`` ends recursion between helpers.
    """
    for name in calls:
        home = _nearest(path, name)
        if home is None or (id(home[-1]), name) in seen:
            continue
        seen.add((id(home[-1]), name))
        helper = home[-1].helpers[name]
        if helper.spawns or _reaches_spawn(home, helper.calls, seen):
            return True
    return False


def _statements(calls: frozenset[str]) -> str:
    """Render bare calls of each name."""
    return " ".join(f"{name}();" for name in sorted(calls))


def _render(module: Module, numbers: dict[int, int]) -> str:
    """Render a module's items, each declaration starting its own line."""
    lines = [
        f"fn {name}() {{ "
        + ('Command::new("cargo"); ' if helper.spawns else "")
        + f"{_statements(helper.calls)} }}"
        for name, helper in module.helpers.items()
    ]
    number = numbers[id(module)]
    lines.append(
        f"#[test]\nfn caller_{number}() {{ {_statements(module.test_calls)} }}"
    )
    lines += [
        f"mod inner_{numbers[id(child)]} {{\n{_render(child, numbers)}\n}}"
        for child in module.children
    ]
    return "\n".join(lines)


@settings(max_examples=150, derandomize=True)
@given(root=MODULES)
def test_a_caller_is_costly_exactly_when_its_scope_reaches_a_spawn(
    root: Module,
) -> None:
    """Cost follows the nearest enclosing declaration of each called name."""
    paths = list(_paths((root,)))
    numbers = {id(path[-1]): number for number, path in enumerate(paths)}
    source = _render(root, numbers)
    expected = {
        f"caller_{numbers[id(path[-1])]}"
        for path in paths
        if _reaches_spawn(path, path[-1].test_calls, set())
    }

    found = compile_contract_tests(source)
    assert sorted(found) == sorted(expected), f"read {found!r} from:\n{source}"
