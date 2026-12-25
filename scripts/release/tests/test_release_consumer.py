"""Specify the registry consumer built from the tested documentation."""

import pathlib
import tomllib

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from release_consumer import (
    CLI_CASES,
    LIBRARY_CRATES,
    PUBLISHED_CRATES,
    RUST_EXAMPLES,
    ConsumerError,
    ConsumerFloor,
    assert_registry,
    consumer_manifest,
    declared_floor,
    external_crate_roots,
    load_examples,
    main,
    materialize,
    parse_document,
)

REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parents[3]
VERSION = "0.1.0-alpha1"
SOURCE = "registry+https://github.com/rust-lang/crates.io-index"


def _metadata(*packages: dict[str, object]) -> dict[str, object]:
    """Return Cargo metadata carrying ``packages``."""
    return {"packages": list(packages)}


def _package(name: str, *, version: str = VERSION, source: object = SOURCE) -> dict[str, object]:
    """Return one resolved package."""
    return {"name": name, "version": version, "source": source}


def test_the_published_documents_register_every_selected_example() -> None:
    """A selected example that the documents dropped stops the consumer."""
    examples = load_examples(REPOSITORY_ROOT)

    selected = [
        *RUST_EXAMPLES,
        *(
            f"{prefix}-{part}"
            for prefix in CLI_CASES
            for part in ("corpus", "run", "output")
        ),
    ]
    for identifier in selected:
        assert identifier in examples, identifier
    for identifier in RUST_EXAMPLES:
        assert "fn main" in examples[identifier].body, identifier


def test_every_selected_rust_example_is_a_plain_rust_fence() -> None:
    """The consumer compiles the fence as shown, so it must be plain Rust."""
    examples = load_examples(REPOSITORY_ROOT)

    assert all(examples[id].language == "rust" for id in RUST_EXAMPLES)


def test_every_rust_example_in_the_documents_is_selected() -> None:
    """Dropping a new Rust example from the consumer is a test failure."""
    examples = load_examples(REPOSITORY_ROOT)
    documented = {
        identifier
        for identifier, example in examples.items()
        if example.language == "rust"
    }

    assert set(RUST_EXAMPLES) == documented


def test_malformed_markers_and_unmarked_fences_are_refused() -> None:
    """The loader accepts only the published marker grammar."""
    with pytest.raises(ConsumerError, match="malformed"):
        parse_document("fixture.md", "<!-- tested-example: open\n")
    with pytest.raises(ConsumerError, match="missing a tested-example marker"):
        parse_document("fixture.md", "```rust\nfn main() {}\n```\n")
    with pytest.raises(ConsumerError, match="identifier is empty"):
        parse_document("fixture.md", "<!-- tested-example: -->\n```rust\n```\n")


def test_an_unterminated_fence_is_refused() -> None:
    """A truncated document cannot silently yield a partial example."""
    with pytest.raises(ConsumerError, match="not terminated"):
        parse_document(
            "fixture.md",
            "<!-- tested-example: sample -->\n```rust\nfn main() {}\n",
        )


def test_a_duplicate_identifier_is_refused() -> None:
    """Two examples cannot claim the same contract."""
    with pytest.raises(ConsumerError, match="duplicate"):
        parse_document(
            "fixture.md",
            "<!-- tested-example: repeated -->\n```sh\none\n```\n"
            "<!-- tested-example: repeated -->\n```sh\ntwo\n```\n",
        )


def test_materialize_pins_the_libraries_exactly_and_detaches_the_workspace(
    tmp_path: pathlib.Path,
) -> None:
    """The consumer names crates.io requirements, never a path."""
    destination = tmp_path / "consumer"

    materialize(VERSION, REPOSITORY_ROOT, destination)

    manifest = (destination / "Cargo.toml").read_text(encoding="utf-8")
    assert "path =" not in manifest
    assert "[patch" not in manifest
    assert "[workspace]" in manifest
    for name in PUBLISHED_CRATES[:3]:
        assert f'{name} = "={VERSION}"' in manifest
    assert "chutoro-cli" not in manifest, "the CLI is installed, not linked"


def test_materialize_writes_every_selected_example_verbatim(
    tmp_path: pathlib.Path,
) -> None:
    """A bin carries the published fence, so drift changes what is built."""
    destination = tmp_path / "consumer"
    examples = load_examples(REPOSITORY_ROOT)

    materialize(VERSION, REPOSITORY_ROOT, destination)

    listed = (destination / "bins.txt").read_text(encoding="utf-8").split()
    assert listed == list(RUST_EXAMPLES)
    for identifier in RUST_EXAMPLES:
        assert (destination / "src" / "bin" / f"{identifier}.rs").read_text() == examples[identifier].body


def test_materialize_writes_replayable_cli_cases(tmp_path: pathlib.Path) -> None:
    """Each case carries its corpus, arguments, input name, and output."""
    destination = tmp_path / "consumer"

    materialize(VERSION, REPOSITORY_ROOT, destination)

    for prefix in CLI_CASES:
        case = destination / "cli" / prefix
        assert len((case / "corpus.txt").read_text().splitlines()) == 8
        arguments = (case / "arguments.txt").read_text().splitlines()
        assert arguments[:4] == ["run", "--min-cluster-size", "2", "text"]
        assert (case / "file.txt").read_text().strip() == arguments[-1]
        expected = (case / "expected.txt").read_text()
        assert expected.startswith("data source: ")
        assert "clusters: 2\n" in expected


def test_the_documented_install_command_must_name_the_release(
    tmp_path: pathlib.Path,
) -> None:
    """An install snippet for another version would not produce this binary."""
    with pytest.raises(ConsumerError, match="cli-install"):
        materialize("9.9.9", REPOSITORY_ROOT, tmp_path / "consumer")


def test_registry_resolution_is_accepted_at_the_exact_version() -> None:
    """Every published crate resolves once, from crates.io, at one version."""
    metadata = _metadata(*(_package(name) for name in LIBRARY_CRATES))

    evidence = assert_registry(VERSION, metadata, "[workspace]\n")

    assert len(evidence) == len(LIBRARY_CRATES)


@pytest.mark.parametrize(
    ("package", "reason"),
    [
        pytest.param(_package("chutoro-core", version="9.9.9"), "not", id="wrong-version"),
        pytest.param(_package("chutoro-core", source=None), "crates.io", id="path-source"),
        pytest.param(_package("chutoro-core", source="git+https://example/x"), "crates.io", id="git-source"),
        pytest.param(
            _package("chutoro-core", source="registry+https://example/x"),
            "crates.io",
            id="other-registry",
        ),
        pytest.param(_package("other", source=None), "expected one chutoro-core", id="missing"),
    ],
)
def test_unclean_registry_resolution_is_refused(
    package: dict[str, object], reason: str
) -> None:
    """Missing, duplicated, path, or wrong-version crates fail the evidence."""
    packages = [_package(name) for name in LIBRARY_CRATES[1:]]
    metadata = _metadata(package, *packages)

    with pytest.raises(ConsumerError, match=reason):
        assert_registry(VERSION, metadata, "[workspace]\n")


def test_a_duplicate_resolution_is_refused() -> None:
    """Two versions of one crate would make the evidence ambiguous."""
    metadata = _metadata(
        *(_package(name) for name in LIBRARY_CRATES),
        _package("chutoro-core"),
    )

    with pytest.raises(ConsumerError, match="found 2"):
        assert_registry(VERSION, metadata, "[workspace]\n")


@pytest.mark.parametrize("forbidden", ["path =", "[patch", "[replace"])
def test_a_manifest_override_is_refused(forbidden: str) -> None:
    """The consumer manifest may not redirect a requirement locally."""
    metadata = _metadata(*(_package(name) for name in LIBRARY_CRATES))

    with pytest.raises(ConsumerError, match="contains"):
        assert_registry(VERSION, metadata, f"{forbidden} something\n")


@given(version=st.from_regex(r"[0-9]\.[0-9]\.[0-9](-[a-z]+[0-9])?", fullmatch=True))
def test_the_manifest_pins_every_library_at_one_version(version: str) -> None:
    """Any release version is pinned exactly, and the CLI stays out."""
    manifest = consumer_manifest(version)

    assert manifest.count(f"={version}") == len(LIBRARY_CRATES)
    assert "chutoro-cli" not in manifest


def test_the_cli_returns_failure_for_an_unusable_metadata_file(
    tmp_path: pathlib.Path,
) -> None:
    """A malformed metadata file reports a consumer error, not a traceback."""
    metadata = tmp_path / "metadata.json"
    metadata.write_text("not json", encoding="utf-8")
    manifest = tmp_path / "Cargo.toml"
    manifest.write_text("[workspace]\n", encoding="utf-8")

    assert main([
        "assert-registry",
        "--version",
        VERSION,
        "--metadata",
        str(metadata),
        "--manifest",
        str(manifest),
    ]) == 1


def test_a_valid_directory_produces_materialized_files(tmp_path: pathlib.Path) -> None:
    """The command-line surface writes the same files as the function."""
    destination = tmp_path / "consumer"

    result = main([
        "materialize",
        "--version",
        VERSION,
        "--repository-root",
        str(REPOSITORY_ROOT),
        "--destination",
        str(destination),
    ])

    assert result == 0
    assert (destination / "Cargo.toml").is_file()


@pytest.mark.parametrize("resolver", ["2", "3"])
def test_a_floor_manifest_declares_the_floor_and_resolver(resolver: str) -> None:
    """Cargo reads both from the manifest a floor consumer is built with."""
    manifest = tomllib.loads(
        consumer_manifest(VERSION, ConsumerFloor("1.89.0", resolver))
    )

    assert manifest["package"]["rust-version"] == "1.89.0"
    assert manifest["workspace"]["resolver"] == resolver


def test_a_plain_manifest_declares_neither_floor_nor_resolver() -> None:
    """The pinned-toolchain consumer keeps Cargo's defaults."""
    manifest = tomllib.loads(consumer_manifest(VERSION))

    assert "rust-version" not in manifest["package"]
    assert "resolver" not in manifest["workspace"]


def test_the_floor_is_the_workspace_rust_version(tmp_path: pathlib.Path) -> None:
    """The floor has one source: the root manifest's workspace table."""
    (tmp_path / "Cargo.toml").write_text(
        '[workspace.package]\nrust-version = "1.89"\n', encoding="utf-8"
    )

    assert declared_floor(tmp_path) == "1.89"


@pytest.mark.parametrize(
    ("manifest", "reason"),
    [
        pytest.param(None, "readable", id="no-manifest"),
        pytest.param("[workspace", "readable", id="bad-toml"),
        pytest.param("[workspace.package]\n", "declares no", id="absent"),
        pytest.param(
            "[workspace.package]\nrust-version = 1.89\n", "malformed", id="number"
        ),
        pytest.param(
            '[workspace.package]\nrust-version = "stable"\n',
            "malformed",
            id="channel",
        ),
    ],
)
def test_an_unusable_floor_is_refused(
    tmp_path: pathlib.Path, manifest: str | None, reason: str
) -> None:
    """A missing or malformed floor stops the consumer rather than skipping it."""
    if manifest is not None:
        (tmp_path / "Cargo.toml").write_text(manifest, encoding="utf-8")

    with pytest.raises(ConsumerError, match=reason):
        declared_floor(tmp_path)


def test_every_example_names_only_crates_the_consumer_declares() -> None:
    """An undeclared crate would fail only when the consumer is compiled."""
    examples = load_examples(REPOSITORY_ROOT)
    manifest = tomllib.loads(consumer_manifest(VERSION))
    declared = {name.replace("-", "_") for name in manifest["dependencies"]}

    for identifier in RUST_EXAMPLES:
        roots = external_crate_roots(examples[identifier].body)
        assert roots <= declared, f"{identifier}: {sorted(roots - declared)}"


def test_materialize_refuses_an_undeclared_crate(tmp_path: pathlib.Path) -> None:
    """The refusal names the example and the crate, before Cargo runs."""
    (tmp_path / "docs").mkdir()
    for document in ("README.md", "docs/users-guide.md"):
        text = (REPOSITORY_ROOT / document).read_text(encoding="utf-8")
        (tmp_path / document).write_text(
            text.replace("rayon::current_num_threads()", "num_cpus::get()"),
            encoding="utf-8",
        )
    destination = tmp_path / "consumer"

    with pytest.raises(ConsumerError, match=r"guide-memory-limit .*: num_cpus"):
        materialize(VERSION, tmp_path, destination)

    assert not destination.exists()


@pytest.mark.parametrize(
    ("body", "roots"),
    [
        pytest.param("use serde::Serialize;", {"serde"}, id="use"),
        pytest.param("use rayon as pool;", {"rayon"}, id="bare-use"),
        pytest.param("let n = rayon::current_num_threads();", {"rayon"}, id="path"),
        pytest.param("for _ in 0..rayon::max_num_threads() {}", {"rayon"}, id="range"),
        pytest.param("::log::info!(\"x\");", {"log"}, id="leading-colons"),
        pytest.param("#[tokio::main]", {"tokio"}, id="attribute"),
        pytest.param(
            "use std::{sync::mpsc, thread}; mpsc::channel(); thread::yield_now();",
            set(),
            id="imported-names",
        ),
        pytest.param("mod inner {} inner::run();", set(), id="local-module"),
        pytest.param(
            "f32::MAX; u64::from(1_u8); Vec::<u8>::new(); crate::a(); self::b();",
            set(),
            id="built-ins",
        ),
        pytest.param("it.collect::<Vec<_>>(); <T as Tr>::make();", set(), id="turbofish"),
        pytest.param(
            '// a::b\n/* c::d */ let s = "e::f"; let r = r#"g::h"#;',
            set(),
            id="not-code",
        ),
    ],
)
def test_external_crate_roots_reads_only_crate_names(
    body: str, roots: set[str]
) -> None:
    """Only the first segment of a path outside the example is a crate."""
    assert external_crate_roots(body) == roots


@settings(deadline=None, derandomize=True)
@given(name=st.from_regex(r"ext_[a-z0-9_]{0,12}", fullmatch=True))
def test_any_named_crate_is_reported_by_use_and_by_path(name: str) -> None:
    """Both spellings of a dependency are found, whatever its name."""
    assert external_crate_roots(f"use {name}::Item;") == {name}
    assert external_crate_roots(f"fn main() {{ {name}::run(); }}") == {name}
