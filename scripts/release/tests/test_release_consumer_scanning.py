"""Specify which external crates a documented Rust example names."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from release_consumer_crate_roots import external_crate_roots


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
        pytest.param("mod inner {} use inner::run; run();", set(), id="use-local-module"),
        pytest.param(
            "use anyhow::{anyhow, Result};", {"anyhow"}, id="import-named-like-its-crate"
        ),
        pytest.param(
            "use anyhow::Context; use anyhow::Result;",
            {"anyhow"},
            id="repeated-crate-imports",
        ),
        pytest.param(
            "use std::sync; use sync::Arc; fn main() { let _ = Arc::new(1); }",
            set(),
            id="chained-import",
        ),
        pytest.param(
            "use std::sync; use sync::Arc; use rayon::prelude::*;",
            {"rayon"},
            id="chained-import-beside-crate",
        ),
        pytest.param(
            "use core::num::NonZeroUsize; use num::BigInt;",
            {"num"},
            id="inner-segment-keeps-use-root",
        ),
        pytest.param(
            "use core::num::NonZeroUsize; num::BigInt::new();",
            {"num"},
            id="inner-segment-keeps-path-root",
        ),
        pytest.param(
            "use std::io::{self, Read}; use io::Write;", set(), id="self-binds-parent"
        ),
        pytest.param(
            "use serde::de as rayon; rayon::from_str();",
            {"serde"},
            id="alias-hides-path",
        ),
        pytest.param(
            "use std::fmt as serde; use ::serde::Serialize;",
            {"serde"},
            id="absolute-use-ignores-alias",
        ),
        pytest.param(
            "use std::fmt as serde; ::serde::from_str();",
            {"serde"},
            id="absolute-path-ignores-alias",
        ),
        pytest.param(
            "mod serde {} use ::serde::Serialize;",
            {"serde"},
            id="absolute-use-ignores-module",
        ),
        pytest.param(
            "mod serde {} ::serde::from_str();",
            {"serde"},
            id="absolute-path-ignores-module",
        ),
        pytest.param(
            "use rayon::{self as pool}; pool::join(); rayon::scope();",
            {"rayon"},
            id="alias-keeps-use-root",
        ),
        pytest.param("use r#rayon::prelude::*;", {"rayon"}, id="raw-use-root"),
        pytest.param("r#rayon::join(a, b);", {"rayon"}, id="raw-path-root"),
        pytest.param("use ::r#rayon::x;", {"rayon"}, id="raw-absolute-use"),
        pytest.param(
            "mod rayon {} ::r#rayon::join(a, b);", {"rayon"}, id="raw-absolute-path"
        ),
        pytest.param(
            "use std::thread as r#pool; pool::yield_now();", set(), id="raw-alias"
        ),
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
        pytest.param(
            'let _ = br#"a "num_cpus::get()" z"#;', set(), id="raw-byte-string"
        ),
        pytest.param(
            'let _ = cr#"a "num_cpus::get()" z"#;', set(), id="raw-c-string"
        ),
        pytest.param(
            'let _ = (b"a \\"x::y", c"b \\"z::w");', set(), id="byte-and-c-strings"
        ),
        pytest.param(
            'let _ = br#"a "b::c" z"#; serde::run(); let _ = cr"d::e";',
            {"serde"},
            id="code-after-prefixed-raw-string",
        ),
        pytest.param(
            "/* outer /* inner */ num_cpus::get(); */ fn main() {}",
            set(),
            id="nested-comment",
        ),
        pytest.param(
            "/* /* a::b */ */ serde::run(); /* c::d */",
            {"serde"},
            id="code-after-nested-comment",
        ),
        pytest.param(
            "serde::run(); /* open /* inner */ num_cpus::get();",
            {"serde"},
            id="unterminated-comment",
        ),
        pytest.param(
            'let s = "/*"; num_cpus::get(); // */',
            {"num_cpus"},
            id="comment-opening-in-string",
        ),
        pytest.param(
            "// /*\nnum_cpus::get();", {"num_cpus"}, id="comment-opening-in-line-comment"
        ),
    ],
)
def test_external_crate_roots_reads_only_crate_names(
    body: str, roots: set[str]
) -> None:
    """Only the first segment of a path outside the example is a crate."""
    assert external_crate_roots(body) == roots, f"wrong crate roots for {body!r}"


@settings(deadline=None, derandomize=True)
@given(name=st.from_regex(r"ext_[a-z0-9_]{0,12}", fullmatch=True))
def test_any_named_crate_is_reported_by_use_and_by_path(name: str) -> None:
    """Both spellings of a dependency are found, whatever its name."""
    used = external_crate_roots(f"use {name}::Item;")
    assert used == {name}, f"a use declaration of {name} reported {sorted(used)}"
    called = external_crate_roots(f"fn main() {{ {name}::run(); }}")
    assert called == {name}, f"a path through {name} reported {sorted(called)}"
