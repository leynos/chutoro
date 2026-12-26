//! Shows that the compiler enforces the lint gates of ADR 0021.
//!
//! `forbid` acts only inside the crate that declares it, so a crate that merely
//! depends on the dense provider cannot exercise its gate. Each case instead
//! builds a crate with no dependencies that carries the real lint tables, SIMD
//! features and crate attribute, and plants one unsafe block in it.

use std::process::{Command, Output};

use anyhow::{Context, Result, ensure};
use camino::Utf8Path;
use cap_std::{ambient_authority, fs_utf8::Dir};
use quote::ToTokens;
use rstest::rstest;

const DENSE: &str = "chutoro-providers/dense";

/// An unsafe block with the exception a dense kernel carries.
const EXCEPTED: &str = concat!(
    "/// Reads one value.\n",
    "#[expect(unsafe_code, reason = \"planted\")]\n",
    "pub fn read(value: &u8) -> u8 { unsafe { core::ptr::read(value) } }\n",
);

/// The same block without an exception.
const BARE: &str = concat!(
    "/// Reads one value.\n",
    "pub fn read(value: &u8) -> u8 { unsafe { core::ptr::read(value) } }\n",
);

/// What the compiler reports when `forbid` meets an exception.
const FORBIDDEN: &str = "E0453";

fn repository() -> Result<Dir> {
    let root = Utf8Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    Dir::open_ambient_dir(root, ambient_authority()).context("open the repository")
}

fn manifest(path: &str) -> Result<toml::Table> {
    toml::from_str(&repository()?.read_to_string(path)?).with_context(|| format!("parse {path}"))
}

/// The dense crate's own attributes about unsafe Rust, as source text.
fn dense_gate() -> Result<String> {
    let source = repository()?.read_to_string(format!("{DENSE}/src/lib.rs"))?;
    let gate: Vec<String> = syn::parse_file(&source)?
        .attrs
        .iter()
        .map(|attribute| attribute.to_token_stream().to_string())
        .filter(|text| text.contains("unsafe_code"))
        .collect();
    ensure!(gate.len() == 1, "expected one gate, found {gate:?}");
    Ok(gate.concat())
}

/// Check a crate made of `lints`, the dense SIMD features and `source`.
fn check(lints: &toml::Value, source: &str, features: &str) -> Result<Output> {
    let directory = tempfile::tempdir()?;
    let root = Utf8Path::from_path(directory.path()).context("a UTF-8 path")?;
    let package = Dir::open_ambient_dir(root, ambient_authority())?;
    let mut table: toml::Table = toml::from_str(concat!(
        "workspace = {}\n",
        "[package]\nname = \"gate\"\nedition = \"2024\"\n",
        "[features]\nsimd_avx2 = []\nsimd_avx512 = []\nsimd_neon = []\n",
    ))?;
    table.insert("lints".to_owned(), lints.clone());
    package.write("Cargo.toml", toml::to_string(&table)?)?;
    package.create_dir("src")?;
    package.write("src/lib.rs", format!("//! Gate.\n{source}"))?;
    Command::new(env!("CARGO"))
        .args(["check", "--offline", "--features", features])
        .arg("--manifest-path")
        .arg(root.join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", root.join("target"))
        .output()
        .context("run cargo check")
}

fn dense_lints() -> Result<toml::Value> {
    manifest(&format!("{DENSE}/Cargo.toml"))?
        .remove("lints")
        .context("the dense crate declares lints")
}

fn workspace_lints() -> Result<toml::Value> {
    manifest("Cargo.toml")?
        .get("workspace")
        .and_then(|workspace| workspace.get("lints"))
        .cloned()
        .context("the workspace declares lints")
}

/// With SIMD off the exception itself is refused; any one feature permits it.
#[rstest]
#[case::simd_off("", false)]
#[case::avx2("simd_avx2", true)]
#[case::avx512("simd_avx512", true)]
#[case::neon("simd_neon", true)]
fn the_dense_gate_follows_the_simd_features(#[case] features: &str, #[case] is_accepted: bool) {
    let lints = dense_lints().expect("the dense lints load");
    let gate = dense_gate().expect("the dense gate loads");

    let output = check(&lints, &format!("{gate}\n{EXCEPTED}"), features).expect("Cargo runs");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.success(), is_accepted, "{stderr}");
    assert_eq!(stderr.contains(FORBIDDEN), !is_accepted, "{stderr}");
}

/// A dense kernel still needs its own exception when SIMD is on.
#[test]
fn a_dense_unsafe_block_without_an_exception_is_refused() {
    let lints = dense_lints().expect("the dense lints load");
    let gate = dense_gate().expect("the dense gate loads");

    let output = check(&lints, &format!("{gate}\n{BARE}"), "simd_avx2").expect("Cargo runs");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "the block was accepted: {stderr}");
    assert!(stderr.contains("usage of an `unsafe` block"), "{stderr}");
}

/// No exception can admit unsafe Rust to a member that inherits the lints.
#[test]
fn an_inheriting_member_cannot_except_unsafe_rust() {
    let lints = workspace_lints().expect("the workspace lints load");

    let output = check(&lints, EXCEPTED, "simd_avx2").expect("Cargo runs");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "the block was accepted: {stderr}");
    assert!(stderr.contains(FORBIDDEN), "{stderr}");
}
