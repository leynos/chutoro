//! Enforces the unsafe-Rust boundary of ADR 0021.
//!
//! The dense provider's unsafe functions and operations must match
//! `chutoro-providers/dense/unsafe-inventory.toml` exactly, and every other
//! workspace member must inherit the lints that forbid unsafe Rust. The planted
//! cases show that the comparison fails when the boundary moves.

mod unsafe_inventory_support;

use rstest::rstest;
use unsafe_inventory_support::{
    Inventory, RECORD, Sources, dense_sources, differences, read_repository_file,
    recorded_inventory, scan_crate,
};

/// Files in which ADR 0021 permits unsafe Rust.
const PERMITTED_FILES: [&str; 3] = [
    "src/simd/kernels/mod.rs",
    "src/simd/kernels/neon_simd.rs",
    "src/simd/kernels/x86_simd.rs",
];

const KERNELS: &str = "src/simd/kernels/mod.rs";
const X86: &str = "src/simd/kernels/x86_simd.rs";
const AVX2_CALL: &str = "unsafe { x86_simd::euclidean_distance_avx2(left, right) }";

#[test]
fn dense_unsafe_rust_matches_the_recorded_inventory() {
    let findings = scan_crate(&dense_sources().expect("the dense sources should load"));
    let record = recorded_inventory().expect("the record should load");

    let report = differences(&record, &findings);

    let actual = toml::to_string_pretty(&findings.inventory).expect("findings serialize");
    assert!(
        report.is_empty(),
        "unsafe Rust differs from {RECORD}; a new operation needs an ADR 0021 amendment.\n{}\n\
         Sources currently hold:\n{actual}",
        report.join("\n"),
    );
}

#[test]
fn the_record_stays_within_what_the_adr_permits() {
    let record = recorded_inventory().expect("the record should load");

    for function in &record.function {
        assert!(
            PERMITTED_FILES.contains(&function.file.as_str()),
            "{}: ADR 0021 names no unsafe Rust there",
            function.file
        );
        assert_eq!(function.exceptions, ["expect"], "{}", function.name);
    }
    let attributes: Vec<_> = record
        .attribute
        .iter()
        .map(|entry| (entry.file.as_str(), entry.attribute.contains("forbid")))
        .collect();
    assert_eq!(
        attributes,
        [("build.rs", true), ("src/lib.rs", true)],
        "outside functions, only the two `forbid` attributes are permitted"
    );
}

/// Replace `from` with `to` in one source, requiring `from` to be there.
fn plant(sources: &mut Sources, file: &str, from: &str, to: &str) -> bool {
    let Some(source) = sources.get_mut(file) else {
        return false;
    };
    let planted = source.contains(from);
    *source = source.replacen(from, to, 1);
    planted
}

#[rstest]
#[case::second_block(
    KERNELS,
    AVX2_CALL,
    "unsafe { x86_simd::euclidean_distance_avx2(left, right) };\n    \
     unsafe { x86_simd::euclidean_distance_avx2(left, right) }"
)]
#[case::wider_block(
    KERNELS,
    AVX2_CALL,
    "unsafe { core::hint::unreachable_unchecked(); \
     x86_simd::euclidean_distance_avx2(left, right) }"
)]
#[case::new_function(
    "src/simd/mod.rs",
    "mod dispatch;",
    "mod dispatch;\nfn planted() { unsafe {} }"
)]
#[case::module_exception(X86, "mod avx2_io {\n", "mod avx2_io {\n    #![allow(unsafe_code)]\n")]
#[case::crate_exception("src/lib.rs", "mod errors;", "#[allow(unsafe_code)]\nmod errors;")]
#[case::conditional_exception(
    "src/lib.rs",
    "mod errors;",
    "#[cfg_attr(unix, allow(unsafe_code))]\nmod errors;"
)]
#[case::weaker_attribute(X86, "#[expect(\n        unsafe_code", "#[allow(\n        unsafe_code")]
#[case::removed_opt_out("src/lib.rs", "forbid(unsafe_code)", "deny(unsafe_code)")]
#[case::unsafe_function(KERNELS, "fn finalize_distance", "unsafe fn finalize_distance")]
#[case::inside_a_macro(
    X86,
    "let left_blocks =",
    "unsafe { core::hint::unreachable_unchecked() };\n            let left_blocks ="
)]
#[case::foreign_block("src/simd/mod.rs", "mod dispatch;", "mod dispatch;\nextern \"C\" {}")]
#[case::included_source(
    "src/simd/mod.rs",
    "mod dispatch;",
    "mod dispatch;\ninclude!(\"x.rs\");"
)]
fn a_planted_defect_is_reported(#[case] file: &str, #[case] from: &str, #[case] to: &str) {
    let mut sources = dense_sources().expect("the dense sources should load");
    let record = recorded_inventory().expect("the record should load");
    assert!(plant(&mut sources, file, from, to), "nothing to plant on");

    let report = differences(&record, &scan_crate(&sources));

    assert!(!report.is_empty(), "the check missed the planted defect");
}

#[test]
fn a_source_outside_the_module_tree_is_reported() {
    let mut sources = dense_sources().expect("the dense sources should load");
    let record = recorded_inventory().expect("the record should load");
    sources.insert("src/stray.rs".to_owned(), "fn stray() {}".to_owned());

    let report = differences(&record, &scan_crate(&sources));

    assert_eq!(report, ["src/stray.rs: not part of the module tree"]);
}

#[rstest]
#[case::function(|record: &mut Inventory| record.function.pop().is_some())]
#[case::attribute(|record: &mut Inventory| record.attribute.pop().is_some())]
fn a_removed_record_entry_is_reported(#[case] remove: fn(&mut Inventory) -> bool) {
    let findings = scan_crate(&dense_sources().expect("the dense sources should load"));
    let mut record = recorded_inventory().expect("the record should load");
    assert!(remove(&mut record), "the record has an entry to remove");

    assert_eq!(differences(&record, &findings).len(), 1);
}

/// Parse a repository manifest.
fn manifest(path: &str) -> anyhow::Result<toml::Table> {
    Ok(toml::from_str(&read_repository_file(path)?)?)
}

/// Follow `path` through nested tables.
fn lookup<'a>(table: &'a toml::Table, path: &[&str]) -> Option<&'a toml::Value> {
    let (first, rest) = path.split_first()?;
    rest.iter()
        .try_fold(table.get(*first)?, |value, key| value.get(key))
}

#[test]
fn every_other_member_inherits_the_forbidding_lints() {
    let root = manifest("Cargo.toml").expect("the workspace manifest parses");
    let members = lookup(&root, &["workspace", "members"])
        .and_then(toml::Value::as_array)
        .expect("members are listed");
    let inherit: toml::Value =
        toml::Value::Table(toml::from_str("workspace = true").expect("the inherited table parses"));

    let level = lookup(&root, &["workspace", "lints", "rust", "unsafe_code"]);
    assert_eq!(level.and_then(toml::Value::as_str), Some("forbid"));
    for member in members.iter().filter_map(toml::Value::as_str) {
        if member == "chutoro-providers/dense" {
            continue;
        }
        let member_manifest =
            manifest(&format!("{member}/Cargo.toml")).expect("a member manifest parses");
        assert_eq!(member_manifest.get("lints"), Some(&inherit), "{member}");
    }
}

#[test]
fn the_dense_lints_differ_from_the_workspace_only_in_denying_unsafe_rust() {
    let root = manifest("Cargo.toml").expect("the workspace manifest parses");
    let dense = manifest("chutoro-providers/dense/Cargo.toml").expect("the dense manifest parses");
    let mut expected = lookup(&root, &["workspace", "lints"])
        .cloned()
        .expect("the workspace declares lints");
    let level = expected
        .get_mut("rust")
        .and_then(|rust| rust.get_mut("unsafe_code"))
        .expect("the workspace sets `unsafe_code`");
    *level = toml::Value::String("deny".to_owned());

    assert_eq!(dense.get("lints"), Some(&expected));
}

/// Features that compile the dense provider's unsafe Rust.
const SIMD_FEATURES: [&str; 3] = ["simd_avx2", "simd_avx512", "simd_neon"];

/// The command-line tool can only turn the kernels off if it forwards each
/// feature and neither of its dependency tables asks for the defaults.
#[test]
fn the_cli_can_turn_every_dense_simd_feature_off() {
    let cli = manifest("chutoro-cli/Cargo.toml").expect("the CLI manifest parses");

    let default = lookup(&cli, &["features", "default"]);
    assert_eq!(default, Some(&toml::Value::from(SIMD_FEATURES.to_vec())));
    for feature in SIMD_FEATURES {
        let forwarded = format!("chutoro-providers-dense/{feature}");
        assert_eq!(
            lookup(&cli, &["features", feature]),
            Some(&toml::Value::from(vec![forwarded])),
        );
    }
    for table in ["dependencies", "dev-dependencies"] {
        let defaults = lookup(
            &cli,
            &[table, "chutoro-providers-dense", "default-features"],
        );
        assert_eq!(defaults, Some(&toml::Value::Boolean(false)), "{table}");
    }
}
