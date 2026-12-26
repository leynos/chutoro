//! Enforces the unsafe-Rust boundary of ADR 0021.
//!
//! The dense provider's unsafe functions and operations must match
//! `chutoro-providers/dense/unsafe-inventory.toml` exactly, and every other
//! workspace member must inherit the lints that forbid unsafe Rust. The planted
//! cases show that the comparison fails when the boundary moves.

mod unsafe_inventory_support;

use camino::Utf8Path;
use cap_std::{ambient_authority, fs_utf8::Dir};
use rstest::rstest;
use unsafe_inventory_support::{
    Inventory, RECORD, Sources, dense_sources, differences, members_without_workspace_lints,
    read_repository_file, recorded_inventory, repository_root, scan_crate,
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

/// A change to one source.
struct Change {
    file: &'static str,
    from: &'static str,
    to: &'static str,
}

impl Change {
    /// Replace `from` with `to`, and report whether `from` was there.
    fn plant(&self, sources: &mut Sources) -> bool {
        let Some(source) = sources.get_mut(self.file) else {
            return false;
        };
        let planted = source.contains(self.from);
        *source = source.replacen(self.from, self.to, 1);
        planted
    }
}

#[rstest]
#[case::second_block(Change {
    file: KERNELS,
    from: AVX2_CALL,
    to: "unsafe { x86_simd::euclidean_distance_avx2(left, right) };\n    \
     unsafe { x86_simd::euclidean_distance_avx2(left, right) }",
})]
#[case::wider_block(Change {
    file: KERNELS,
    from: AVX2_CALL,
    to: "unsafe { core::hint::unreachable_unchecked(); \
     x86_simd::euclidean_distance_avx2(left, right) }",
})]
#[case::new_function(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nfn planted() { unsafe {} }",
})]
#[case::module_exception(Change {
    file: X86,
    from: "mod avx2_io {\n",
    to: "mod avx2_io {\n    #![allow(unsafe_code)]\n",
})]
#[case::crate_exception(Change {
    file: "src/lib.rs",
    from: "mod errors;",
    to: "#[allow(unsafe_code)]\nmod errors;",
})]
#[case::conditional_exception(Change {
    file: "src/lib.rs",
    from: "mod errors;",
    to: "#[cfg_attr(unix, allow(unsafe_code))]\nmod errors;",
})]
#[case::weaker_attribute(Change {
    file: X86,
    from: "#[expect(\n        unsafe_code",
    to: "#[allow(\n        unsafe_code",
})]
#[case::removed_opt_out(Change {
    file: "src/lib.rs",
    from: "forbid(unsafe_code)",
    to: "deny(unsafe_code)",
})]
#[case::unsafe_function(Change {
    file: KERNELS,
    from: "fn finalize_distance",
    to: "unsafe fn finalize_distance",
})]
#[case::inside_a_macro(Change {
    file: X86,
    from: "let left_blocks =",
    to: "unsafe { core::hint::unreachable_unchecked() };\n            let left_blocks =",
})]
#[case::foreign_block(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nextern \"C\" {}",
})]
#[case::included_source(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\ninclude!(\"x.rs\");",
})]
#[case::included_through_std(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nstd::include!(\"x.inc\");",
})]
#[case::included_through_core(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\n::core::include!(\"x.inc\");",
})]
#[case::include_renamed(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nuse core::include as bring_in;",
})]
#[case::include_inside_a_macro(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nmacro_rules! m { () => { include!(\"x.inc\"); } }",
})]
#[case::function_parameter(Change {
    file: KERNELS,
    from: "finalize_distance(value: f32)",
    to: "finalize_distance(#[allow(unsafe_code)] value: f32)",
})]
#[case::method_receiver(Change {
    file: "src/simd/lanes.rs",
    from: "fn as_array(self)",
    to: "fn as_array(#[allow(unsafe_code)] self)",
})]
#[case::consumer_canary(Change {
    file: "consumer/canary.rs",
    from: "fn main() {",
    to: "fn main() {\n    unsafe {}",
})]
fn a_planted_defect_is_reported(#[case] defect: Change) {
    let mut sources = dense_sources().expect("the dense sources should load");
    let record = recorded_inventory().expect("the record should load");
    assert!(defect.plant(&mut sources), "nothing to plant on");

    let report = differences(&record, &scan_crate(&sources));

    assert!(!report.is_empty(), "the check missed the planted defect");
}

#[rstest]
#[case::included_text(Change {
    file: "src/simd/mod.rs",
    from: "mod dispatch;",
    to: "mod dispatch;\nconst X: &str = include_str!(\"x.txt\");",
})]
#[case::other_parameter_lint(Change {
    file: KERNELS,
    from: "finalize_distance(value: f32)",
    to: "finalize_distance(#[allow(unused_variables)] value: f32)",
})]
fn a_harmless_change_is_not_reported(#[case] change: Change) {
    let mut sources = dense_sources().expect("the dense sources should load");
    let record = recorded_inventory().expect("the record should load");
    assert!(change.plant(&mut sources), "nothing to plant on");

    let report = differences(&record, &scan_crate(&sources));

    assert!(report.is_empty(), "{}", report.join("\n"));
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
    let level = lookup(&root, &["workspace", "lints", "rust", "unsafe_code"]);
    assert_eq!(level.and_then(toml::Value::as_str), Some("forbid"));

    let exempt = members_without_workspace_lints(&repository_root()).expect("Cargo lists members");

    assert_eq!(exempt, ["chutoro-providers/dense"]);
}

/// Lints in the manifest of a crate that no one listed as a member.
#[derive(Clone, Copy, Debug)]
enum UnlistedLints {
    Inherited,
    Absent,
    Local,
}

impl UnlistedLints {
    const fn table(self) -> &'static str {
        match self {
            Self::Inherited => "[lints]\nworkspace = true\n",
            Self::Absent => "",
            Self::Local => "[lints.rust]\nunsafe_code = \"allow\"\n",
        }
    }
}

/// Cargo makes a path dependency inside the workspace a member, although
/// `workspace.members` does not list it. It must inherit the lints as well.
#[rstest]
#[case::inherits(UnlistedLints::Inherited, false)]
#[case::has_no_lints(UnlistedLints::Absent, true)]
#[case::declares_its_own(UnlistedLints::Local, true)]
fn an_unlisted_member_is_checked(#[case] lints: UnlistedLints, #[case] is_reported: bool) {
    let directory = tempfile::tempdir().expect("a temporary directory");
    let root = Utf8Path::from_path(directory.path()).expect("a UTF-8 path");
    let package = |name: &str| format!("[package]\nname = \"{name}\"\nedition = \"2024\"\n");
    let files = [
        (
            "",
            "[workspace]\nresolver = \"3\"\nmembers = [\"listed\"]\n\
             [workspace.lints.rust]\nunsafe_code = \"forbid\"\n"
                .to_owned(),
        ),
        (
            "listed",
            package("listed")
                + "[dependencies]\nimplicit.path = \"../nested/implicit\"\n\
                   [lints]\nworkspace = true\n",
        ),
        ("nested/implicit", package("implicit") + lints.table()),
    ];
    let workspace = Dir::open_ambient_dir(root, ambient_authority()).expect("open the workspace");
    for (member, text) in files {
        let sources = Utf8Path::new(member).join("src");
        workspace
            .create_dir_all(&sources)
            .expect("a source directory");
        workspace
            .write(sources.join("lib.rs"), "")
            .expect("a source file");
        workspace
            .write(Utf8Path::new(member).join("Cargo.toml"), text)
            .expect("a manifest");
    }

    let found = members_without_workspace_lints(root).expect("Cargo lists members");

    let expected: &[&str] = if is_reported {
        &["nested/implicit"]
    } else {
        &[]
    };
    assert_eq!(found, expected);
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
