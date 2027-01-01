//! Compares the dense provider's unsafe Rust with its recorded inventory.
//!
//! ADR 0021 permits a short list of unsafe operations in
//! `chutoro-providers-dense`. This module reads the crate's sources, follows the
//! module tree from each crate root, and reports every difference from
//! `chutoro-providers/dense/unsafe-inventory.toml`.

mod members;
mod scan;

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use camino::{Utf8Path, Utf8PathBuf};
use cap_std::{ambient_authority, fs_utf8::Dir};
use serde::{Deserialize, Serialize};

pub use members::members_without_workspace_lints;
pub use scan::Findings;

/// The record of permitted unsafe Rust, relative to the dense crate.
pub const RECORD: &str = "unsafe-inventory.toml";

/// Source text keyed by its path relative to the dense crate.
pub type Sources = BTreeMap<String, String>;

/// One function that holds unsafe Rust or an exception for it.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct FunctionRecord {
    /// File declaring the function, relative to the crate.
    pub file: String,
    /// Function name, prefixed by the inline modules that hold it.
    pub name: String,
    /// Every `cfg` predicate that must hold for the function to compile.
    pub cfg: Vec<String>,
    /// `unsafe_code` attributes on or inside the function.
    pub exceptions: Vec<String>,
    /// Token text of each unsafe block, in source order.
    pub operations: Vec<String>,
}

/// One `unsafe_code` attribute that does not belong to a function.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct AttributeRecord {
    /// File holding the attribute, relative to the crate.
    pub file: String,
    /// Enclosing modules, empty at the top of a file.
    pub item: String,
    /// Token text of the attribute.
    pub attribute: String,
}

/// Everything about unsafe Rust that the crate is permitted to contain.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    /// Functions holding unsafe Rust.
    #[serde(default)]
    pub function: Vec<FunctionRecord>,
    /// Lint attributes outside functions.
    #[serde(default)]
    pub attribute: Vec<AttributeRecord>,
}

/// Return the repository root.
pub fn repository_root() -> Utf8PathBuf {
    Utf8PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map_or_else(|| Utf8PathBuf::from(".."), ToOwned::to_owned)
}

/// Read a repository file as UTF-8 text.
pub fn read_repository_file(path: &str) -> Result<String> {
    Dir::open_ambient_dir(repository_root(), ambient_authority())
        .context("open the repository root")?
        .read_to_string(path)
        .with_context(|| format!("read {path}"))
}

/// Read every Rust source of the dense crate.
pub fn dense_sources() -> Result<Sources> {
    let root = repository_root().join("chutoro-providers/dense");
    let crate_dir =
        Dir::open_ambient_dir(&root, ambient_authority()).context("open the dense crate")?;
    let mut sources = Sources::new();
    collect_sources(&crate_dir, Utf8Path::new(""), &mut sources)?;
    Ok(sources)
}

fn collect_sources(dir: &Dir, prefix: &Utf8Path, sources: &mut Sources) -> Result<()> {
    for found in dir.entries().context("list a source directory")? {
        let entry = found.context("read a directory entry")?;
        let name = entry.file_name().context("source names are UTF-8")?;
        let path = prefix.join(&name);
        if entry.file_type().context("read a file type")?.is_dir() {
            let child = entry.open_dir().context("open a source directory")?;
            collect_sources(&child, &path, sources)?;
        } else if path.extension() == Some("rs") {
            let text = dir
                .read_to_string(&name)
                .with_context(|| format!("read {path}"))?;
            sources.insert(path.into_string(), text);
        }
    }
    Ok(())
}

/// Read the recorded inventory.
pub fn recorded_inventory() -> Result<Inventory> {
    let text = read_repository_file(&format!("chutoro-providers/dense/{RECORD}"))?;
    toml::from_str(&text).with_context(|| format!("parse {RECORD}"))
}

/// Read every source reachable from the crate roots, and report any that is not.
pub fn scan_crate(sources: &Sources) -> Findings {
    let mut findings = Findings::default();
    let mut unread: Sources = sources.clone();
    // The canary is a program of its own, which the fresh-consumer check builds.
    let mut queue = vec![
        ("build.rs".to_owned(), String::new(), Vec::new()),
        (
            "consumer/canary.rs".to_owned(),
            "consumer".to_owned(),
            Vec::new(),
        ),
        ("src/lib.rs".to_owned(), "src".to_owned(), Vec::new()),
    ];
    while let Some((file, directory, cfg)) = queue.pop() {
        let Some(source) = unread.remove(&file) else {
            findings.problems.push(format!("{file}: missing source"));
            continue;
        };
        let children = scan::scan_file(&file, &source, cfg, &mut findings);
        queue.extend(
            children
                .into_iter()
                .map(|child| locate(&file, &directory, child, &unread)),
        );
    }
    findings.problems.extend(
        unread
            .keys()
            .map(|file| format!("{file}: not part of the module tree")),
    );
    findings
}

/// Find a declared module's file, and the directory its own modules live in.
fn locate(
    parent: &str,
    directory: &str,
    child: scan::ChildModule,
    unread: &Sources,
) -> (String, String, Vec<String>) {
    if let Some(file) = child.file {
        let found = Utf8Path::new(parent).with_file_name(file);
        let beside = found.parent().map_or_else(String::new, Utf8Path::to_string);
        return (found.into_string(), beside, child.cfg);
    }
    let stem = format!("{directory}/{}", child.path.join("/"));
    let flat = format!("{stem}.rs");
    let found = if unread.contains_key(&flat) {
        flat
    } else {
        format!("{stem}/mod.rs")
    };
    (found, stem, child.cfg)
}

/// Describe each way the sources differ from the record.
pub fn differences(record: &Inventory, findings: &Findings) -> Vec<String> {
    let mut report = findings.problems.clone();
    compare(&record.function, &findings.inventory.function, &mut report);
    compare(
        &record.attribute,
        &findings.inventory.attribute,
        &mut report,
    );
    report
}

/// Report entries present on one side only, counting repeats.
fn compare<T: Clone + Ord + std::fmt::Debug>(
    recorded: &[T],
    found: &[T],
    report: &mut Vec<String>,
) {
    let mut unmatched = recorded.to_vec();
    for entry in found {
        match unmatched.iter().position(|candidate| candidate == entry) {
            Some(index) => {
                unmatched.swap_remove(index);
            }
            None => report.push(format!("not in the record: {entry:#?}")),
        }
    }
    report.extend(
        unmatched
            .iter()
            .map(|entry| format!("recorded but not found: {entry:#?}")),
    );
}
