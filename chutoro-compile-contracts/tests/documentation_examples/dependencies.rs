//! Checks that documented dependency snippets name what a reader can resolve.
//!
//! A `toml` fence in the user-facing documents that declares dependencies must
//! name each published crate at the workspace version, enabling only features
//! that crate declares. A third-party crate a guide example needs must repeat
//! the requirement of the published crate that already depends on it, so a
//! reader's snippet cannot drift from what Chutoro is built against.

use anyhow::{Context, Result, ensure};

use crate::documentation_examples::{DocumentedExample, read_repository_file};
use crate::{PUBLISHED_CRATES, WORKSPACE_VERSION};

/// Check every dependency a snippet declares, after confirming that it
/// declares nothing but dependency sections.
pub fn check_dependency_snippet(snippet: &DocumentedExample, manifest: &toml::Table) -> Result<()> {
    dependency_sections(snippet, manifest)?
        .into_iter()
        .flatten()
        .try_for_each(|(name, requirement)| {
            check_dependency(&Declared {
                snippet: &snippet.id,
                name,
                requirement,
            })
        })
}

/// One dependency a documented snippet declares.
struct Declared<'a> {
    /// The snippet's `tested-example` identifier.
    snippet: &'a str,
    /// The dependency's crate name.
    name: &'a str,
    /// The requirement as written: a version string or a detailed table.
    requirement: &'a toml::Value,
}

/// Return a snippet's dependency sections, refusing any other table.
fn dependency_sections<'a>(
    snippet: &DocumentedExample,
    manifest: &'a toml::Table,
) -> Result<Vec<&'a toml::Table>> {
    let sections: Vec<&toml::Table> = DEPENDENCY_SECTIONS
        .iter()
        .filter_map(|section| manifest.get(*section).and_then(toml::Value::as_table))
        .collect();
    ensure!(
        !sections.is_empty() && sections.len() == manifest.len(),
        "{} should declare only dependency sections",
        snippet.id
    );
    Ok(sections)
}

/// Check one declared dependency: a listed third-party crate against the
/// published manifest that requires it, anything else as a published crate.
fn check_dependency(dependency: &Declared<'_>) -> Result<()> {
    match THIRD_PARTY_DEPENDENCIES
        .iter()
        .find(|(name, _)| *name == dependency.name)
    {
        Some((_, path)) => check_third_party(dependency, path),
        None => check_requirement(dependency),
    }
}

/// Manifest sections a dependency snippet may declare.
const DEPENDENCY_SECTIONS: &[&str] = &["dependencies", "dev-dependencies"];

/// Third-party crates an example asks a reader to add, each with the manifest
/// declaring the requirement the snippet repeats: a published crate's, or the
/// root manifest for a requirement the published crates inherit.
const THIRD_PARTY_DEPENDENCIES: &[(&str, &str)] = &[
    ("arrow-array", "Cargo.toml"),
    ("arrow-schema", "Cargo.toml"),
    ("rayon", "chutoro-core/Cargo.toml"),
];

/// Require a third-party snippet to repeat the requirement the manifest at
/// `manifest_path` declares, under `[dependencies]` or, for the root manifest,
/// `[workspace.dependencies]`.
fn check_third_party(dependency: &Declared<'_>, manifest_path: &str) -> Result<()> {
    let Declared {
        snippet: id,
        name,
        requirement,
    } = *dependency;
    let manifest: toml::Table = toml::from_str(&read_repository_file(manifest_path)?)?;
    let declared = manifest
        .get("workspace")
        .and_then(toml::Value::as_table)
        .unwrap_or(&manifest)
        .get("dependencies")
        .and_then(|table| table.get(name))
        .and_then(|entry| entry.get("version").unwrap_or(entry).as_str())
        .with_context(|| format!("{manifest_path} should require `{name}`"))?;
    ensure!(
        requirement.as_str() == Some(declared),
        "{id} should require `{name}` at \"{declared}\", found {requirement}"
    );
    Ok(())
}

/// Require a published crate at the workspace version, enabling only features
/// that crate declares.
fn check_requirement(dependency: &Declared<'_>) -> Result<()> {
    let Declared {
        snippet: id,
        name,
        requirement,
    } = *dependency;
    let manifest_path = PUBLISHED_CRATES
        .iter()
        .find(|(crate_name, _)| *crate_name == name)
        .map(|(_, path)| *path)
        .with_context(|| format!("{id} names unpublished `{name}`"))?;
    let (version, features) = match requirement {
        toml::Value::Table(detail) => (
            detail.get("version").and_then(toml::Value::as_str),
            detail.get("features").and_then(toml::Value::as_array),
        ),
        other => (other.as_str(), None),
    };
    ensure!(
        version == Some(WORKSPACE_VERSION),
        "{id} should require `{name}` at \"{WORKSPACE_VERSION}\", found {requirement}"
    );
    let crate_manifest: toml::Table = toml::from_str(&read_repository_file(manifest_path)?)?;
    let declared = crate_manifest
        .get("features")
        .and_then(toml::Value::as_table);
    for value in features.into_iter().flatten() {
        let feature = value.as_str().context("a feature should be a string")?;
        ensure!(
            declared.is_some_and(|table| table.contains_key(feature)),
            "{id} enables `{feature}`, which `{name}` does not declare"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Show that the checker refuses the snippets a reader could not use.

    use anyhow::{Context, Result, bail, ensure};
    use rstest::rstest;

    use super::check_dependency_snippet;
    use crate::WORKSPACE_VERSION;
    use crate::documentation_examples::{DocumentedExample, read_repository_file};

    /// Stand the workspace version in for each `{version}` placeholder.
    fn at_workspace_version(text: &str) -> String {
        text.replace("{version}", WORKSPACE_VERSION)
    }

    /// Check a snippet that declares only `declaration`.
    fn check(declaration: &str) -> Result<()> {
        check_body(format!("[dependencies]\n{declaration}\n"))
    }

    /// Check a snippet whose whole fence is `body`.
    fn check_body(body: String) -> Result<()> {
        let snippet = DocumentedExample {
            id: "guide-memory-limit-dependency".to_owned(),
            source: "docs/users-guide.md",
            language: "toml".to_owned(),
            body,
        };
        check_dependency_snippet(&snippet, &toml::from_str(&snippet.body)?)
    }

    #[rstest]
    #[case::another_requirement(r#"rayon = "0.0.0""#, "should require `rayon` at")]
    #[case::unlisted_crate(r#"num_cpus = "1.0.0""#, "names unpublished `num_cpus`")]
    #[case::undeclared_feature(
        r#"chutoro-core = { version = "{version}", features = ["undeclared"] }"#,
        "enables `undeclared`, which `chutoro-core` does not declare"
    )]
    #[case::another_published_version(
        r#"chutoro-core = "0.0.0""#,
        r#"should require `chutoro-core` at "{version}""#
    )]
    fn an_unusable_dependency_is_refused(
        #[case] declaration: &str,
        #[case] reason: &str,
    ) -> Result<()> {
        let pinned = at_workspace_version(declaration);
        let Err(error) = check(&pinned) else {
            bail!("`{pinned}` should be refused");
        };
        ensure!(
            error.to_string().contains(&at_workspace_version(reason)),
            "`{pinned}` was refused for another reason: {error}"
        );
        Ok(())
    }

    #[test]
    fn a_feature_the_published_crate_declares_is_accepted() -> Result<()> {
        check(&at_workspace_version(
            r#"chutoro-core = { version = "{version}", features = ["metrics"] }"#,
        ))
    }

    /// Declare `rayon` as the published crate requires it.
    fn usable_rayon() -> Result<String> {
        let manifest: toml::Table =
            toml::from_str(&read_repository_file("chutoro-core/Cargo.toml")?)?;
        let requirement = manifest
            .get("dependencies")
            .and_then(|table| table.get("rayon"))
            .and_then(|entry| entry.get("version"))
            .context("chutoro-core should require `rayon`")?;
        Ok(format!("rayon = {requirement}"))
    }

    #[test]
    fn the_requirement_of_the_published_crate_is_accepted() -> Result<()> {
        check(&usable_rayon()?)
    }

    #[rstest]
    #[case::another_section("[dependencies]\n{rayon}\n[package]\nname = \"reader\"\n")]
    #[case::nothing_declared("")]
    fn a_snippet_without_only_dependency_sections_is_refused(#[case] template: &str) -> Result<()> {
        let body = template.replace("{rayon}", &usable_rayon()?);
        let Err(error) = check_body(body.clone()) else {
            bail!("`{body}` should be refused");
        };
        ensure!(
            error
                .to_string()
                .contains("should declare only dependency sections"),
            "`{body}` was refused for another reason: {error}"
        );
        Ok(())
    }

    #[test]
    fn a_development_dependency_section_alone_is_accepted() -> Result<()> {
        check_body(at_workspace_version(
            "[dev-dependencies]\nchutoro-core = \"{version}\"\n",
        ))
    }
}
