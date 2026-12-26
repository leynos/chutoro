//! Names and labels derived from data-source paths.
//!
//! The command implementations use these helpers to name a source in the summary
//! and to describe its path in tracing fields. They are private to the CLI, and
//! perform no I/O.

use std::path::Path;

/// Derive a stable data-source name from an optional override or file path.
pub(super) fn derive_data_source_name(path: &Path, override_name: Option<&str>) -> String {
    if let Some(name) = override_name {
        return name.to_owned();
    }

    path.file_stem()
        .and_then(|value| value.to_str())
        .map_or_else(|| "data_source".to_owned(), ToOwned::to_owned)
}

/// Produce a redacted label for a path that avoids leaking absolute directories.
pub(super) fn path_label(path: &Path) -> String {
    path.file_name().map_or_else(
        || "<unknown>".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}
