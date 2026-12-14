//! Domain value types used by dataset recipes and ports.

mod checksum;
mod integrity;
mod keys;

pub use checksum::{Checksum, DigestAlgorithm};
pub use integrity::{Integrity, SignatureSpec};
pub use keys::*;

use std::{fmt::Display, sync::Arc};

use crate::RecipeError;

/// Stable identifier for a benchmark dataset recipe.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct RecipeId(Arc<str>);

impl RecipeId {
    /// Create a recipe identifier from any string-like value.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeId;
    ///
    /// let id = RecipeId::new("mnist");
    /// assert_eq!(id.as_ref(), "mnist");
    /// ```
    #[must_use]
    pub fn new(value: impl Into<Arc<str>>) -> Self {
        Self(value.into())
    }
}

impl AsRef<str> for RecipeId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Display for RecipeId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_ref())
    }
}

/// SemVer-style recipe version.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RecipeVersion {
    /// Major version component.
    pub major: u16,
    /// Minor version component.
    pub minor: u16,
    /// Patch version component.
    pub patch: u16,
}

impl RecipeVersion {
    /// Create a recipe version from explicit numeric components.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeVersion;
    ///
    /// assert_eq!(RecipeVersion::new(1, 2, 3).to_string(), "1.2.3");
    /// ```
    #[must_use]
    pub const fn new(major: u16, minor: u16, patch: u16) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parse a version in `<major>.<minor>.<patch>` form.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::RecipeVersion;
    ///
    /// let version = RecipeVersion::parse("1.2.3")?;
    /// assert_eq!(version.patch, 3);
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RecipeError::InvalidVersion`] when the value is not exactly
    /// three unsigned 16-bit integer components.
    #[must_use = "handle the parsed recipe version or its validation error"]
    pub fn parse(value: &str) -> Result<Self, RecipeError> {
        let mut parts = value.split('.');
        let major = parse_version_part(parts.next(), value)?;
        let minor = parse_version_part(parts.next(), value)?;
        let patch = parse_version_part(parts.next(), value)?;
        if parts.next().is_some() {
            return Err(RecipeError::invalid_version(value));
        }
        Ok(Self::new(major, minor, patch))
    }
}

impl Display for RecipeVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Parse one required unsigned component of a recipe version.
fn parse_version_part(part: Option<&str>, value: &str) -> Result<u16, RecipeError> {
    part.ok_or_else(|| RecipeError::invalid_version(value))?
        .parse::<u16>()
        .map_err(|_error| RecipeError::invalid_version(value))
}

/// Supported source location for a recipe input.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SourceUrl(Arc<str>);

impl SourceUrl {
    /// Parse a source URL with a currently supported scheme.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::SourceUrl;
    ///
    /// let url = SourceUrl::parse("https://example.test/mnist.gz")?;
    /// assert_eq!(url.as_ref(), "https://example.test/mnist.gz");
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RecipeError::InvalidSource`] when the URL does not start with
    /// `https://`, `s3://`, or `file://`, or when the URL has no content after
    /// the scheme separator.
    #[must_use = "handle the parsed source URL or its validation error"]
    pub fn parse(value: &str) -> Result<Self, RecipeError> {
        if is_supported_source_scheme(value) && has_non_empty_source_remainder(value) {
            Ok(Self(Arc::from(value)))
        } else {
            Err(RecipeError::invalid_source(value))
        }
    }
}

impl AsRef<str> for SourceUrl {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl Display for SourceUrl {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_ref())
    }
}

/// Report whether `value` begins with one of the supported URL schemes.
fn is_supported_source_scheme(value: &str) -> bool {
    value.starts_with("https://") || value.starts_with("s3://") || value.starts_with("file://")
}

/// Report whether `value` has content after its URL scheme separator.
fn has_non_empty_source_remainder(value: &str) -> bool {
    value
        .split_once("://")
        .is_some_and(|(_scheme, remainder)| !remainder.is_empty())
}

/// Role played by a source within a dataset recipe.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SourceRole {
    /// Main source required for preparation.
    Primary,
    /// Backup or mirror source.
    Secondary,
    /// Additional source needed by the recipe.
    Auxiliary,
    /// Source containing nearest-neighbour or labelled ground truth.
    Groundtruth,
}

/// Declared source consumed by a dataset recipe.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SourceSpec {
    /// Location of the source.
    pub url: SourceUrl,
    /// Role of the source.
    pub role: SourceRole,
    /// Integrity expectation for the source.
    ///
    /// A [`Integrity::Pinned`] value carries the digest and byte length the
    /// fetched bytes must satisfy; [`Integrity::Unpinned`] records why no pin
    /// is available. The field is mandatory so "unverified" is a greppable
    /// value rather than a silent default.
    pub integrity: Integrity,
}

impl SourceSpec {
    /// Create a primary source specification that is not yet pinned.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Integrity, SourceSpec, SourceUrl};
    ///
    /// let source = SourceSpec::primary(SourceUrl::parse("file://mnist.bin")?);
    /// assert_eq!(source.integrity, Integrity::unpinned("not yet pinned"));
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    #[must_use]
    pub const fn primary(url: SourceUrl) -> Self {
        Self {
            url,
            role: SourceRole::Primary,
            integrity: Integrity::unpinned("not yet pinned"),
        }
    }

    /// Create a source specification with an explicit role.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Integrity, SourceRole, SourceSpec, SourceUrl};
    ///
    /// let source = SourceSpec::with_role(
    ///     SourceUrl::parse("file://mnist-labels.bin")?,
    ///     SourceRole::Secondary,
    /// );
    /// assert_eq!(source.role, SourceRole::Secondary);
    /// assert_eq!(source.integrity, Integrity::unpinned("not yet pinned"));
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    #[must_use]
    pub const fn with_role(url: SourceUrl, role: SourceRole) -> Self {
        Self {
            url,
            role,
            integrity: Integrity::unpinned("not yet pinned"),
        }
    }

    /// Pin this source to a digest and byte length.
    ///
    /// An additive builder so the constructor signatures stay unchanged while
    /// a caller attaches a real pin. Not `const`: replacing the field drops
    /// the previous `Integrity`, whose heap allocation cannot be released in a
    /// constant context.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, SourceSpec, SourceUrl};
    ///
    /// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
    /// let source = SourceSpec::primary(SourceUrl::parse("file://mnist.bin")?)
    ///     .with_pin(checksum, 1024);
    /// assert!(source.integrity.is_pinned());
    /// assert_eq!(source.integrity.expected_size(), Some(1024));
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    #[must_use]
    pub fn with_pin(mut self, checksum: Checksum, size_bytes: u64) -> Self {
        self.integrity = Integrity::pinned(checksum, size_bytes);
        self
    }

    /// Set an arbitrary integrity expectation.
    ///
    /// Not `const` for the same reason as [`SourceSpec::with_pin`]: the field
    /// replacement drops the previous value.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Integrity, SourceSpec, SourceUrl};
    ///
    /// let source = SourceSpec::primary(SourceUrl::parse("file://mnist.bin")?)
    ///     .with_integrity(Integrity::unpinned("upstream publishes no digest"));
    /// assert_eq!(
    ///     source.integrity.justification(),
    ///     Some("upstream publishes no digest"),
    /// );
    /// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
    /// ```
    #[must_use]
    pub fn with_integrity(mut self, integrity: Integrity) -> Self {
        self.integrity = integrity;
        self
    }
}
