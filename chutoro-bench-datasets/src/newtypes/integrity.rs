//! Integrity expectation attached to every declared source.
//!
//! Replaces the former `Option<Checksum>` field on
//! [`SourceSpec`](crate::SourceSpec). An [`Integrity`] is mandatory so that
//! "unverified" becomes a value a reader can find by searching for
//! [`Integrity::Unpinned`], rather than the silent default an `Option::None`
//! hides. The pin pairs a [`Checksum`] with the artefact's byte length, so the
//! length-before-digest retry rule is true by construction: a transfer can learn
//! the expected size without first hashing anything.

use std::sync::Arc;

use crate::Checksum;

/// What a recipe knows about a source's integrity before fetching it.
///
/// # Examples
///
/// A pinned source carries both a digest and a byte length:
///
/// ```
/// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
///
/// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
/// let integrity = Integrity::pinned(checksum, 1024);
/// assert!(integrity.is_pinned());
/// assert_eq!(integrity.expected_size(), Some(1024));
/// ```
///
/// An upstream that publishes no digest must be declared unpinned with a
/// reason, which is greppable and auditable:
///
/// ```
/// use chutoro_bench_datasets::Integrity;
///
/// let integrity = Integrity::unpinned("upstream publishes no digest");
/// assert!(!integrity.is_pinned());
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Integrity {
    /// A pinned SHA-256 digest and the artefact's byte length.
    Pinned {
        /// Digest the fetched bytes must match.
        checksum: Checksum,
        /// Expected artefact length in bytes.
        size_bytes: u64,
    },
    /// A pin this milestone cannot yet verify, such as a signed manifest.
    ///
    /// The signature is declared so the surface exists, but roadmap 10.1.2
    /// ships no signature adapter; a recipe that needs one stays on
    /// [`Integrity::Pinned`] until roadmap 10.1.6 adds provenance.
    Signed {
        /// Digest the fetched bytes must match.
        checksum: Checksum,
        /// Expected artefact length in bytes.
        size_bytes: u64,
        /// Signature attesting to the digest.
        signature: SignatureSpec,
    },
    /// No digest is available; the justification says why that is acceptable.
    Unpinned {
        /// Why this source is accepted without a pinned digest.
        justification: &'static str,
    },
}

impl Integrity {
    /// Pin a source to a digest and byte length.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
    ///
    /// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0xab; 32]);
    /// let integrity = Integrity::pinned(checksum.clone(), 4096);
    /// assert_eq!(integrity.checksum(), Some(&checksum));
    /// ```
    #[must_use]
    pub const fn pinned(checksum: Checksum, size_bytes: u64) -> Self {
        Self::Pinned {
            checksum,
            size_bytes,
        }
    }

    /// Declare a source on which no digest is available, with a reason.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::Integrity;
    ///
    /// let integrity = Integrity::unpinned("upstream publishes no digest");
    /// assert_eq!(
    ///     integrity.justification(),
    ///     Some("upstream publishes no digest"),
    /// );
    /// ```
    #[must_use]
    pub const fn unpinned(justification: &'static str) -> Self {
        Self::Unpinned { justification }
    }

    /// Report whether this expectation pins a digest.
    ///
    /// Both [`Integrity::Pinned`] and [`Integrity::Signed`] carry a digest;
    /// only [`Integrity::Unpinned`] does not.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
    ///
    /// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
    /// assert!(Integrity::pinned(checksum, 8).is_pinned());
    /// assert!(!Integrity::unpinned("no digest").is_pinned());
    /// ```
    #[must_use]
    pub const fn is_pinned(&self) -> bool {
        !matches!(self, Self::Unpinned { .. })
    }

    /// Borrow the pinned digest, when one is present.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
    ///
    /// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
    /// assert_eq!(
    ///     Integrity::pinned(checksum.clone(), 8).checksum(),
    ///     Some(&checksum),
    /// );
    /// assert!(Integrity::unpinned("no digest").checksum().is_none());
    /// ```
    #[must_use]
    pub const fn checksum(&self) -> Option<&Checksum> {
        match self {
            Self::Pinned { checksum, .. } | Self::Signed { checksum, .. } => Some(checksum),
            Self::Unpinned { .. } => None,
        }
    }

    /// Return the expected byte length, when one is pinned.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
    ///
    /// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
    /// assert_eq!(Integrity::pinned(checksum, 8192).expected_size(), Some(8192));
    /// assert!(Integrity::unpinned("no digest").expected_size().is_none());
    /// ```
    #[must_use]
    pub const fn expected_size(&self) -> Option<u64> {
        match self {
            Self::Pinned { size_bytes, .. } | Self::Signed { size_bytes, .. } => Some(*size_bytes),
            Self::Unpinned { .. } => None,
        }
    }

    /// Return the unpinned justification, when this source is unpinned.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{Checksum, DigestAlgorithm, Integrity};
    ///
    /// assert_eq!(
    ///     Integrity::unpinned("no digest").justification(),
    ///     Some("no digest"),
    /// );
    /// ```
    #[must_use]
    pub const fn justification(&self) -> Option<&'static str> {
        match self {
            Self::Unpinned { justification } => Some(*justification),
            _ => None,
        }
    }
}

/// Description of a signature that attests to a pinned digest.
///
/// Declared so [`Integrity::Signed`] has a payload, but roadmap 10.1.2 ships no
/// adapter that verifies one; the type exists for roadmap 10.1.6 to consume.
/// It names the trust root only, deliberately without committing to a signature
/// format.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct SignatureSpec {
    /// Opaque reference to the signing key or trust root.
    key_reference: Arc<str>,
}

impl SignatureSpec {
    /// Create a signature specification from a key reference.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::SignatureSpec;
    ///
    /// let spec = SignatureSpec::new("release-key");
    /// assert_eq!(spec.key_reference(), "release-key");
    /// ```
    #[must_use]
    pub fn new(key_reference: impl Into<Arc<str>>) -> Self {
        Self {
            key_reference: key_reference.into(),
        }
    }

    /// Borrow the opaque key reference.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::SignatureSpec;
    ///
    /// assert_eq!(SignatureSpec::new("release-key").key_reference(), "release-key");
    /// ```
    #[must_use]
    pub fn key_reference(&self) -> &str {
        &self.key_reference
    }
}
