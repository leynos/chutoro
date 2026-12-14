//! Signature verification port.
//!
//! Roadmap 10.1.2 declares the port so signature verification is
//! *expressible*, but ships no adapter: no dataset in scope publishes a
//! signature, and roadmap 10.1.6 owns provenance, trust roots, expiry, and
//! revocation. A recipe that wants to attest a pinned digest implements this
//! port; until then, [`Integrity::Signed`](crate::Integrity::Signed) is the
//! only way to declare a signed source and no code checks it.

use crate::{Checksum, RecipeError, SignatureSpec};

/// Verify that a signature attests to a pinned digest.
///
/// # Examples
///
/// A verifier that accepts every signature is enough to prove a recipe can be
/// written against the port without an adapter:
///
/// ```
/// use chutoro_bench_datasets::{
///     Checksum, DigestAlgorithm, RecipeError, SignatureSpec, SignatureVerifier,
/// };
///
/// #[derive(Debug)]
/// struct AcceptAll;
///
/// impl SignatureVerifier for AcceptAll {
///     fn verify(
///         &self,
///         _checksum: &Checksum,
///         _signature: &[u8],
///         _spec: &SignatureSpec,
///     ) -> Result<(), RecipeError> {
///         Ok(())
///     }
/// }
///
/// let checksum = Checksum::new(DigestAlgorithm::Sha256, [0; 32]);
/// let spec = SignatureSpec::new("release-key");
/// AcceptAll.verify(&checksum, b"signature", &spec)?;
/// # Ok::<(), RecipeError>(())
/// ```
pub trait SignatureVerifier: Send + Sync {
    /// Verify `signature` against `checksum` for the trust root in `spec`.
    ///
    /// # Errors
    ///
    /// Returns [`RecipeError`] when the signature does not attest to the
    /// digest or the trust root cannot be resolved.
    fn verify(
        &self,
        checksum: &Checksum,
        signature: &[u8],
        spec: &SignatureSpec,
    ) -> Result<(), RecipeError>;
}
