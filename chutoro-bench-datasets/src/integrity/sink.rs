//! Object-safe digest façade over `sha2`.
//!
//! `sha2::Digest` cannot be used through a trait object: `update<B:
//! AsRef<[u8]>>` is generic, and `new() -> Self` requires `Self: Sized`. The
//! crate therefore streams bytes through [`DigestSink`], which erases the
//! concrete hasher behind two object-safe methods: slice-based `update` and a
//! boxed-consuming `finish` that returns the crate's [`Checksum`].

use sha2::{Digest, Sha256};

use crate::{Checksum, DigestAlgorithm};

/// Incremental digest sink that yields a [`Checksum`] when finished.
///
/// A sink is fed bytes as they are produced and consumed exactly once by
/// [`DigestSink::finish`]. It is `Send` so a transfer adapter can move it
/// between threads.
pub trait DigestSink: Send {
    /// Feed the next chunk of input bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{DigestSink, Sha256Sink};
    ///
    /// let mut sink = Sha256Sink::new();
    /// sink.update(b"ab");
    /// sink.update(b"c");
    /// ```
    fn update(&mut self, chunk: &[u8]);

    /// Finish the digest and return the computed checksum.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::{DigestSink, Sha256Sink};
    ///
    /// // SHA-256 of the empty input.
    /// let empty = Box::new(Sha256Sink::new());
    /// assert_eq!(
    ///     empty.finish().to_string(),
    ///     "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    /// );
    /// ```
    #[must_use]
    fn finish(self: Box<Self>) -> Checksum;
}

/// SHA-256 [`DigestSink`] backed by `sha2::Sha256`.
///
/// # Examples
///
/// ```
/// use chutoro_bench_datasets::{DigestSink, Sha256Sink};
///
/// // SHA-256 of "abc".
/// let mut sink = Sha256Sink::new();
/// sink.update(b"abc");
/// assert_eq!(
///     Box::new(sink).finish().to_string(),
///     "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
/// );
/// ```
#[derive(Clone, Debug, Default)]
pub struct Sha256Sink {
    /// Buffered SHA-256 hasher state.
    hasher: Sha256,
}

impl Sha256Sink {
    /// Create a fresh SHA-256 sink.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::Sha256Sink;
    ///
    /// let _sink = Sha256Sink::new();
    /// ```
    #[must_use]
    pub fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }
}

impl DigestSink for Sha256Sink {
    fn update(&mut self, chunk: &[u8]) {
        self.hasher.update(chunk);
    }

    fn finish(self: Box<Self>) -> Checksum {
        let digest: [u8; 32] = self.hasher.finalize().into();
        Checksum::new(DigestAlgorithm::Sha256, digest)
    }
}

/// Create the [`DigestSink`] that computes `algorithm`.
///
/// Only SHA-256 is supported, matching [`DigestAlgorithm`]'s single inhabited
/// variant.
///
/// # Examples
///
/// ```
/// use chutoro_bench_datasets::{DigestAlgorithm, DigestSink, new_digest_sink};
///
/// let sink = new_digest_sink(DigestAlgorithm::Sha256);
/// assert_eq!(sink.finish().algorithm(), DigestAlgorithm::Sha256);
/// ```
#[must_use]
pub fn new_digest_sink(algorithm: DigestAlgorithm) -> Box<dyn DigestSink> {
    match algorithm {
        DigestAlgorithm::Sha256 => Box::new(Sha256Sink::new()),
    }
}
