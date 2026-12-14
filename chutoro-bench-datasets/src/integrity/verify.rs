//! Whole-file verification against a pinned checksum.
//!
//! [`verify_file`] streams a reader through a fresh [`DigestSink`] and compares
//! the result with the expected [`Checksum`]. It deliberately holds no state
//! across calls: a resumed partial download is re-read from offset zero, so the
//! digest describes the bytes actually present rather than the bytes some
//! earlier process once wrote.
//!
//! The function returns a [`RecipeError`] rather than a bare
//! [`IntegrityFailure`] so a read failure and a digest mismatch stay
//! distinguishable. Conflating the two would let a transient local I/O fault
//! masquerade as suspected tampering: a mismatch on a resumed transfer earns
//! the single clean restart and a second mismatch is fatal, so an I/O error
//! reported as a mismatch would burn that restart and then fail permanently.

use std::io::{ErrorKind, Read};

use crate::{Checksum, DigestSink, IntegrityFailure, PortName, RecipeError, Sha256Sink};

/// Read buffer size for [`verify_file`].
///
/// 64 KiB keeps the syscall count low without holding a large allocation per
/// verification pass.
const READ_BUFFER_BYTES: usize = 64 * 1024;

/// Verify that `reader` yields exactly the bytes `expected` describes.
///
/// The reader is consumed to end-of-stream through a fixed-size buffer, hashed
/// in one pass, and the resulting [`Checksum`] is compared with `expected`. A
/// single differing byte produces [`RecipeError::Integrity`] carrying
/// [`IntegrityFailure::DigestMismatch`] with both the pinned and computed
/// digests. A read failure produces [`RecipeError::PortIo`] for the storage
/// port, retaining the [`std::io::Error`] so the caller can tell a corrupted
/// artefact from a failing disk and can classify a transient read as
/// retryable.
///
/// # Examples
///
/// ```
/// use chutoro_bench_datasets::{Checksum, verify_file};
///
/// // SHA-256 of "abc".
/// let expected = Checksum::parse(concat!(
///     "sha256:",
///     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
/// ))?;
/// verify_file(&b"abc"[..], &expected)?;
/// # Ok::<(), chutoro_bench_datasets::RecipeError>(())
/// ```
///
/// A mismatch is rejected:
///
/// ```
/// use chutoro_bench_datasets::{
///     Checksum, IntegrityFailure, RecipeError, verify_file,
/// };
///
/// let expected = Checksum::parse(concat!(
///     "sha256:",
///     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
/// ))?;
/// let error = verify_file(&b"abd"[..], &expected)
///     .expect_err("A one-byte mutation cannot match the pinned digest");
/// assert!(matches!(
///     error,
///     RecipeError::Integrity(failure)
///         if matches!(failure.as_ref(), IntegrityFailure::DigestMismatch { .. })
/// ));
/// # Ok::<(), RecipeError>(())
/// ```
///
/// # Errors
///
/// Returns [`RecipeError::Integrity`] carrying
/// [`IntegrityFailure::DigestMismatch`] when the computed digest differs from
/// `expected`, and [`RecipeError::PortIo`] for the storage port when reading
/// from `reader` fails.
#[must_use = "verification result must be checked"]
pub fn verify_file(mut reader: impl Read, expected: &Checksum) -> Result<(), RecipeError> {
    let actual = hash_reader(&mut reader)?;
    if &actual == expected {
        Ok(())
    } else {
        Err(RecipeError::integrity(IntegrityFailure::DigestMismatch {
            expected: expected.clone(),
            actual,
        }))
    }
}

/// Stream `reader` through a fresh SHA-256 sink and return the digest.
///
/// Reads until end-of-stream, retrying an [`ErrorKind::Interrupted`] read that
/// a signal cut short. Any other read failure becomes a storage-port error, so
/// a caller never mistakes a disk fault for a digest mismatch.
fn hash_reader(reader: &mut impl Read) -> Result<Checksum, RecipeError> {
    let mut sink: Box<dyn DigestSink> = Box::new(Sha256Sink::new());
    let mut buffer = vec![0_u8; READ_BUFFER_BYTES];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                if let Some(chunk) = buffer.get(..read) {
                    sink.update(chunk);
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => {
                // Keep the error kind so a transient read fault (`TimedOut`,
                // `WouldBlock`) stays retryable rather than collapsing to a
                // formatted string that `classify_port` would call `Local`.
                return Err(RecipeError::port_io(PortName::Storage, error));
            }
        }
    }
    Ok(sink.finish())
}
