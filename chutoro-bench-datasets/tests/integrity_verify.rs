//! Integration tests for [`verify_file`]'s whole-file digest contract.
//!
//! Split from `integrity.rs` (which covers checksum parsing and `DigestSink`)
//! so each file stays within the repository's 400-line source limit. These
//! tests exercise the read path: buffer-boundary correctness, mutation and
//! truncation rejection, and the read-error classification that keeps a disk
//! fault from masquerading as tampering.

use std::error::Error;

use chutoro_bench_datasets::{
    Checksum, DigestSink, FailureClass, IntegrityFailure, RecipeError, Sha256Sink, verify_file,
};
use rstest::rstest;

mod common;
#[path = "common/integrity_vectors.rs"]
mod integrity_vectors;
use common::expect_err;
use integrity_vectors::{SHA256_ABC, SHA256_EMPTY};

/// Compute the SHA-256 of `bytes` with the production one-shot sink.
///
/// Tests that build an input at runtime digest it here rather than hard-coding
/// a constant. It lives in this test file, not `common`, because only this
/// file uses it; a helper in `common` would be dead code in the other
/// integration-test crates that also compile `common`.
fn sha256_digest(bytes: &[u8]) -> Checksum {
    let mut sink = Sha256Sink::new();
    sink.update(bytes);
    Box::new(sink).finish()
}

/// Unwrap a verification error into its typed integrity failure.
fn verification_failure(error: RecipeError) -> IntegrityFailure {
    match error {
        RecipeError::Integrity(failure) => *failure,
        other => panic!("expected an integrity failure, got: {other}"),
    }
}

/// Build `length` bytes from a non-repeating index pattern.
///
/// The low eight bits of `index * stride` walk the whole `u8` range without
/// the modulo (`integer_division_remainder_used` is denied), a truncating cast
/// (`cast_possible_truncation`), or `to_le_bytes` (`little_endian_bytes`). It
/// never repeats within a buffer, so a chunk-order or offset bug cannot cancel
/// out in the digest.
fn patterned_bytes(length: usize, stride: usize) -> Vec<u8> {
    (0..length)
        .map(|index| u8::try_from(index.wrapping_mul(stride) & 0xff).unwrap_or(0))
        .collect()
}

/// [`verify_file`]'s read buffer, restated here so the boundary cases below
/// cannot silently drift from the production constant.
const READ_BUFFER_BYTES: usize = 64 * 1024;

#[rstest]
#[case::empty(b"".as_slice(), SHA256_EMPTY)]
#[case::abc(b"abc".as_slice(), SHA256_ABC)]
fn verify_file_accepts_matching_bytes(#[case] input: &[u8], #[case] expected: Checksum) {
    verify_file(input, &expected).expect("matching bytes should verify");
}

/// Inputs around the 64 KiB read buffer must hash as one stream, not per chunk.
///
/// Off-by-one at the buffer boundary is exactly where a reader loop that
/// mishandles a full buffer, a short final read, or an empty read would lose or
/// double-count bytes. Each input is verified against a checksum computed over
/// the whole buffer, so any per-chunk divergence fails here.
#[rstest]
#[case::one_below(READ_BUFFER_BYTES - 1)]
#[case::exactly_one_buffer(READ_BUFFER_BYTES)]
#[case::one_above(READ_BUFFER_BYTES + 1)]
#[case::several_buffers(READ_BUFFER_BYTES * 3 + 7)]
fn verify_file_accepts_inputs_spanning_read_buffers(#[case] length: usize) {
    // A non-repeating pattern keeps a chunk-order bug from cancelling out.
    let input = patterned_bytes(length, 31);

    verify_file(input.as_slice(), &sha256_digest(&input))
        .expect("a whole-buffer digest must verify regardless of read boundaries");
}

/// A mutation in the second read buffer is still rejected.
///
/// This proves the verifier hashes bytes past the first 64 KiB rather than
/// stopping at the first buffer and comparing a prefix digest.
#[test]
fn verify_file_rejects_a_mutation_after_the_first_read_buffer() {
    let input = patterned_bytes(READ_BUFFER_BYTES + 16, 17);
    let expected = sha256_digest(&input);
    let mut mutated = input.clone();
    if let Some(byte) = mutated.get_mut(READ_BUFFER_BYTES + 8) {
        *byte ^= 0x01;
    }

    let failure = verification_failure(
        verify_file(mutated.as_slice(), &expected)
            .expect_err("a mutation past the first read buffer must be rejected"),
    );

    assert!(
        matches!(failure, IntegrityFailure::DigestMismatch { .. }),
        "expected DigestMismatch, got: {failure:?}",
    );
}

#[test]
fn verify_file_rejects_a_single_flipped_byte() {
    let mut corrupted = *b"abc";
    corrupted[1] ^= 0x01;

    let failure = verification_failure(expect_err!(
        verify_file(&corrupted[..], &SHA256_ABC),
        "a one-byte mutation must be rejected"
    ));
    let IntegrityFailure::DigestMismatch {
        expected: reported,
        actual,
    } = failure
    else {
        panic!("expected DigestMismatch, got: {failure:?}");
    };
    assert_eq!(reported, SHA256_ABC);
    assert_ne!(actual, SHA256_ABC);
}

#[test]
fn verify_file_rejects_truncated_input() {
    let failure = verification_failure(expect_err!(
        verify_file(&b"ab"[..], &SHA256_ABC),
        "a truncated input must not match the full-length digest"
    ));

    assert!(matches!(failure, IntegrityFailure::DigestMismatch { .. }));
}

/// A reader that yields a fixed prefix, optionally injects one interrupted
/// read, then either fails with a chosen [`std::io::ErrorKind`] or ends.
///
/// The prefix lets a test prove the failure arrives *after* some bytes were
/// hashed, which is the case a truncated upload produces. The terminal action
/// is an [`Option`] rather than a sentinel kind, so no real error kind is
/// overloaded to mean "end cleanly".
struct FailingReader {
    /// Bytes handed out before the terminal action.
    prefix: &'static [u8],
    /// Bytes of `prefix` already returned.
    served: usize,
    /// Whether to inject one `Interrupted` read before the terminal action.
    interrupt_first: bool,
    /// Whether the single interruption has been emitted.
    interrupted: bool,
    /// Kind of the terminal error; `None` ends the stream cleanly.
    terminal: Option<std::io::ErrorKind>,
}

impl FailingReader {
    /// Build a reader over `prefix` that fails with `kind` after `prefix`.
    const fn failing_after(prefix: &'static [u8], kind: std::io::ErrorKind) -> Self {
        Self {
            prefix,
            served: 0,
            interrupt_first: false,
            interrupted: false,
            terminal: Some(kind),
        }
    }

    /// Build a reader that emits one `Interrupted` read, then serves `prefix`,
    /// then succeeds at end-of-stream.
    const fn interrupted_then_eof(prefix: &'static [u8]) -> Self {
        Self {
            prefix,
            served: 0,
            interrupt_first: true,
            interrupted: false,
            terminal: None,
        }
    }
}

impl std::io::Read for FailingReader {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.interrupt_first && !self.interrupted {
            self.interrupted = true;
            return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
        }
        let remaining = self.prefix.get(self.served..).unwrap_or_default();
        if remaining.is_empty() {
            return self
                .terminal
                .map_or(Ok(0), |kind| Err(std::io::Error::from(kind)));
        }
        let written = remaining.len().min(buffer.len());
        if let (Some(dst), Some(src)) = (buffer.get_mut(..written), remaining.get(..written)) {
            dst.copy_from_slice(src);
        }
        self.served += written;
        Ok(written)
    }
}

/// A read failure is reported as `PortIo`, never as a digest mismatch, and the
/// chosen error kind survives so classification can tell transient from local.
#[rstest]
#[case::timed_out(std::io::ErrorKind::TimedOut, FailureClass::Transient)]
#[case::would_block(std::io::ErrorKind::WouldBlock, FailureClass::Transient)]
#[case::not_found(std::io::ErrorKind::NotFound, FailureClass::Local)]
fn verify_file_reports_read_failure_after_partial_data(
    #[case] kind: std::io::ErrorKind,
    #[case] class: FailureClass,
) {
    let reader = FailingReader::failing_after(b"ab", kind);
    let error = expect_err!(
        verify_file(reader, &SHA256_ABC),
        "a failing reader must not verify a full-length digest"
    );

    assert!(
        matches!(error, RecipeError::PortIo { .. }),
        "a read failure must be PortIo, not a digest mismatch: {error:?}",
    );
    assert_eq!(error.class(), class);
    assert!(
        error.source().is_some(),
        "PortIo must retain the io::Error as its source",
    );
}

/// An `Interrupted` read is retried rather than failing the verification, so a
/// reader that interrupts once and then serves the full input verifies.
#[test]
fn verify_file_retries_an_interrupted_read_then_verifies() {
    let reader = FailingReader::interrupted_then_eof(b"abc");

    verify_file(reader, &SHA256_ABC).expect("an interrupted read is retried, not fatal");
}
