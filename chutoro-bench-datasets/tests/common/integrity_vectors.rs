//! Known-answer SHA-256 vectors shared by the integrity test suites.
//!
//! Included only by `integrity.rs` and `integrity_verify.rs`, via
//! `#[path = "common/integrity_vectors.rs"] mod integrity_vectors;`. It is
//! deliberately not part of `common/mod.rs`: `common` is compiled into every
//! integration-test crate, so a vector used by two of them would be dead code
//! in the rest and fail the workspace's `-D warnings` build.

use chutoro_bench_datasets::{Checksum, DigestAlgorithm};

/// Known SHA-256 digest of the empty input, as a constructed `Checksum`.
///
/// Built with [`Checksum::new`] rather than parsed from hex so the constant
/// needs no fallible conversion and carries no `expect` in a non-test helper.
pub(crate) const SHA256_EMPTY: Checksum = Checksum::new(
    DigestAlgorithm::Sha256,
    [
        0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9,
        0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
        0xb8, 0x55,
    ],
);

/// Known SHA-256 digest of `"abc"`, as a constructed `Checksum`.
pub(crate) const SHA256_ABC: Checksum = Checksum::new(
    DigestAlgorithm::Sha256,
    [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ],
);
