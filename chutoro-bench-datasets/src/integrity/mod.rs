//! Streaming digest computation and whole-file verification.
//!
//! Integrity is a domain concern: the crate derives a
//! [`Checksum`](crate::Checksum) from bytes it is handed and compares that
//! against a pin. Nothing here touches the network or the filesystem, so the
//! module compiles into the default feature set and stays independent of every
//! adapter.
//!
//! [`DigestSink`] is the object-safe façade over `sha2::Digest`, whose
//! `update` and `new` methods are generic and therefore unusable through a
//! trait object. [`verify_file`] is the single path by which bytes read back
//! from disk — such as a resumed partial download — reach publication, so it
//! trusts nothing except the bytes it actually reads.

mod sink;
mod verify;

pub use sink::{DigestSink, Sha256Sink, new_digest_sink};
pub use verify::verify_file;
