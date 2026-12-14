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
//! trait object. [`verify_file`] is a whole-file digest verifier over a
//! [`std::io::Read`] source: it trusts nothing except the bytes it actually
//! reads.
//!
//! Stage A provides this check; it does not yet enforce it. Stage B
//! (resumable transfer) is planned to route bytes read back from disk, such as
//! a resumed partial download, through [`verify_file`] before publication.
//! Until that wiring lands, callers that adopt `verify_file` must do so
//! themselves, and the check is available rather than mandatory on the
//! publication path.

mod sink;
mod verify;

pub use sink::{DigestSink, Sha256Sink, new_digest_sink};
pub use verify::verify_file;
