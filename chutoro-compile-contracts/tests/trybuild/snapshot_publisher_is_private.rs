//! Compile-fail trybuild fixture: the snapshot publisher is private to the
//! session module.
//!
//! Naming `SnapshotPublisher` must fail to resolve; publishers are created
//! only by the session constructor. The stderr file pins the error.

use chutoro_core::SnapshotPublisher;

fn main() {}