//! Compile-fail trybuild fixture: callers cannot construct a snapshot.
//!
//! `ClusteringSnapshot` is public and `Clone`, but every field is private, so
//! only the session's publisher can build one. The stderr file pins the
//! private-field error.

use std::sync::Arc;

use chutoro_core::ClusteringSnapshot;

fn main() {
    let _snapshot = ClusteringSnapshot {
        version: 1,
        labels: Arc::new(Vec::new()),
    };
}