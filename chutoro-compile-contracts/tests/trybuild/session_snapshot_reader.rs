//! Compile-pass trybuild fixture verifying the public snapshot-reader surface.
//!
//! This file asserts the trait bounds a reader must satisfy, that a snapshot
//! is `Send + Sync`, and that a reader moved to another thread does not borrow
//! the session: the session may keep appending and refreshing while the reader
//! thread is alive. It is compiled (not executed) by the `trybuild` harness.

use std::sync::Arc;

use chutoro_core::{
    ChutoroBuilder, ClusteringSnapshot, DataSource, DataSourceError, MetricDescriptor,
    SnapshotReader,
};

struct Dummy(Vec<f32>);

impl DataSource for Dummy {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn name(&self) -> &str {
        "dummy"
    }

    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let left = self
            .0
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let right = self
            .0
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok((left - right).abs())
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        MetricDescriptor::new("abs")
    }
}

fn assert_reader_traits<T: Clone + Send + Sync + 'static>() {}

fn assert_snapshot_traits<T: Send + Sync>() {}

fn main() {
    assert_reader_traits::<SnapshotReader>();
    assert_snapshot_traits::<ClusteringSnapshot>();

    let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 3.0]));
    let mut session = ChutoroBuilder::new()
        .with_min_cluster_size(2)
        .build_session(source)
        .expect("the cpu-enabled session API must compile");
    let reader = session.snapshot_reader();

    let (version_tx, version_rx) = std::sync::mpsc::channel();
    let reader_thread = std::thread::spawn(move || {
        let snapshot = reader.snapshot();
        let version = snapshot.version();
        let labels = snapshot.labels();
        let label_count = labels.len();
        version_tx
            .send((version, label_count))
            .expect("the main thread must be listening");
    });

    // The reader is owned by the other thread, so the session is free to
    // mutate while that thread is alive.
    session.append(&[0, 1, 2, 3]).expect("append must compile");
    session.refresh().expect("refresh must compile");

    let observed = version_rx
        .recv()
        .expect("the reader thread must report a version");
    reader_thread.join().expect("the reader thread must not panic");
    let _observed = observed;

    let snapshot = session.snapshot();
    let _labels: &[usize] = snapshot.label_slice();
    let _reader = session.snapshot_reader();
    let _version: u64 = session.snapshot_version();
}