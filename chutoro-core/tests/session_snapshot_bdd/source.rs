//! Scenario data source for the snapshot-reader behavioural suite.
//!
//! The suite defines its own source, as the append suite does, because the
//! shared `FailableSource` fixture carries failure modes and methods this
//! one-scenario binary cannot use, and `dead_code` is denied in test builds.

use std::sync::atomic::{AtomicBool, Ordering};

use chutoro_core::{DataSource, DataSourceError, MetricDescriptor};

/// A scenario source over scalar points that can be made to fail on demand.
#[derive(Debug)]
pub(super) struct SnapshotSource {
    /// Scalar values the source serves, one point per entry.
    values: Vec<f32>,
    /// Whether distance queries currently fail.
    should_fail: AtomicBool,
}

impl SnapshotSource {
    /// Builds a working source over `values`.
    pub(super) const fn new(values: Vec<f32>) -> Self {
        Self {
            values,
            should_fail: AtomicBool::new(false),
        }
    }

    /// Makes every subsequent distance query fail.
    pub(super) fn fail(&self) {
        self.should_fail.store(true, Ordering::SeqCst);
    }
}

impl DataSource for SnapshotSource {
    fn len(&self) -> usize {
        self.values.len()
    }

    fn name(&self) -> &'static str {
        "session-snapshot-bdd"
    }

    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        if self.should_fail.load(Ordering::SeqCst) {
            return Err(DataSourceError::OutOfBounds { index: i.max(j) });
        }
        let left = self
            .values
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let right = self
            .values
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok(left.mul_add(1.0, std::ops::Neg::neg(*right)).abs())
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        MetricDescriptor::new("session-snapshot-bdd:abs")
    }
}
