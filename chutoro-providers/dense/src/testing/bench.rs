//! Benchmark-only fixtures for the dense provider.
//!
//! These helpers expose ordinary provider values and an opaque packed batch;
//! they never expose `DensePointView` or a SIMD token. They live in a
//! submodule so the Arrow and Parquet fixture builders remain a separately
//! readable unit and every testing module stays within the source-file limit.

use super::FixtureError;
use crate::DenseMatrixProvider;
use crate::simd::{
    CountedKernel, DensePointView, Dimension, MatrixValues, RowCount, RowIndex, RowMajorMatrix,
};

/// Builds a dense provider from row-major values for benchmark fixtures.
///
/// The caller supplies the values already flattened in row-major order; this
/// helper checks the declared shape rather than guessing it, so a benchmark's
/// workload definition and its generated data cannot drift apart silently.
///
/// # Examples
/// ```ignore
/// let provider = provider_from_rows("bench", 2, 3, vec![0.0; 6])?;
/// assert_eq!(provider.dimension(), 3);
/// ```
///
/// # Errors
/// Returns [`FixtureError::MatrixShape`] when `rows * dimension` does not
/// equal `values.len()`.
pub fn provider_from_rows(
    name: impl Into<String>,
    rows: usize,
    dimension: usize,
    values: Vec<f32>,
) -> Result<DenseMatrixProvider, FixtureError> {
    let expected = rows.saturating_mul(dimension);
    if values.len() != expected {
        return Err(FixtureError::MatrixShape {
            rows,
            dimension,
            expected,
            actual: values.len(),
        });
    }
    Ok(DenseMatrixProvider::from_parts(
        name, rows, dimension, values,
    ))
}

/// A packed query-to-points batch prepared outside a benchmark's timed loop.
///
/// The batch owns its aligned, dimension-major storage. Building it pays the
/// packing cost once, so [`Self::score`] measures only the selected
/// query-to-points kernel and dispatch. The type deliberately hides
/// `DensePointView` and every SIMD token from the benchmark's public surface.
#[derive(Debug)]
pub struct PackedQueryBatch {
    /// Packed candidate coordinates owned by this batch.
    view: DensePointView<'static>,
}

impl PackedQueryBatch {
    /// Packs the selected candidate rows for repeated kernel measurement.
    ///
    /// # Examples
    /// ```ignore
    /// let batch = PackedQueryBatch::new(&values, 3, 2, &[1, 2])?;
    /// assert_eq!(batch.point_count(), 2);
    /// ```
    ///
    /// # Errors
    /// Returns [`FixtureError::MatrixShape`] when the source shape is
    /// inconsistent, or [`FixtureError::DataSource`] when a candidate index is
    /// outside the source rows.
    pub fn new(
        values: &[f32],
        rows: usize,
        dimension: usize,
        candidates: &[usize],
    ) -> Result<Self, FixtureError> {
        let expected = rows.saturating_mul(dimension);
        if values.len() != expected {
            return Err(FixtureError::MatrixShape {
                rows,
                dimension,
                expected,
                actual: values.len(),
            });
        }
        let matrix = RowMajorMatrix::new(
            MatrixValues::new(values),
            RowCount::new(rows),
            Dimension::new(dimension),
        );
        let indices = candidates
            .iter()
            .copied()
            .map(RowIndex::new)
            .collect::<Vec<_>>();
        let view = DensePointView::from_row_indices(matrix, &indices)?.detach();
        Ok(Self { view })
    }

    /// Returns the number of logical points in the prepared batch.
    #[must_use]
    pub const fn point_count(&self) -> usize {
        self.view.point_count()
    }

    /// Returns the number of coordinates in each logical point.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.view.dimension().get()
    }

    /// Runs the selected packed kernel into `out`.
    ///
    /// # Examples
    /// ```ignore
    /// let mut out = vec![0.0; batch.point_count()];
    /// batch.score(query, &mut out)?;
    /// ```
    ///
    /// # Errors
    /// Returns [`FixtureError::BufferShape`] when the query or output length
    /// disagrees with the prepared batch.
    pub fn score(&self, query: &[f32], out: &mut [f32]) -> Result<(), FixtureError> {
        if query.len() != self.dimension() || out.len() != self.point_count() {
            return Err(FixtureError::BufferShape {
                expected_dimension: self.dimension(),
                expected_points: self.point_count(),
                query: query.len(),
                out: out.len(),
            });
        }
        crate::simd::query_points_kernel(query, &self.view, out);
        Ok(())
    }

    /// Runs one forced packed kernel into `out`.
    ///
    /// Returns `false`, leaving `out` untouched, when the kernel is
    /// unavailable or the query or output length disagrees with the batch.
    ///
    /// # Examples
    /// ```ignore
    /// assert!(batch.score_with(CountedKernel::Scalar, query, &mut out));
    /// ```
    #[must_use]
    pub fn score_with(&self, kernel: CountedKernel, query: &[f32], out: &mut [f32]) -> bool {
        if query.len() != self.dimension() || out.len() != self.point_count() {
            return false;
        }
        let Some(kernels) = crate::simd::counted_kernels(kernel) else {
            return false;
        };
        (kernels.query_points)(query, &self.view, out);
        true
    }
}

/// Computes one pairwise distance with a forced kernel.
///
/// Returns `None` when the kernel is unavailable or the rows differ in length.
///
/// # Examples
/// ```ignore
/// assert_eq!(kernel_distance(CountedKernel::Scalar, &[0.0], &[3.0]), Some(3.0));
/// ```
#[must_use]
pub fn kernel_distance(kernel: CountedKernel, left: &[f32], right: &[f32]) -> Option<f32> {
    if left.len() != right.len() {
        return None;
    }
    crate::simd::counted_kernels(kernel).map(|kernels| (kernels.pairwise)(left, right))
}

/// Returns the selected Euclidean backend's stable name for benchmark reports.
///
/// # Examples
/// ```ignore
/// assert!(["scalar", "avx2", "avx512", "neon", "portable_simd"]
///     .contains(&selected_backend_name()));
/// ```
#[must_use]
pub fn selected_backend_name() -> &'static str {
    crate::simd::selected_backend_name()
}
