//! Tests for SIMD-aware Euclidean distance kernels.
//!
//! This module groups the dense SIMD test surface that is small enough to live
//! beside the implementation. The inline tests cover shared data structures,
//! public batch entry points, and the snapshots that keep the backend discovery
//! contract visible.
//!
//! The [`entrypoints`] submodule checks the ordinary Euclidean entry points and
//! backend selection paths used by production code. The [`support_masks`]
//! submodule verifies the compile-time and runtime support masks, complementing
//! the `chutoro-compile-contracts` trybuild tests that enforce nightly
//! portable-SIMD feature gating. The
//! [`parity`] submodule is the property-based backend parity suite: it
//! enumerates backends through [`dispatch::enabled_backends`], resolves concrete
//! kernels through `kernels`, and compares every enabled backend with the
//! scalar oracle using the [`semantics::DistanceSemantics`] contract.
//!
//! Together these layers keep dispatch, feature gating, and backend numerical
//! behaviour aligned without requiring tests to assume a particular host CPU.

use super::dispatch::{self, CompiledSimdSupport, CpuSimdSupport, RuntimeSimdSupport};
use super::kernels;
use super::*;
use rstest::{fixture, rstest};

mod backend_expectations;
mod config_tests;
mod entrypoints;
mod lanes;
mod named_backend;
mod parity;
mod point_view;
mod support_masks;

/// Tolerance shared by the inline dense SIMD smoke tests.
const CLOSE_TOLERANCE: f32 = 1.0e-6_f32;

/// Absolute difference between two distances.
///
/// A pure query so the comparison and its diagnostics belong to the calling
/// test rather than to a shared assertion helper.
#[expect(
    clippy::float_arithmetic,
    reason = "a tolerance-based assertion must calculate the distance delta"
)]
fn distance_delta(left: Distance, right: Distance) -> f32 {
    (left.get() - right.get()).abs()
}

/// Asserts that two distances agree within [`CLOSE_TOLERANCE`].
///
/// Implemented as a macro so a failure reports the calling test's line.
macro_rules! assert_close {
    ($left:expr, $right:expr $(,)?) => {{
        let left = $left;
        let right = $right;
        let delta = $crate::simd::tests::distance_delta(left, right);
        assert!(
            delta <= $crate::simd::tests::CLOSE_TOLERANCE,
            "left={}, right={}, delta={delta}, tolerance={}",
            left.get(),
            right.get(),
            $crate::simd::tests::CLOSE_TOLERANCE,
        );
    }};
}

// The re-export exists for the submodule tests that compare a SIMD entry with
// the scalar oracle; the NEON-only build has none of those and uses the macro
// directly in this module.
#[cfg(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "simd_avx2", feature = "simd_avx512")
    ),
    all(feature = "nightly_portable_simd", nightly)
))]
pub(crate) use assert_close;

/// Three two-dimensional rows used by the batch tests.
#[fixture]
fn matrix_3x2() -> RowMajorMatrix<'static> {
    const VALUES: [f32; 6] = [1.0, 2.0, 4.0, 6.0, 2.0, 1.0];
    RowMajorMatrix::new(
        MatrixValues::new(&VALUES),
        RowCount::new(3),
        Dimension::new(2),
    )
}

#[rstest]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, false, false), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(true, true, true), true),
    dispatch::EuclideanBackend::Scalar
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(true, false, false), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(true, false, false), false),
    dispatch::EuclideanBackend::Avx2
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(true, true, false), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(true, true, false), false),
    dispatch::EuclideanBackend::Avx512
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, false, true), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(false, false, true), false),
    dispatch::EuclideanBackend::Neon
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, false, false), true),
    RuntimeSimdSupport::new(CpuSimdSupport::new(false, false, false), true),
    dispatch::EuclideanBackend::PortableSimd
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(true, false, false), true),
    RuntimeSimdSupport::new(CpuSimdSupport::new(true, false, false), true),
    dispatch::EuclideanBackend::Avx2
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, true, false), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(false, false, false), false),
    dispatch::EuclideanBackend::Scalar
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, false, true), false),
    RuntimeSimdSupport::new(CpuSimdSupport::new(false, false, false), false),
    dispatch::EuclideanBackend::Scalar
)]
#[case(
    CompiledSimdSupport::new(CpuSimdSupport::new(false, false, false), true),
    RuntimeSimdSupport::new(CpuSimdSupport::new(false, false, false), false),
    dispatch::EuclideanBackend::Scalar
)]
fn choose_euclidean_backend_prefers_best_enabled_supported_backend(
    #[case] compiled: CompiledSimdSupport,
    #[case] runtime: RuntimeSimdSupport,
    #[case] expected: dispatch::EuclideanBackend,
) {
    assert_eq!(
        dispatch::choose_euclidean_backend(compiled, runtime),
        expected
    );
}

#[rstest]
#[case(dispatch::EuclideanBackend::Scalar, 2, 2, false)]
#[case(dispatch::EuclideanBackend::Scalar, 2, 0, false)]
#[case(dispatch::EuclideanBackend::Avx2, 2, 0, false)]
#[case(dispatch::EuclideanBackend::Avx2, 2, 1, false)]
#[case(dispatch::EuclideanBackend::Avx512, 2, 1, false)]
#[case(dispatch::EuclideanBackend::Neon, 2, 1, false)]
#[case(dispatch::EuclideanBackend::Avx2, 0, 2, false)]
#[case(dispatch::EuclideanBackend::Avx2, 2, 2, true)]
#[case(dispatch::EuclideanBackend::Avx512, 2, 2, true)]
#[case(dispatch::EuclideanBackend::Neon, 2, 2, true)]
#[case(dispatch::EuclideanBackend::PortableSimd, 2, 2, true)]
#[case(dispatch::EuclideanBackend::PortableSimd, 2, 1, false)]
fn query_point_packing_requires_simd_backend(
    #[case] backend: dispatch::EuclideanBackend,
    #[case] dimension: usize,
    #[case] candidate_count: usize,
    #[case] expected: bool,
) {
    assert_eq!(
        should_pack_query_points_for_backend(backend, dimension, candidate_count),
        expected
    );
}

#[rstest]
#[case(vec![0.0], vec![1.0])]
#[case(vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 8.0])]
#[case(vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![5.0, 4.0, 3.0, 2.0, 1.0])]
#[case(
    vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0],
    vec![2.0, 3.0, 5.0, 9.0, 17.0, 33.0, 65.0, 129.0, 257.0],
)]
fn euclidean_distance_matches_scalar_reference(#[case] left: Vec<f32>, #[case] right: Vec<f32>) {
    let expected = kernels::euclidean_distance_scalar(&left, &right);
    let actual = euclidean_distance(RowSlice::new(&left), RowSlice::new(&right));
    assert_close!(actual, Distance::new(expected));
}

#[rstest]
#[case(vec![f32::NAN, 1.0], vec![0.0, 0.0])]
#[case(vec![f32::INFINITY, 1.0], vec![0.0, 0.0])]
#[case(vec![f32::NEG_INFINITY, 1.0], vec![0.0, 0.0])]
#[case(vec![1.0, 0.0], vec![f32::NAN, 0.0])]
fn euclidean_distance_canonicalizes_non_finite_inputs_to_nan(
    #[case] left: Vec<f32>,
    #[case] right: Vec<f32>,
) {
    let scalar = kernels::euclidean_distance_scalar(&left, &right);
    let wrapped = euclidean_distance(RowSlice::new(&left), RowSlice::new(&right)).get();

    assert!(scalar.is_nan());
    assert!(wrapped.is_nan());
}

#[rstest]
#[case(
    vec![PointPair::new(0, 1)],
    vec![]
)]
#[case(
    vec![PointPair::new(0, 1)],
    vec![0.0, 1.0]
)]
fn batch_pairs_reject_mismatched_output_lengths(
    #[case] pairs: Vec<PointPair>,
    #[case] mut out: Vec<f32>,
) {
    let matrix = RowMajorMatrix::new(
        MatrixValues::new(&[1.0, 2.0, 3.0, 4.0]),
        RowCount::new(2),
        Dimension::new(2),
    );
    let mut out_buffer = DistanceBuffer::new(&mut out);
    let err = euclidean_distance_batch_pairs(matrix, &pairs, &mut out_buffer)
        .expect_err("mismatched outputs must fail");
    assert!(matches!(err, DataSourceError::OutputLengthMismatch { .. }));
}

#[expect(
    clippy::indexing_slicing,
    reason = "the test directly asserts the three fixed outputs requested by its three-pair fixture"
)]
#[rstest]
fn batch_pairs_compute_distances(#[from(matrix_3x2)] matrix_3x2: RowMajorMatrix<'static>) {
    let pairs = vec![
        PointPair::new(0, 1),
        PointPair::new(0, 2),
        PointPair::new(2, 1),
    ];
    let mut out = vec![0.0_f32; pairs.len()];
    let mut out_buffer = DistanceBuffer::new(&mut out);

    euclidean_distance_batch_pairs(matrix_3x2, &pairs, &mut out_buffer)
        .expect("batch computation must succeed");

    assert_close!(Distance::new(out[0]), Distance::new(5.0_f32));
    assert_close!(Distance::new(out[1]), Distance::new((2.0_f32).sqrt()));
    assert_close!(Distance::new(out[2]), Distance::new((29.0_f32).sqrt()));
}

/// A shared-right batch computes each left candidate against the common right.
///
/// These pairs share their right endpoint, which is the second shape
/// `shared_query_candidates` recognises. On a non-scalar backend the batch
/// takes the packed query path, so the test also asserts that the packed path
/// is selected whenever one is available.
#[expect(
    clippy::indexing_slicing,
    reason = "the test directly asserts the two fixed outputs of its two-pair fixture"
)]
#[rstest]
fn batch_pairs_compute_shared_right_distances(
    #[from(matrix_3x2)] matrix_3x2: RowMajorMatrix<'static>,
) {
    let pairs = vec![PointPair::new(0, 2), PointPair::new(1, 2)];
    let mut out = vec![0.0_f32; pairs.len()];
    let mut out_buffer = DistanceBuffer::new(&mut out);

    euclidean_distance_batch_pairs(matrix_3x2, &pairs, &mut out_buffer)
        .expect("shared-right batch must succeed");

    assert_close!(Distance::new(out[0]), Distance::new((2.0_f32).sqrt()));
    assert_close!(Distance::new(out[1]), Distance::new((29.0_f32).sqrt()));

    if dispatch::euclidean_backend() != dispatch::EuclideanBackend::Scalar {
        assert!(
            should_pack_query_points(matrix_3x2.dimension().get(), pairs.len()),
            "a non-scalar backend must pack a shared-right batch",
        );
    }
}

#[rstest]
#[case(vec![f32::NAN, 0.0], vec![0.0, 0.0])]
#[case(vec![f32::INFINITY, 0.0], vec![0.0, 0.0])]
#[case(vec![f32::NEG_INFINITY, 0.0], vec![0.0, 0.0])]
#[case(vec![0.0, 0.0], vec![f32::NAN, 0.0])]
#[case(vec![0.0, 0.0], vec![f32::INFINITY, 0.0])]
#[case(vec![0.0, 0.0], vec![f32::NEG_INFINITY, 0.0])]
fn query_points_kernel_canonicalizes_non_finite_results_to_nan(
    #[case] query: Vec<f32>,
    #[case] point: Vec<f32>,
) {
    let mut values = query.clone();
    values.extend_from_slice(&point);
    let matrix = RowMajorMatrix::new(
        MatrixValues::new(&values),
        RowCount::new(2),
        Dimension::new(query.len()),
    );
    let query_row = matrix
        .row(RowIndex::new(0))
        .expect("query row must be in bounds");
    let points = DensePointView::from_row_indices(matrix, &[RowIndex::new(1)])
        .expect("point view must build");
    let mut scalar = vec![0.0_f32; 1];
    let mut actual = vec![0.0_f32; 1];

    kernels::euclidean_distance_query_points_scalar(query_row.as_slice(), &points, &mut scalar);
    kernels::euclidean_distance_query_points(query_row.as_slice(), &points, &mut actual);

    assert!(scalar.first().is_some_and(|value| value.is_nan()));
    assert!(actual.first().is_some_and(|value| value.is_nan()));
}

/// A failing pair reports the first bad endpoint and leaves `out` untouched.
///
/// The second case places the bad pair first inside a shared-query batch, so
/// it also pins validation order: packing candidates must not reorder the
/// report.
#[rstest]
#[case(
    vec![PointPair::new(0, 1), PointPair::new(0, 9)],
    DataSourceError::OutOfBounds { index: 9 },
)]
#[case(
    vec![PointPair::new(99, 1), PointPair::new(0, 1)],
    DataSourceError::OutOfBounds { index: 99 },
)]
fn batch_pairs_leave_output_unmodified_on_error(
    #[from(matrix_3x2)] matrix_3x2: RowMajorMatrix<'static>,
    #[case] pairs: Vec<PointPair>,
    #[case] expected: DataSourceError,
) {
    let mut out = vec![10.0_f32; pairs.len()];
    let original = out.clone();
    let mut out_buffer = DistanceBuffer::new(&mut out);

    let err = euclidean_distance_batch_pairs(matrix_3x2, &pairs, &mut out_buffer)
        .expect_err("out-of-bounds pair must fail");

    assert_eq!(err, expected);
    assert_eq!(out, original);
}

#[expect(
    clippy::indexing_slicing,
    reason = "the test directly asserts the two fixed outputs of its two-point fixture"
)]
#[rstest]
fn query_points_kernel_matches_scalar_reference(
    #[from(matrix_3x2)] matrix_3x2: RowMajorMatrix<'static>,
) {
    let query = matrix_3x2
        .row(RowIndex::new(0))
        .expect("query row must be in bounds");
    let points =
        DensePointView::from_row_indices(matrix_3x2, &[RowIndex::new(1), RowIndex::new(2)])
            .expect("point view must build");
    let mut out = vec![0.0_f32; 2];

    kernels::euclidean_distance_query_points(query.as_slice(), &points, &mut out);

    assert_close!(Distance::new(out[0]), Distance::new(5.0_f32));
    assert_close!(Distance::new(out[1]), Distance::new((2.0_f32).sqrt()));
}

/// A partial final block writes only the lanes that remain in `out`.
///
/// The NEON kernel steps by four, so a batch whose point count is not a
/// multiple of four ends with a partial block. Each lane holds a squared
/// distance, so its written value is the lane's square root.
#[rstest]
#[case(1, 0, [4.0, 9.0, 16.0, 25.0], vec![2.0])]
#[case(2, 0, [4.0, 9.0, 16.0, 25.0], vec![2.0, 3.0])]
#[case(3, 0, [4.0, 9.0, 16.0, 25.0], vec![2.0, 3.0, 4.0])]
#[case(4, 0, [4.0, 9.0, 16.0, 25.0], vec![2.0, 3.0, 4.0, 5.0])]
#[case(5, 4, [4.0, 9.0, 16.0, 25.0], vec![0.0, 0.0, 0.0, 0.0, 2.0])]
#[case(6, 4, [4.0, 9.0, 16.0, 25.0], vec![0.0, 0.0, 0.0, 0.0, 2.0, 3.0])]
#[case(
    7,
    4,
    [4.0, 9.0, 16.0, 25.0],
    vec![0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 4.0]
)]
fn partial_final_blocks_write_only_in_bounds_lanes(
    #[case] point_count: usize,
    #[case] offset: usize,
    #[case] lane: [f32; 4],
    #[case] expected: Vec<f32>,
) {
    let mut out = vec![0.0_f32; point_count];

    kernels::write_lane_outputs(&mut out, offset, &lane);

    for (actual, wanted) in out.iter().zip(expected.iter()) {
        assert_close!(Distance::new(*actual), Distance::new(*wanted));
    }
}
