//! Internal SIMD and scalar squared-L2 kernels for Euclidean distance.
//!
//! # Note: Primitive Obsession suppression
//!
//! This module is excluded from the `CodeScene` Primitive Obsession rule
//! (see `.codescene/code-health-rules.json`). The kernel functions here
//! operate directly on `&[f32]` slices and `usize` offsets because SIMD
//! intrinsics require contiguous, unboxed memory and raw index arithmetic.
//! Introducing domain-type wrappers at this layer would add indirection on
//! every hot-path invocation, negating the benefit of SIMD acceleration.
//! Domain-typed wrappers (`RowSlice`, `RowIndex`, `Distance`, etc.) are
//! enforced at the public API boundary in `simd/mod.rs`; this private
//! module is intentionally exempted.

use std::sync::OnceLock;

#[cfg(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "simd_avx2", feature = "simd_avx512"),
    ),
    all(
        feature = "simd_neon",
        any(target_arch = "arm", target_arch = "aarch64"),
    ),
    test,
    kani,
))]
use super::lane_output_count;
use super::{DensePointView, MAX_SIMD_LANES, dispatch};

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(feature = "simd_avx2", feature = "simd_avx512")
))]
mod x86_simd;

#[cfg(all(
    feature = "simd_neon",
    any(target_arch = "arm", target_arch = "aarch64")
))]
mod neon_simd;

#[cfg(all(feature = "nightly_portable_simd", nightly))]
mod portable_simd;

#[cfg(test)]
mod test_entries;
#[cfg(test)]
pub(super) use test_entries::{pairwise_entry, query_points_entry};

/// Function-pointer shape for pairwise Euclidean kernels.
type EuclideanKernel = fn(&[f32], &[f32]) -> f32;
/// Function-pointer shape for query-to-packed-points Euclidean kernels.
type EuclideanQueryPointsKernel = fn(&[f32], &DensePointView<'_>, &mut [f32]);

/// Lazily selected pairwise Euclidean kernel.
pub(super) static EUCLIDEAN_KERNEL: OnceLock<EuclideanKernel> = OnceLock::new();
/// Lazily selected query-to-points Euclidean kernel.
static EUCLIDEAN_QUERY_POINTS_KERNEL: OnceLock<EuclideanQueryPointsKernel> = OnceLock::new();

/// Select a backend-specific expression from the active Euclidean backend.
macro_rules! select_backend_fn {
    (
        avx512 = $avx512:expr,
        avx2 = $avx2:expr,
        neon = $neon:expr,
        portable_simd = $portable_simd:expr,
        scalar = $scalar:expr $(,)?
    ) => {
        match dispatch::euclidean_backend() {
            #[cfg(all(
                feature = "simd_avx512",
                any(target_arch = "x86", target_arch = "x86_64")
            ))]
            dispatch::EuclideanBackend::Avx512 => $avx512,
            #[cfg(all(
                feature = "simd_avx2",
                any(target_arch = "x86", target_arch = "x86_64")
            ))]
            dispatch::EuclideanBackend::Avx2 => $avx2,
            #[cfg(all(
                feature = "simd_neon",
                any(target_arch = "arm", target_arch = "aarch64")
            ))]
            dispatch::EuclideanBackend::Neon => $neon,
            #[cfg(all(feature = "nightly_portable_simd", nightly))]
            dispatch::EuclideanBackend::PortableSimd => $portable_simd,
            _ => $scalar,
        }
    };
}

/// Select the pairwise Euclidean kernel for the active backend.
pub(super) fn select_euclidean_kernel() -> EuclideanKernel {
    select_backend_fn!(
        avx512 = euclidean_distance_avx512_entry,
        avx2 = euclidean_distance_avx2_entry,
        neon = euclidean_distance_neon_entry,
        portable_simd = euclidean_distance_portable_simd_entry,
        scalar = euclidean_distance_scalar,
    )
}

/// Compute a pairwise Euclidean distance with the scalar fallback kernel.
pub(super) fn euclidean_distance_scalar(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "distance rows must have matching dimensions",
    );
    finalize_distance(squared_l2_tail(left, right, 0).sqrt())
}

/// Invoke the AVX2 pairwise kernel after its runtime capability check.
#[cfg(all(
    feature = "simd_avx2",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_avx2_entry(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "distance rows must have matching dimensions",
    );
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { x86_simd::euclidean_distance_avx2(left, right) }
}

/// Invoke the AVX-512 pairwise kernel after its runtime capability check.
#[cfg(all(
    feature = "simd_avx512",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_avx512_entry(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "distance rows must have matching dimensions",
    );
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { x86_simd::euclidean_distance_avx512(left, right) }
}

/// Invoke the NEON pairwise kernel after validating equal row lengths.
///
/// Identical rows, for example, return a zero distance.
#[cfg(all(
    feature = "simd_neon",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_neon_entry(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "distance rows must have matching dimensions",
    );
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { neon_simd::euclidean_distance_neon(left, right) }
}

/// Invoke the nightly portable-SIMD pairwise kernel when compiled in.
/// Identical rows, for example, return a zero distance.
#[cfg(all(feature = "nightly_portable_simd", nightly))]
pub(super) fn euclidean_distance_portable_simd_entry(left: &[f32], right: &[f32]) -> f32 {
    portable_simd::euclidean_distance_portable_simd_entry(left, right)
}

/// Compute Euclidean distances from one query to packed points.
pub(super) fn euclidean_distance_query_points(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    assert_eq!(query.len(), points.dimension().get());
    assert_eq!(out.len(), points.point_count());
    let kernel = *EUCLIDEAN_QUERY_POINTS_KERNEL.get_or_init(select_euclidean_query_points_kernel);
    kernel(query, points, out);
}

/// Invoke the AVX2 query-to-points kernel after its runtime capability check.
#[cfg(all(
    feature = "simd_avx2",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_query_points_avx2_entry(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    debug_assert_eq!(query.len(), points.dimension().get());
    debug_assert_eq!(out.len(), points.point_count());
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { x86_simd::euclidean_distance_query_points_avx2(query, points, out) }
}

/// Invoke the AVX-512 query-to-points kernel after its runtime capability check.
#[cfg(all(
    feature = "simd_avx512",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_query_points_avx512_entry(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    debug_assert_eq!(query.len(), points.dimension().get());
    debug_assert_eq!(out.len(), points.point_count());
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { x86_simd::euclidean_distance_query_points_avx512(query, points, out) }
}

/// Invoke the NEON query-to-points kernel after its runtime capability check.
#[cfg(all(
    feature = "simd_neon",
    any(target_arch = "arm", target_arch = "aarch64")
))]
#[expect(
    unsafe_code,
    reason = "calling a target-feature kernel is sound only once the processor has the feature"
)]
fn euclidean_distance_query_points_neon_entry(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    debug_assert_eq!(query.len(), points.dimension().get());
    debug_assert_eq!(out.len(), points.point_count());
    // SAFETY: this function is private to this module. Its only callers are
    // the selector, which matches a backend established by run-time detection,
    // and the test resolver, which checks `enabled_backends()`.
    unsafe { neon_simd::euclidean_distance_query_points_neon(query, points, out) }
}

/// Compute query-to-points Euclidean distances with the scalar fallback.
#[expect(
    clippy::float_arithmetic,
    reason = "squared-L2 accumulation is the scalar reference kernel's numerical operation"
)]
pub(super) fn euclidean_distance_query_points_scalar(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    debug_assert_eq!(query.len(), points.dimension().get());
    debug_assert_eq!(out.len(), points.point_count());
    // Finishing 16 points at a time in a local array lets the compiler
    // vectorize the inner loop, because its length and storage are fixed.
    for (block_index, distances) in out.chunks_mut(MAX_SIMD_LANES).enumerate() {
        let mut totals = [0.0_f32; MAX_SIMD_LANES];
        for (query_value, block) in query.iter().zip(points.point_blocks(block_index)) {
            for (total, point_value) in totals.iter_mut().zip(block.values()) {
                let delta = query_value - point_value;
                *total += delta * delta;
            }
        }
        for (distance, total) in distances.iter_mut().zip(totals) {
            *distance = finalize_distance(total.sqrt());
        }
    }
}

/// Invoke the nightly portable-SIMD packed query kernel when compiled in.
/// A query matching one packed point, for example, writes zero for that point.
#[cfg(all(feature = "nightly_portable_simd", nightly))]
pub(super) fn euclidean_distance_query_points_portable_simd_entry(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    portable_simd::euclidean_distance_query_points_portable_simd_entry(query, points, out);
}

/// Select the query-to-points kernel for the active backend.
fn select_euclidean_query_points_kernel() -> EuclideanQueryPointsKernel {
    select_backend_fn!(
        avx512 = euclidean_distance_query_points_avx512_entry,
        avx2 = euclidean_distance_query_points_avx2_entry,
        neon = euclidean_distance_query_points_neon_entry,
        portable_simd = euclidean_distance_query_points_portable_simd_entry,
        scalar = euclidean_distance_query_points_scalar,
    )
}

/// Preserve finite distances and normalize non-finite values to `NaN`.
const fn finalize_distance(value: f32) -> f32 {
    if value.is_finite() { value } else { f32::NAN }
}

/// Write finalized distances for the complete lanes that fit in `out`.
///
/// `offset` is the first logical point of the current SIMD block, and the
/// copy stops at [`lane_output_count`] so a partial final block writes only
/// its in-bounds lanes. A block with no remaining logical points, for
/// example, writes nothing.
#[cfg(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "simd_avx2", feature = "simd_avx512"),
    ),
    all(
        feature = "simd_neon",
        any(target_arch = "arm", target_arch = "aarch64"),
    ),
    test,
    kani,
))]
pub(super) fn write_lane_outputs<const LANES: usize>(
    out: &mut [f32],
    offset: usize,
    lane: &[f32; LANES],
) {
    let remaining = lane_output_count(out.len(), offset, LANES);
    for (output, lane_value) in out.iter_mut().skip(offset).zip(lane).take(remaining) {
        *output = finalize_distance(lane_value.sqrt());
    }
}

/// Mark every output invalid when a kernel cannot complete its blocks.
///
/// Callers start from zeroed outputs, and zero reads as "identical points", so
/// an incomplete kernel writes the crate's invalid-distance value instead. Two
/// stale outputs `[0.0, 1.0]`, for example, both become `NaN`.
#[cfg(any(
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        any(feature = "simd_avx2", feature = "simd_avx512"),
    ),
    all(
        feature = "simd_neon",
        any(target_arch = "arm", target_arch = "aarch64"),
    ),
    test,
))]
#[cold]
pub(super) fn invalidate_outputs(out: &mut [f32]) {
    out.fill(f32::NAN);
}

/// Sum squared coordinate differences from the scalar tail offset.
#[expect(
    clippy::float_arithmetic,
    reason = "squared-L2 accumulation is the tail kernel's numerical operation"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "SIMD callers advance the tail offset only while it remains within both equal-length rows"
)]
fn squared_l2_tail(left: &[f32], right: &[f32], offset: usize) -> f32 {
    left[offset..]
        .iter()
        .zip(right[offset..].iter())
        .map(|(l, r)| {
            let delta = *l - *r;
            delta * delta
        })
        .sum::<f32>()
}
