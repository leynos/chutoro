//! ARM NEON SIMD Euclidean kernels.
//!
//! This module implements the pairwise squared-L2 and query-to-points kernels
//! that the dense dispatcher selects for the NEON backend. It is compiled only
//! for `arm` or `aarch64` with the `simd_neon` feature: `aarch64` has Advanced
//! SIMD as baseline, while the 32-bit ARM build enables the `neon` target
//! feature on each kernel.
//!
//! The kernels read the packed layout owned by `DensePointView`; the entry
//! points validate matching lengths first, the scalar tail covers dimensions
//! that do not fill a four-lane block, and `write_lane_outputs` writes only the
//! in-bounds lanes of a partial final block. `finalize_distance` canonicalizes
//! non-finite squared distances to `NaN`.

use super::{DensePointView, finalize_distance, squared_l2_tail};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64 as arm_arch;
#[cfg(target_arch = "arm")]
use std::arch::arm as arm_arch;

/// Compute the Euclidean distance of two rows with ARM NEON instructions.
///
/// Identical rows, for example, produce a distance of zero.
#[target_feature(enable = "neon")]
pub(super) unsafe fn euclidean_distance_neon(left: &[f32], right: &[f32]) -> f32 {
    // Safety: callers select this entry point only when NEON is available, and
    // the safe public entry point validates matching slice lengths.
    finalize_distance(unsafe { squared_l2_neon(left, right) }.sqrt())
}

/// Sum squared differences for complete NEON blocks and their scalar tail.
///
/// For a 17-value row, for example, the final value uses the scalar tail.
#[target_feature(enable = "neon")]
#[expect(
    clippy::float_arithmetic,
    reason = "squared-L2 accumulation adds the scalar tail to the SIMD lane sum"
)]
unsafe fn squared_l2_neon(left: &[f32], right: &[f32]) -> f32 {
    let mut index = 0_usize;
    let mut acc = arm_arch::vdupq_n_f32(0.0);
    while index + 4 <= left.len() {
        // Safety: `index + 4 <= len` ensures in-bounds load.
        let left_chunk = unsafe { arm_arch::vld1q_f32(left.as_ptr().add(index)) };
        // Safety: `index + 4 <= len` ensures in-bounds load.
        let right_chunk = unsafe { arm_arch::vld1q_f32(right.as_ptr().add(index)) };
        let delta = arm_arch::vsubq_f32(left_chunk, right_chunk);
        let squared = arm_arch::vmulq_f32(delta, delta);
        acc = arm_arch::vaddq_f32(acc, squared);
        index += 4;
    }

    let mut lane_sum = [0.0_f32; 4];
    // Safety: `lane_sum` has exactly four `f32` values.
    unsafe { arm_arch::vst1q_f32(lane_sum.as_mut_ptr(), acc) };
    let mut total = lane_sum.iter().sum::<f32>();
    total += squared_l2_tail(left, right, index);
    total
}

/// Compute distances from a query to packed points with ARM NEON instructions.
///
/// A packed point equal to the query, for example, yields zero in `out`.
pub(super) fn euclidean_distance_query_points_neon_entry(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    debug_assert_eq!(query.len(), points.dimension().get());
    debug_assert_eq!(out.len(), points.point_count());
    // Safety: this entrypoint is selected only after runtime NEON detection on
    // `arm` or baseline availability on `aarch64`.
    unsafe { euclidean_distance_query_points_neon(query, points, out) }
}

/// Compute distances from a query to packed points in four-lane NEON blocks.
///
/// The caller must have validated the query dimension, the output length and
/// the padded lane bounds that this kernel loads.
#[target_feature(enable = "neon")]
unsafe fn euclidean_distance_query_points_neon(
    query: &[f32],
    points: &DensePointView<'_>,
    out: &mut [f32],
) {
    const WIDTH: usize = 4;
    const _: () = assert!(super::super::MAX_SIMD_LANES.is_multiple_of(WIDTH));
    let padded_count = points.padded_point_count();
    for offset in (0..padded_count).step_by(WIDTH) {
        let mut acc = arm_arch::vdupq_n_f32(0.0);
        for (dimension_index, query_value) in query.iter().copied().enumerate() {
            let query_lane = arm_arch::vdupq_n_f32(query_value);
            let values = points.coordinate_block(dimension_index);
            // Safety: `DensePointView` guarantees aligned blocks and
            // lane-multiple padding, so full-lane loads are in bounds.
            let point_lane = unsafe { arm_arch::vld1q_f32(values.as_ptr().add(offset)) };
            let delta = arm_arch::vsubq_f32(query_lane, point_lane);
            acc = arm_arch::vaddq_f32(acc, arm_arch::vmulq_f32(delta, delta));
        }

        let mut lane = [0.0_f32; WIDTH];
        // Safety: `lane` has exactly four `f32` values.
        unsafe { arm_arch::vst1q_f32(lane.as_mut_ptr(), acc) };
        super::write_lane_outputs(out, offset, &lane);
    }
}
