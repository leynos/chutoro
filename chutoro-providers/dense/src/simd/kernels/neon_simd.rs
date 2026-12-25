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

use super::super::lanes::{lane_blocks, lanes_of};
use super::{DensePointView, finalize_distance, squared_l2_tail};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64 as arm_arch;
#[cfg(target_arch = "arm")]
use std::arch::arm as arm_arch;

/// Lanes in one NEON quadword register, taken from the register type.
const LANES: usize = lanes_of::<arm_arch::float32x4_t>();

/// Load one lane block; `vld1q_f32` needs no more than `f32` alignment.
#[inline]
#[target_feature(enable = "neon")]
fn load(block: &[f32; LANES]) -> arm_arch::float32x4_t {
    // SAFETY: `block` is valid for reads of exactly one register.
    unsafe { arm_arch::vld1q_f32(block.as_ptr()) }
}

/// Copy a register into a lane array.
#[inline]
#[target_feature(enable = "neon")]
fn store(vector: arm_arch::float32x4_t) -> [f32; LANES] {
    let mut lanes = [0.0_f32; LANES];
    // SAFETY: `lanes` is valid for writes of exactly one register.
    unsafe { arm_arch::vst1q_f32(lanes.as_mut_ptr(), vector) };
    lanes
}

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
    let left_blocks = lane_blocks::<LANES>(left);
    let mut acc = arm_arch::vdupq_n_f32(0.0);
    for (left_block, right_block) in left_blocks.iter().zip(lane_blocks(right)) {
        let delta = arm_arch::vsubq_f32(load(left_block), load(right_block));
        let squared = arm_arch::vmulq_f32(delta, delta);
        acc = arm_arch::vaddq_f32(acc, squared);
    }

    let mut total = store(acc).iter().sum::<f32>();
    total += squared_l2_tail(left, right, left_blocks.len() * LANES);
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
    for block_index in 0..points.padded_point_count().div_euclid(LANES) {
        let mut acc = arm_arch::vdupq_n_f32(0.0);
        for (dimension_index, query_value) in query.iter().copied().enumerate() {
            let query_lane = arm_arch::vdupq_n_f32(query_value);
            let Some(block) = points.aligned_lane_block(dimension_index, block_index) else {
                // Unreachable: every coordinate holds the whole stride.
                // Invalidating keeps a panic path out of the inner loop
                // and never leaves a zero that reads as a real distance.
                debug_assert!(false, "packed coordinate is shorter than the stride");
                super::invalidate_outputs(out);
                return;
            };
            let delta = arm_arch::vsubq_f32(query_lane, load(block.as_array()));
            acc = arm_arch::vaddq_f32(acc, arm_arch::vmulq_f32(delta, delta));
        }

        super::write_lane_outputs(out, block_index * LANES, &store(acc));
    }
}
