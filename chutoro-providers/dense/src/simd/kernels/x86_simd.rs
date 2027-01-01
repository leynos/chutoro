//! x86 and `x86_64` AVX2 and AVX-512 Euclidean kernels.
//!
//! Lane loads and stores are written out per register width, because they hold
//! this file's only unsafe Rust. The macros in this module generate the
//! pairwise squared-L2 and query-to-points kernels for each enabled x86 SIMD
//! width. They are instantiated for the `simd_avx2` and `simd_avx512` features,
//! producing `squared_l2_avx2`, `euclidean_distance_avx2`,
//! `euclidean_distance_query_points_avx2` and their AVX-512 counterparts. Each
//! is a safe function carrying the matching `target_feature`, so its value
//! intrinsics and lane helpers need no unsafe block.
//!
//! The checked entry points in `kernels/mod.rs` call these kernels once the
//! runtime dispatch in `dispatch.rs` has established the feature. The kernels
//! read the packed `DensePointView` layout, use `squared_l2_tail` for
//! dimensions that do not fill a vector, and hand their lane results to
//! `write_lane_outputs` for bounds-checked finalization.

use super::super::lanes::{AlignedLanes, lane_blocks, lanes_of};
use super::{DensePointView, finalize_distance, squared_l2_tail};

#[cfg(target_arch = "x86")]
use std::arch::x86 as x86_arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as x86_arch;

#[cfg(all(
    feature = "simd_avx512",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod avx512_io {
    //! Moves complete lane arrays in and out of AVX-512 registers.
    //!
    //! Each function takes or returns an array sized by the register type, so
    //! its intrinsic cannot touch memory outside the array. Aligned loads
    //! accept only [`AlignedLanes`], which guarantees register alignment.

    use super::{AlignedLanes, lanes_of, x86_arch};

    /// Lanes in one register of this width.
    pub(super) const LANES: usize = lanes_of::<x86_arch::__m512>();

    /// Load a block of any alignment.
    #[inline]
    #[target_feature(enable = "avx512f")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic reads one register through a raw pointer taken from the block"
    )]
    pub(super) fn load(block: &[f32; LANES]) -> x86_arch::__m512 {
        // SAFETY: `block` is valid for reads of exactly one register, and
        // this load places no requirement on alignment.
        unsafe { x86_arch::_mm512_loadu_ps(block.as_ptr()) }
    }

    /// Load a register-aligned block of packed coordinates.
    #[inline]
    #[target_feature(enable = "avx512f")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic reads one register through a raw pointer taken from the block"
    )]
    pub(super) fn load_aligned(block: AlignedLanes<'_, LANES>) -> x86_arch::__m512 {
        // SAFETY: the block is valid for reads of exactly one register and
        // `AlignedLanes` guarantees register alignment.
        unsafe { x86_arch::_mm512_load_ps(block.as_array().as_ptr()) }
    }

    /// Copy a register into a lane array.
    #[inline]
    #[target_feature(enable = "avx512f")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic writes one register through a raw pointer to a local lane array"
    )]
    pub(super) fn store(vector: x86_arch::__m512) -> [f32; LANES] {
        let mut lanes = [0.0_f32; LANES];
        // SAFETY: `lanes` is valid for writes of exactly one register, and
        // this store places no requirement on alignment.
        unsafe { x86_arch::_mm512_storeu_ps(lanes.as_mut_ptr(), vector) };
        lanes
    }
}

#[cfg(all(
    feature = "simd_avx2",
    any(target_arch = "x86", target_arch = "x86_64")
))]
mod avx2_io {
    //! Moves complete lane arrays in and out of AVX2 registers.
    //!
    //! Each function takes or returns an array sized by the register type, so
    //! its intrinsic cannot touch memory outside the array. Aligned loads
    //! accept only [`AlignedLanes`], which guarantees register alignment.

    use super::{AlignedLanes, lanes_of, x86_arch};

    /// Lanes in one register of this width.
    pub(super) const LANES: usize = lanes_of::<x86_arch::__m256>();

    /// Load a block of any alignment.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic reads one register through a raw pointer taken from the block"
    )]
    pub(super) fn load(block: &[f32; LANES]) -> x86_arch::__m256 {
        // SAFETY: `block` is valid for reads of exactly one register, and
        // this load places no requirement on alignment.
        unsafe { x86_arch::_mm256_loadu_ps(block.as_ptr()) }
    }

    /// Load a register-aligned block of packed coordinates.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic reads one register through a raw pointer taken from the block"
    )]
    pub(super) fn load_aligned(block: AlignedLanes<'_, LANES>) -> x86_arch::__m256 {
        // SAFETY: the block is valid for reads of exactly one register and
        // `AlignedLanes` guarantees register alignment.
        unsafe { x86_arch::_mm256_load_ps(block.as_array().as_ptr()) }
    }

    /// Copy a register into a lane array.
    #[inline]
    #[target_feature(enable = "avx2")]
    #[expect(
        unsafe_code,
        reason = "the intrinsic writes one register through a raw pointer to a local lane array"
    )]
    pub(super) fn store(vector: x86_arch::__m256) -> [f32; LANES] {
        let mut lanes = [0.0_f32; LANES];
        // SAFETY: `lanes` is valid for writes of exactly one register, and
        // this store places no requirement on alignment.
        unsafe { x86_arch::_mm256_storeu_ps(lanes.as_mut_ptr(), vector) };
        lanes
    }
}

/// Implement an x86 SIMD squared-L2 accumulation kernel.
macro_rules! impl_squared_l2_x86_simd {
    (
        $fn_name:ident,
        cargo_feature = $cargo_feature:literal,
        target_feature = $target_feature:literal,
        io = $io:ident,
        zero = $zero:ident,
        sub = $sub:ident,
        mul = $mul:ident,
        add = $add:ident $(,)?
    ) => {
        #[cfg(all(feature = $cargo_feature, any(target_arch = "x86", target_arch = "x86_64")))]
        #[target_feature(enable = $target_feature)]
        #[expect(
            clippy::float_arithmetic,
            reason = "SIMD squared-L2 accumulation is the kernel's numerical operation"
        )]
        pub(super) fn $fn_name(left: &[f32], right: &[f32]) -> f32 {
            let left_blocks = lane_blocks::<{ $io::LANES }>(left);
            let mut acc = x86_arch::$zero();
            for (left_block, right_block) in left_blocks.iter().zip(lane_blocks(right)) {
                let delta = x86_arch::$sub($io::load(left_block), $io::load(right_block));
                let squared = x86_arch::$mul(delta, delta);
                acc = x86_arch::$add(acc, squared);
            }

            let mut total = $io::store(acc).iter().sum::<f32>();
            total += squared_l2_tail(left, right, left_blocks.len() * $io::LANES);
            total
        }
    };
}

/// Implement an x86 SIMD query-to-points Euclidean kernel.
macro_rules! impl_euclidean_distance_query_points_x86_simd {
    (
        $fn_name:ident,
        cargo_feature = $cargo_feature:literal,
        target_feature = $target_feature:literal,
        io = $io:ident,
        setzero = $setzero:ident,
        set1 = $set1:ident,
        sub = $sub:ident,
        mul = $mul:ident,
        add = $add:ident $(,)?
    ) => {
        #[cfg(all(feature = $cargo_feature, any(target_arch = "x86", target_arch = "x86_64")))]
        #[target_feature(enable = $target_feature)]
        pub(super) fn $fn_name(query: &[f32], points: &DensePointView<'_>, out: &mut [f32]) {
            for block_index in 0..points.padded_point_count().div_euclid($io::LANES) {
                let mut acc = x86_arch::$setzero();
                for (dimension_index, query_value) in query.iter().copied().enumerate() {
                    let query_lane = x86_arch::$set1(query_value);
                    let Some(block) = points.aligned_lane_block(dimension_index, block_index)
                    else {
                        // Unreachable: every coordinate holds the whole stride.
                        // Invalidating keeps a panic path out of the inner loop
                        // and never leaves a zero that reads as a real distance.
                        debug_assert!(false, "packed coordinate is shorter than the stride");
                        super::invalidate_outputs(out);
                        return;
                    };
                    let delta = x86_arch::$sub(query_lane, $io::load_aligned(block));
                    acc = x86_arch::$add(acc, x86_arch::$mul(delta, delta));
                }
                super::write_lane_outputs(out, block_index * $io::LANES, &$io::store(acc));
            }
        }
    };
}

/// Compute pairwise Euclidean distance with AVX-512 instructions.
#[cfg(all(
    feature = "simd_avx512",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[target_feature(enable = "avx512f")]
pub(super) fn euclidean_distance_avx512(left: &[f32], right: &[f32]) -> f32 {
    finalize_distance(squared_l2_avx512(left, right).sqrt())
}

impl_squared_l2_x86_simd!(
    squared_l2_avx512,
    cargo_feature = "simd_avx512",
    target_feature = "avx512f",
    io = avx512_io,
    zero = _mm512_setzero_ps,
    sub = _mm512_sub_ps,
    mul = _mm512_mul_ps,
    add = _mm512_add_ps,
);

impl_euclidean_distance_query_points_x86_simd!(
    euclidean_distance_query_points_avx512,
    cargo_feature = "simd_avx512",
    target_feature = "avx512f",
    io = avx512_io,
    setzero = _mm512_setzero_ps,
    set1 = _mm512_set1_ps,
    sub = _mm512_sub_ps,
    mul = _mm512_mul_ps,
    add = _mm512_add_ps,
);

/// Compute pairwise Euclidean distance with AVX2 instructions.
#[cfg(all(
    feature = "simd_avx2",
    any(target_arch = "x86", target_arch = "x86_64")
))]
#[target_feature(enable = "avx2")]
pub(super) fn euclidean_distance_avx2(left: &[f32], right: &[f32]) -> f32 {
    finalize_distance(squared_l2_avx2(left, right).sqrt())
}

impl_squared_l2_x86_simd!(
    squared_l2_avx2,
    cargo_feature = "simd_avx2",
    target_feature = "avx2",
    io = avx2_io,
    zero = _mm256_setzero_ps,
    sub = _mm256_sub_ps,
    mul = _mm256_mul_ps,
    add = _mm256_add_ps,
);

impl_euclidean_distance_query_points_x86_simd!(
    euclidean_distance_query_points_avx2,
    cargo_feature = "simd_avx2",
    target_feature = "avx2",
    io = avx2_io,
    setzero = _mm256_setzero_ps,
    set1 = _mm256_set1_ps,
    sub = _mm256_sub_ps,
    mul = _mm256_mul_ps,
    add = _mm256_add_ps,
);
