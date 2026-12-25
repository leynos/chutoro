//! Bounds wrappers for the vector-sized blocks that native kernels access.
//!
//! Every native load takes its pointer from a `[f32; N]` produced here, and
//! every native store fills a `[f32; N]`. Each kernel derives `N` from the
//! intrinsic's register type through [`lanes_of`], so a block cannot be
//! narrower than the register that reads it. The Kani storage harnesses call
//! these wrappers; the intrinsics themselves stay outside the proof.

use super::{DensePointView, MAX_SIMD_LANES, require_aligned_lane_width};

/// Count the `f32` lanes in the vector register type `V`.
///
/// For example, a 32-byte AVX2 register holds eight lanes.
pub(super) const fn lanes_of<V>() -> usize {
    size_of::<V>().div_euclid(size_of::<f32>())
}

/// Split a row into the complete `N`-lane blocks that unaligned loads read.
///
/// The scalar tail begins at `blocks.len() * N`. A 17-value row, for example,
/// yields two eight-lane blocks and leaves one value for the tail.
#[inline]
pub(super) fn lane_blocks<const N: usize>(values: &[f32]) -> &[[f32; N]] {
    values.as_chunks::<N>().0
}

/// A lane block that starts on an `N`-lane boundary of 64-byte-aligned storage.
///
/// Only [`DensePointView::aligned_lane_block`] constructs one, which is what
/// lets an aligned-load wrapper be safe.
#[derive(Clone, Copy)]
pub(super) struct AlignedLanes<'a, const N: usize>(&'a [f32; N]);

impl<'a, const N: usize> AlignedLanes<'a, N> {
    /// Borrow the block's values.
    #[inline]
    pub(super) const fn as_array(self) -> &'a [f32; N] {
        self.0
    }
}

impl DensePointView<'_> {
    /// Return block `block_index` of one packed coordinate, if it is complete.
    ///
    /// Block `b` covers points `b * N .. (b + 1) * N`. A 17-point view has a
    /// 32-point stride, so eight-lane blocks `0..4` exist and block 4 does not.
    ///
    /// The block is aligned to `N * size_of::<f32>()` bytes: storage is
    /// 64-byte aligned, the stride is a multiple of `MAX_SIMD_LANES`, and
    /// [`require_aligned_lane_width`] accepts only an `N` that divides it.
    #[inline]
    pub(super) fn aligned_lane_block<const N: usize>(
        &self,
        dimension_index: usize,
        block_index: usize,
    ) -> Option<AlignedLanes<'_, N>> {
        require_aligned_lane_width::<N>();
        // `N` divides the storage block width, so no lane block straddles two.
        let per_storage_block = MAX_SIMD_LANES.div_euclid(N);
        let storage_block = self
            .coordinate_blocks(dimension_index)
            .get(block_index.div_euclid(per_storage_block))?;
        lane_blocks::<N>(storage_block.values())
            .get(block_index.rem_euclid(per_storage_block))
            .map(AlignedLanes)
    }
}
