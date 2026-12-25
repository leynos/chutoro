//! Aligned Structure of Arrays packing for dense point batches.
//!
//! `DensePointView<'a>` repacks selected row-major points into a
//! dimension-major, lane-padded layout so batch kernels can read contiguous
//! coordinate blocks. The packed storage is 64-byte aligned and zero-padded to
//! a 16-lane multiple so both AVX2 and AVX-512 paths can safely read full
//! lanes.

use chutoro_core::DataSourceError;

use super::{Dimension, MAX_SIMD_LANES, RowIndex, RowMajorMatrix};

/// One 64-byte-aligned SIMD block.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub(super) struct AlignedBlock([f32; MAX_SIMD_LANES]);

impl AlignedBlock {
    /// Borrow the block's lanes.
    #[inline]
    pub(super) const fn values(&self) -> &[f32; MAX_SIMD_LANES] {
        &self.0
    }
}

/// Owns lane-aligned blocks for a packed Structure-of-Arrays view.
#[derive(Debug)]
struct PackedSoaStorage {
    /// Consecutive aligned storage blocks.
    blocks: Vec<AlignedBlock>,
}

impl PackedSoaStorage {
    /// Allocate zero-filled storage for the requested scalar value count.
    fn zeroed(len: usize) -> Self {
        let blocks = len.div_ceil(MAX_SIMD_LANES);
        Self {
            blocks: vec![AlignedBlock([0.0; MAX_SIMD_LANES]); blocks],
        }
    }

    /// Return the consecutive blocks holding one coordinate of every point.
    #[cfg(any(
        test,
        kani,
        all(
            feature = "simd_avx2",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_avx512",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_neon",
            any(target_arch = "arm", target_arch = "aarch64")
        ),
        all(feature = "nightly_portable_simd", nightly),
    ))]
    #[expect(
        clippy::indexing_slicing,
        reason = "packed storage is allocated for every dimension and padded point before block access"
    )]
    fn coordinate(&self, dimension_index: usize, padded_point_count: usize) -> &[AlignedBlock] {
        let blocks = padded_point_count.div_euclid(MAX_SIMD_LANES);
        let start = dimension_index * blocks;
        &self.blocks[start..start + blocks]
    }
}

/// Copy the selected rows into coordinates that each span `N` blocks.
#[expect(
    clippy::indexing_slicing,
    reason = "each coordinate holds one block for every group of rows, and a group fits a block"
)]
fn pack_rows<const N: usize>(
    coordinates: &mut [[AlignedBlock; N]],
    matrix: RowMajorMatrix<'_>,
    point_indices: &[RowIndex],
) -> Result<(), DataSourceError> {
    for (block, group) in point_indices.chunks(MAX_SIMD_LANES).enumerate() {
        for (lane, index) in group.iter().copied().enumerate() {
            let row = matrix.row(index)?;
            for (coordinate, value) in coordinates.iter_mut().zip(row.as_slice()) {
                coordinate[block].0[lane] = *value;
            }
        }
    }
    Ok(())
}

/// Copy the selected rows when a coordinate spans any number of blocks.
///
/// This does the same work as [`pack_rows`]. It steps from one coordinate to
/// the next by `blocks_per_coordinate`, which is slower for short coordinates.
#[expect(
    clippy::indexing_slicing,
    reason = "storage holds `blocks_per_coordinate` blocks for every value of a validated row"
)]
fn pack_rows_by_stride(
    blocks: &mut [AlignedBlock],
    blocks_per_coordinate: usize,
    matrix: RowMajorMatrix<'_>,
    point_indices: &[RowIndex],
) -> Result<(), DataSourceError> {
    for (first_block, group) in point_indices.chunks(MAX_SIMD_LANES).enumerate() {
        for (lane, index) in group.iter().copied().enumerate() {
            let mut block = first_block;
            for value in matrix.row(index)?.as_slice() {
                blocks[block].0[lane] = *value;
                block += blocks_per_coordinate;
            }
        }
    }
    Ok(())
}

/// Aligned Structure of Arrays packing for a selected dense point batch.
#[derive(Debug)]
pub(crate) struct DensePointView<'a> {
    /// Aligned Structure-of-Arrays storage for selected points.
    storage: PackedSoaStorage,
    /// Number of original points represented by the view.
    point_count: usize,
    /// Lane-padded number of points in every coordinate block.
    padded_point_count: usize,
    /// Number of coordinates in every packed point.
    dimension: Dimension,
    /// Binds the view lifetime to the source matrix values.
    _marker: std::marker::PhantomData<&'a [f32]>,
}

impl<'a> DensePointView<'a> {
    /// Packs the selected row indices into an aligned `SoA` layout.
    pub(crate) fn from_row_indices(
        matrix: RowMajorMatrix<'a>,
        point_indices: &[RowIndex],
    ) -> Result<Self, DataSourceError> {
        let point_count = point_indices.len();
        let dimension = matrix.dimension();
        let (padded_point_count, total_values) =
            packed_layout(point_count, dimension.get()).ok_or(DataSourceError::BatchTooLarge)?;
        let mut storage = PackedSoaStorage::zeroed(total_values);
        let blocks_per_coordinate = padded_point_count.div_euclid(MAX_SIMD_LANES);

        // A block count known at compile time makes the per-row loop faster.
        // These arms cover batches of up to 128 points.
        let blocks = &mut storage.blocks;
        match blocks_per_coordinate {
            1 => pack_rows(blocks.as_chunks_mut::<1>().0, matrix, point_indices)?,
            2 => pack_rows(blocks.as_chunks_mut::<2>().0, matrix, point_indices)?,
            3 => pack_rows(blocks.as_chunks_mut::<3>().0, matrix, point_indices)?,
            4 => pack_rows(blocks.as_chunks_mut::<4>().0, matrix, point_indices)?,
            5 => pack_rows(blocks.as_chunks_mut::<5>().0, matrix, point_indices)?,
            6 => pack_rows(blocks.as_chunks_mut::<6>().0, matrix, point_indices)?,
            7 => pack_rows(blocks.as_chunks_mut::<7>().0, matrix, point_indices)?,
            8 => pack_rows(blocks.as_chunks_mut::<8>().0, matrix, point_indices)?,
            count => pack_rows_by_stride(blocks, count, matrix, point_indices)?,
        }

        Ok(Self {
            storage,
            point_count,
            padded_point_count,
            dimension,
            _marker: std::marker::PhantomData,
        })
    }

    /// Returns the number of logical points in the packed view.
    #[must_use]
    pub(crate) const fn point_count(&self) -> usize {
        self.point_count
    }

    /// Returns the zero-padded point count used for packed coordinate blocks.
    #[cfg(any(
        test,
        kani,
        all(
            feature = "simd_avx2",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_avx512",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_neon",
            any(target_arch = "arm", target_arch = "aarch64")
        ),
    ))]
    #[must_use]
    pub(crate) const fn padded_point_count(&self) -> usize {
        self.padded_point_count
    }

    /// Returns the number of scalar dimensions in each logical point.
    #[must_use]
    pub(crate) const fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Returns whether scalar fallback should be preferred for this view.
    #[must_use]
    pub(crate) const fn prefers_scalar_fallback(&self) -> bool {
        self.point_count <= 1 || self.dimension.get() == 0
    }

    /// Returns the aligned blocks holding one coordinate across all points.
    ///
    /// Block `b` holds points `16 * b .. 16 * (b + 1)`; lanes past the point
    /// count are zero.
    #[cfg(any(
        test,
        kani,
        all(
            feature = "simd_avx2",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_avx512",
            any(target_arch = "x86", target_arch = "x86_64")
        ),
        all(
            feature = "simd_neon",
            any(target_arch = "arm", target_arch = "aarch64")
        ),
        all(feature = "nightly_portable_simd", nightly),
    ))]
    #[must_use]
    pub(super) fn coordinate_blocks(&self, dimension_index: usize) -> &[AlignedBlock] {
        debug_assert!(
            dimension_index < self.dimension.get(),
            "coordinate block index must be within the packed dimension"
        );
        self.storage
            .coordinate(dimension_index, self.padded_point_count)
    }

    /// Returns every coordinate of one 16-point block, in dimension order.
    ///
    /// Block 1 of a 17-point view, for example, holds point 16 in lane zero.
    pub(super) fn point_blocks(&self, block_index: usize) -> impl Iterator<Item = &AlignedBlock> {
        let blocks_per_coordinate = self.padded_point_count.div_euclid(MAX_SIMD_LANES);
        self.storage
            .blocks
            .iter()
            .skip(block_index)
            .step_by(blocks_per_coordinate.max(1))
    }

    /// Returns every packed block, so proofs can compare coordinate offsets
    /// with the length of the allocation.
    #[cfg(kani)]
    pub(super) fn packed_blocks(&self) -> &[AlignedBlock] {
        &self.storage.blocks
    }

    /// Returns whether the packed storage base pointer satisfies `alignment`.
    #[must_use]
    pub(crate) fn is_aligned_to(&self, alignment: usize) -> bool {
        self.storage
            .blocks
            .as_ptr()
            .cast::<f32>()
            .align_offset(alignment)
            == 0
    }

    /// Removes the phantom source lifetime from a view that owns its storage.
    ///
    /// `DensePointView` copies every selected coordinate into its own aligned
    /// blocks, so the lifetime parameter records provenance without lending the
    /// view any borrowed memory. Benchmark fixtures build a view from a matrix
    /// and then keep it beyond that matrix's scope; detaching states what the
    /// representation already guarantees.
    ///
    /// # Examples
    /// ```ignore
    /// let owned = view.detach();
    /// assert_eq!(owned.point_count(), view.point_count());
    /// ```
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn detach(self) -> DensePointView<'static> {
        DensePointView {
            storage: self.storage,
            point_count: self.point_count,
            padded_point_count: self.padded_point_count,
            dimension: self.dimension,
            _marker: std::marker::PhantomData,
        }
    }
}

/// Check the stride and scalar capacity before allocating.
/// For example, 17 points in two dimensions need a stride of 32 and 64 values.
pub(super) fn packed_layout(points: usize, dimensions: usize) -> Option<(usize, usize)> {
    let stride = points.checked_next_multiple_of(MAX_SIMD_LANES)?;
    let len = stride.checked_mul(dimensions)?;
    std::alloc::Layout::array::<AlignedBlock>(len.div_ceil(MAX_SIMD_LANES)).ok()?;
    Some((stride, len))
}

const _: () = {
    assert!(size_of::<AlignedBlock>() == MAX_SIMD_LANES * size_of::<f32>());
    assert!(align_of::<AlignedBlock>() == 64);
};
