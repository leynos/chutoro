//! Kani proof harnesses for packed storage construction and lane access.
//!
//! These harnesses drive the production constructor and the lane-block wrappers
//! through which every native kernel loads and stores. The intrinsics stay
//! outside the proof: each takes a `[f32; N]` whose `N` comes from its register
//! type, so proving the arrays in bounds covers the memory it touches.

use chutoro_core::DataSourceError;

use super::kernels::write_lane_outputs;
use super::lanes::lane_blocks;
use super::point_view::AlignedBlock;
use super::{
    DensePointView, Dimension, MAX_SIMD_LANES, MatrixValues, RowCount, RowIndex, RowMajorMatrix,
};

const ROWS: usize = 3;
const MAX_DIMENSIONS: usize = 3;
/// One point more than a storage block, so the stride spans two blocks.
const CROSSING_POINTS: usize = 17;
/// Two sixteen-lane blocks and one tail value.
const MAX_ROW_LEN: usize = 33;

fn symbolic_values<const LEN: usize>() -> [f32; LEN] {
    let bits: [u32; LEN] = kani::any();
    bits.map(f32::from_bits)
}

fn below(limit: usize) -> usize {
    let value = kani::any::<usize>();
    kani::assume(value < limit);
    value
}

fn matrix(values: &[f32], dimensions: usize) -> RowMajorMatrix<'_> {
    RowMajorMatrix::new(
        MatrixValues::new(values),
        RowCount::new(ROWS),
        Dimension::new(dimensions),
    )
}

/// Read the value at `offset` lanes from the start of `blocks`.
fn lane_value(blocks: &[AlignedBlock], offset: usize) -> f32 {
    blocks[offset.div_euclid(MAX_SIMD_LANES)].values()[offset.rem_euclid(MAX_SIMD_LANES)]
}

/// Pack `rows` and check the allocation, coordinate offsets and every value.
fn verify_packing<const DIMENSIONS: usize, const POINTS: usize>(
    rows: [usize; POINTS],
    stride: usize,
) {
    let buffer: [f32; ROWS * MAX_DIMENSIONS] = symbolic_values();
    let values = &buffer[..ROWS * DIMENSIONS];
    let indices = rows.map(RowIndex::new);
    let view = DensePointView::from_row_indices(matrix(values, DIMENSIONS), &indices)
        .expect("every selected row exists");
    assert_eq!(view.point_count(), POINTS);
    assert_eq!(view.padded_point_count(), stride);

    let packed = view.packed_blocks();
    assert_eq!(packed.len() * MAX_SIMD_LANES, DIMENSIONS * stride);

    let dimension = below(DIMENSIONS);
    let blocks = view.coordinate_blocks(dimension);
    assert_eq!(blocks.len() * MAX_SIMD_LANES, stride);
    assert_eq!(
        blocks.as_ptr(),
        packed
            .as_ptr()
            .wrapping_add(dimension * stride.div_euclid(MAX_SIMD_LANES))
    );

    let lane = below(stride);
    let expected = rows
        .get(lane)
        .map_or(0, |row| values[row * DIMENSIONS + dimension].to_bits());
    assert_eq!(lane_value(blocks, lane).to_bits(), expected);
}

/// Two symbolic rows cover both repeated and distinct selections.
fn verify_symbolic_selection<const DIMENSIONS: usize>() {
    let rows = [below(ROWS), below(ROWS)];
    kani::cover!(rows[0] == rows[1], "a repeated row is selected");
    kani::cover!(rows[0] != rows[1], "distinct rows are selected");
    verify_packing::<DIMENSIONS, 2>(rows, 16);
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_packed_view_one_dimension() {
    verify_symbolic_selection::<1>();
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_packed_view_two_dimensions() {
    verify_symbolic_selection::<2>();
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_packed_view_three_dimensions() {
    verify_symbolic_selection::<3>();
}

fn crossing_rows() -> [usize; CROSSING_POINTS] {
    std::array::from_fn(|point| point % ROWS)
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_packed_view_crosses_lane_boundary() {
    verify_packing::<MAX_DIMENSIONS, CROSSING_POINTS>(crossing_rows(), 32);
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_packed_view_rejects_invalid_rows() {
    let values: [f32; ROWS * 2] = symbolic_values();
    let invalid = kani::any::<usize>();
    kani::assume(invalid >= ROWS);
    let mut indices = [RowIndex::new(0); 2];
    indices[below(2)] = RowIndex::new(invalid);

    let result = DensePointView::from_row_indices(matrix(&values, 2), &indices);

    assert!(matches!(
        result,
        Err(DataSourceError::OutOfBounds { index }) if index == invalid
    ));
}

/// Check one register width's loads against any coordinate and block index.
fn verify_aligned_blocks<const N: usize>(view: &DensePointView<'_>) {
    let dimension = below(view.dimension().get());
    let block_index = kani::any::<usize>();
    let block = view.aligned_lane_block::<N>(dimension, block_index);
    // The kernels visit exactly these indices, so none takes the fallback.
    let visited = view.padded_point_count().div_euclid(N);
    assert_eq!(block.is_some(), block_index < visited);

    if let Some(block) = block {
        let values = *block.as_array();
        let start = block_index * N;
        let coordinate = view.coordinate_blocks(dimension);
        assert_eq!(
            block.as_array().as_ptr(),
            coordinate.as_ptr().cast::<f32>().wrapping_add(start)
        );
        // Storage is 64-byte aligned by type, so an offset from its base that
        // is a multiple of the register size keeps the load aligned.
        let offset = dimension * view.padded_point_count() + start;
        assert!(offset.is_multiple_of(N));
        let lane = below(N);
        assert_eq!(
            values[lane].to_bits(),
            lane_value(coordinate, start + lane).to_bits()
        );
    }
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_native_query_loads_stay_in_bounds() {
    // Distinct concrete values keep the solver on addresses; the packing
    // proofs above already cover arbitrary bits.
    let values: [f32; ROWS * MAX_DIMENSIONS] = std::array::from_fn(|index| index as f32);
    let indices = crossing_rows().map(RowIndex::new);
    let view = DensePointView::from_row_indices(matrix(&values, MAX_DIMENSIONS), &indices)
        .expect("every selected row exists");

    // NEON, AVX2 and AVX-512 register widths.
    verify_aligned_blocks::<4>(&view);
    verify_aligned_blocks::<8>(&view);
    verify_aligned_blocks::<16>(&view);
}

/// Check the blocks and tail boundary that one pairwise width reads.
fn verify_pairwise_blocks<const N: usize>(row: &[f32]) {
    let blocks = lane_blocks::<N>(row);
    let tail_start = blocks.len() * N;
    assert!(tail_start <= row.len());
    assert!(row.len() - tail_start < N);

    let index = kani::any::<usize>();
    if let Some(block) = blocks.get(index) {
        assert_eq!(block.as_ptr(), row.as_ptr().wrapping_add(index * N));
        let lane = below(N);
        assert_eq!(block[lane].to_bits(), row[index * N + lane].to_bits());
    }
}

#[kani::proof]
#[kani::unwind(35)]
fn verify_native_pairwise_loads_stay_in_bounds() {
    let buffer: [f32; MAX_ROW_LEN] = symbolic_values();
    let row = &buffer[..below(MAX_ROW_LEN + 1)];

    verify_pairwise_blocks::<4>(row);
    verify_pairwise_blocks::<8>(row);
    verify_pairwise_blocks::<16>(row);
}

/// Store every block of a crossing batch and check each output is written.
fn verify_output_blocks<const N: usize>() {
    let mut out = [-1.0_f32; CROSSING_POINTS];
    for block_index in 0..32_usize.div_euclid(N) {
        write_lane_outputs(&mut out, block_index * N, &[0.0_f32; N]);
    }
    assert_eq!(out[below(CROSSING_POINTS)].to_bits(), 0);
}

#[kani::proof]
#[kani::unwind(19)]
fn verify_native_lane_stores_cover_outputs() {
    verify_output_blocks::<4>();
    verify_output_blocks::<8>();
    verify_output_blocks::<16>();
}
