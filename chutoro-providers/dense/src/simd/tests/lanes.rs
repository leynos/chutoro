//! Tests for the lane-block wrappers that native kernels load through.
//!
//! The wrappers in `simd::lanes` give native loads complete, register-sized
//! blocks of scalars. These tests check that a block never crosses the end of a
//! slice or the edge of one coordinate, and that a register-sized type reports
//! the right scalar count. They also check that invalidated outputs can never be
//! read as distances.

use rstest::rstest;

use super::super::kernels::invalidate_outputs;
use super::super::lanes::{lane_blocks, lanes_of};
use super::super::point_view::AlignedBlock;
use super::super::{DensePointView, Dimension, MatrixValues, RowCount, RowIndex, RowMajorMatrix};

#[rstest]
#[case(0, 0)]
#[case(7, 0)]
#[case(8, 1)]
#[case(17, 2)]
fn lane_blocks_yield_only_complete_blocks(#[case] len: usize, #[case] expected: usize) {
    let values = vec![1.0_f32; len];
    assert_eq!(lane_blocks::<8>(&values).len(), expected);
}

#[rstest]
#[case(0, Some(0))]
#[case(1, Some(8))]
#[case(3, Some(24))]
#[case(4, None)]
fn aligned_lane_block_stays_inside_one_coordinate(
    #[case] block_index: usize,
    #[case] first_point: Option<usize>,
) {
    let values: Vec<f32> = (0_u8..34).map(f32::from).collect();
    let matrix = RowMajorMatrix::new(
        MatrixValues::new(&values),
        RowCount::new(17),
        Dimension::new(2),
    );
    let indices: Vec<_> = (0..17).map(RowIndex::new).collect();
    let view = DensePointView::from_row_indices(matrix, &indices).expect("valid rows");

    let block = view.aligned_lane_block::<8>(1, block_index);

    let expected = first_point.map(|start| {
        view.coordinate_blocks(1)
            .iter()
            .flat_map(AlignedBlock::values)
            .skip(start)
            .take(8)
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    });
    assert_eq!(
        block.map(|lanes| lanes.as_array().map(f32::to_bits).to_vec()),
        expected
    );
}

#[rstest]
fn lanes_of_counts_scalars_in_a_register_sized_type() {
    assert_eq!(lanes_of::<[u8; 32]>(), 8);
}

#[rstest]
fn invalidated_outputs_never_read_as_distances() {
    let mut out = [0.0_f32, 1.0, 2.0];
    invalidate_outputs(&mut out);
    assert!(out.iter().all(|value| value.is_nan()));
}
