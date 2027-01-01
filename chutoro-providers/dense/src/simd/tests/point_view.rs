//! Tests for dense SIMD point packing and tail padding.

use super::*;
use proptest::prelude::*;

/// View `values` as a row-major matrix with the given shape.
const fn row_major(values: &[f32], rows: usize, dimension: usize) -> RowMajorMatrix<'_> {
    RowMajorMatrix::new(
        MatrixValues::new(values),
        RowCount::new(rows),
        Dimension::new(dimension),
    )
}

/// Pack the first `point_count` rows of `matrix`.
fn leading_rows(matrix: RowMajorMatrix<'_>, point_count: usize) -> DensePointView<'_> {
    let indices: Vec<RowIndex> = (0..point_count).map(RowIndex::new).collect();
    DensePointView::from_row_indices(matrix, &indices).expect("point view must build")
}

/// Read one packed coordinate, padding lanes included, from its blocks.
fn coordinate_values(view: &DensePointView<'_>, dimension_index: usize) -> Vec<f32> {
    view.coordinate_blocks(dimension_index)
        .iter()
        .flat_map(|block| block.values().iter().copied())
        .collect()
}

#[rstest]
#[case(vec![RowIndex::new(0), RowIndex::new(2)], vec![vec![1.0, 2.0], vec![2.0, 1.0]])]
#[case(
    vec![RowIndex::new(1), RowIndex::new(0), RowIndex::new(2)],
    vec![vec![4.0, 1.0, 2.0], vec![6.0, 2.0, 1.0]],
)]
fn dense_point_view_packs_structure_of_arrays(
    #[from(matrix_3x2)] matrix_3x2: RowMajorMatrix<'static>,
    #[case] indices: Vec<RowIndex>,
    #[case] expected_blocks: Vec<Vec<f32>>,
) {
    let view =
        DensePointView::from_row_indices(matrix_3x2, &indices).expect("point view must build");
    assert_eq!(view.point_count(), indices.len());
    assert_eq!(view.padded_point_count(), MAX_SIMD_LANES);
    assert!(view.is_aligned_to(SIMD_ALIGNMENT_BYTES));

    for (dimension_index, expected_prefix) in expected_blocks.into_iter().enumerate() {
        let block = coordinate_values(&view, dimension_index);
        let prefix = block
            .get(..expected_prefix.len())
            .expect("expected block prefix must fit the packed block");
        assert_eq!(prefix, expected_prefix.as_slice());
        let tail = block
            .get(expected_prefix.len()..)
            .expect("expected block tail must start within the packed block");
        assert!(tail.iter().all(|value| *value == 0.0));
    }
}

/// Packing has a loop for each of one to eight blocks per coordinate, and one
/// for any larger count. The cases reach them all, with full and partial last
/// blocks. Every value is distinct, so a misplaced one changes the result.
#[rstest]
fn every_block_count_packs_the_selected_values(
    #[values(
        1, 16, 17, 32, 33, 48, 49, 64, 65, 80, 81, 96, 97, 112, 113, 128, 129, 160
    )]
    point_count: usize,
    #[values(1, 3)] dimension: usize,
) {
    let values: Vec<f32> = (1_u16..)
        .map(f32::from)
        .take(point_count * dimension)
        .collect();
    let matrix = row_major(&values, point_count, dimension);
    let reversed: Vec<RowIndex> = (0..point_count).rev().map(RowIndex::new).collect();
    let view = DensePointView::from_row_indices(matrix, &reversed).expect("point view must build");

    for coordinate in 0..dimension {
        let mut expected: Vec<f32> = values
            .chunks_exact(dimension)
            .rev()
            .filter_map(|row| row.get(coordinate).copied())
            .collect();
        expected.resize(point_count.next_multiple_of(MAX_SIMD_LANES), 0.0);
        assert_eq!(coordinate_values(&view, coordinate), expected);
    }
}

#[rstest]
#[case(0, 0)]
#[case(1, MAX_SIMD_LANES)]
#[case(15, MAX_SIMD_LANES)]
#[case(16, MAX_SIMD_LANES)]
#[case(17, MAX_SIMD_LANES * 2)]
fn dense_point_view_pads_point_count_to_lane_boundary(
    #[case] point_count: usize,
    #[case] expected_padded_count: usize,
) {
    let values = vec![1.0_f32; 17];
    let matrix = row_major(&values, 17, 1);
    let view = leading_rows(matrix, point_count);

    assert_eq!(view.padded_point_count(), expected_padded_count);
}

/// The matrix holds no values, so reaching row access would return
/// `OutOfBounds` and a missing layout check could not pass this test.
#[rstest]
#[case::scalar_count(usize::MAX)]
#[case::allocation_size(usize::MAX.div_euclid(MAX_SIMD_LANES))]
fn dense_point_view_rejects_an_unrepresentable_layout(#[case] dimension: usize) {
    let matrix = row_major(&[], 0, dimension);

    let error = DensePointView::from_row_indices(matrix, &[RowIndex::new(0)]).err();

    assert_eq!(error, Some(DataSourceError::BatchTooLarge));
}

#[rstest]
#[case(0, 4, 4, 0)]
#[case(1, 0, 4, 1)]
#[case(4, 0, 4, 4)]
#[case(5, 4, 4, 1)]
#[case(15, 8, 8, 7)]
#[case(16, 8, 8, 8)]
#[case(17, 16, 16, 1)]
#[case(17, 20, 16, 0)]
#[case(17, 32, 16, 0)]
fn lane_output_count_limits_writes_to_logical_points(
    #[case] point_count: usize,
    #[case] offset: usize,
    #[case] lanes: usize,
    #[case] expected: usize,
) {
    assert_eq!(lane_output_count(point_count, offset, lanes), expected);
}

proptest! {
    #![proptest_config(super::parity::proptest_config(256))]

    #[test]
    fn lane_output_count_matches_saturating_tail_formula(
        point_count in any::<usize>(),
        offset in any::<usize>(),
        lanes in any::<usize>(),
    ) {
        let expected = point_count.saturating_sub(offset).min(lanes);

        prop_assert_eq!(lane_output_count(point_count, offset, lanes), expected);
    }
}

#[rstest]
#[case(15)]
#[case(17)]
fn dense_point_view_zero_fills_unused_lanes(#[case] point_count: usize) {
    let values: Vec<f32> = (0_u8..17)
        .map(|value| f32::from(value.saturating_add(1)))
        .collect();
    let matrix = row_major(&values, 17, 1);
    let view = leading_rows(matrix, point_count);
    let block = coordinate_values(&view, 0);

    let unused_lanes = block
        .get(point_count..view.padded_point_count())
        .expect("unused lanes must remain within the padded packed block");
    assert!(unused_lanes.iter().all(|value| *value == 0.0));
}

#[rstest]
#[case(0, true)]
#[case(1, true)]
#[case(2, false)]
fn dense_point_view_reports_scalar_fallback_preference(
    #[case] point_count: usize,
    #[case] expected: bool,
) {
    const VALUES: [f32; 6] = [1.0, 2.0, 4.0, 6.0, 2.0, 1.0];
    let matrix = row_major(&VALUES, 3, 2);
    let view = leading_rows(matrix, point_count);
    assert_eq!(view.prefers_scalar_fallback(), expected);
}

#[rstest]
#[case(usize::MAX, 1, None)]
#[case(16, usize::MAX, None)]
#[case(16, usize::MAX >> 4, None)]
#[case(0, 2, Some((0, 0)))]
#[case(17, 2, Some((32, 64)))]
fn packing_checks_rounding_product_and_allocation(
    #[case] points: usize,
    #[case] dimensions: usize,
    #[case] expected: Option<(usize, usize)>,
) {
    assert_eq!(
        super::super::point_view::packed_layout(points, dimensions),
        expected
    );
}
