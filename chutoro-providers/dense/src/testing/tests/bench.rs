//! Unit and property tests for the benchmark-only dense fixtures.

#![expect(
    clippy::float_arithmetic,
    reason = "the fixture tests compare floating-point distances against a scalar loop"
)]

use proptest::prelude::*;
use proptest::strategy::Just;
use rstest::rstest;

use crate::testing::{FixtureError, PackedQueryBatch, provider_from_rows, selected_backend_name};

/// Absolute tolerance shared with the dense distance semantics.
const EPSILON: f32 = 1.0e-5;

#[test]
fn provider_from_rows_accepts_a_matching_shape() {
    let provider =
        provider_from_rows("bench", 2, 3, vec![0.0; 6]).expect("the shape is consistent");

    assert_eq!(provider.dimension(), 3);
    assert_eq!(provider.data().len(), 6);
}

#[test]
fn provider_from_rows_rejects_a_mismatched_value_count() {
    let error = provider_from_rows("bench", 2, 3, vec![0.0; 5])
        .expect_err("five values cannot fill two three-value rows");

    assert!(matches!(
        error,
        FixtureError::MatrixShape {
            rows: 2,
            dimension: 3,
            expected: 6,
            actual: 5,
        }
    ));
}

#[test]
fn packed_batch_rejects_bad_shapes_and_candidates() {
    let shape =
        PackedQueryBatch::new(&[0.0; 5], 2, 3, &[0]).expect_err("the source shape is inconsistent");
    assert!(matches!(shape, FixtureError::MatrixShape { .. }));

    let candidate = PackedQueryBatch::new(&[0.0; 6], 2, 3, &[2])
        .expect_err("candidate 2 is outside the two source rows");
    assert!(matches!(
        candidate,
        FixtureError::DataSource(chutoro_core::DataSourceError::OutOfBounds { index: 2 })
    ));
}

#[test]
fn packed_batch_reports_its_logical_shape() {
    let batch =
        PackedQueryBatch::new(&[0.0; 6], 2, 3, &[1]).expect("the shape and candidate are valid");

    assert_eq!(batch.point_count(), 1);
    assert_eq!(batch.dimension(), 3);
}

#[rstest]
#[case(&[3.0, 4.0, 5.0], 1, &[0.0, 0.0, 3.0, 4.0])]
#[case(&[3.0, 4.0], 2, &[0.0, 0.0, 3.0, 4.0])]
fn packed_batch_rejects_bad_score_buffers(
    #[case] query: &[f32],
    #[case] out_len: usize,
    #[case] values: &[f32],
) {
    let batch = PackedQueryBatch::new(values, 2, 2, &[1]).expect("the two-row matrix is valid");
    let mut out = vec![0.0_f32; out_len];

    let error = batch
        .score(query, &mut out)
        .expect_err("the query or output length is wrong");

    assert!(matches!(error, FixtureError::BufferShape { .. }));
}

#[test]
fn packed_batch_matches_a_known_scalar_matrix() {
    // Row 0 is the query, row 1 is (3, 4), and row 2 repeats the query.
    let values = [0.0, 0.0, 3.0, 4.0, 0.0, 0.0];
    let query = values.get(..2).expect("the query row exists");
    let batch = PackedQueryBatch::new(&values, 3, 2, &[1, 2]).expect("the batch shape is valid");
    let mut distances = vec![0.0_f32; batch.point_count()];
    batch
        .score(query, &mut distances)
        .expect("the query and output lengths match");

    assert_eq!(distances.len(), 2);
    let first = distances
        .first()
        .copied()
        .expect("the first distance exists");
    let second = distances
        .get(1)
        .copied()
        .expect("the second distance exists");
    assert!((first - 5.0).abs() <= EPSILON);
    assert_eq!(second.to_bits(), 0);
}

#[test]
fn selected_backend_name_is_one_of_the_selector_names() {
    assert!(
        ["scalar", "avx2", "avx512", "neon", "portable_simd"].contains(&selected_backend_name())
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Every mismatched value count is rejected by both fixture constructors.
    #[test]
    fn shape_mismatches_are_rejected(
        rows in 0_usize..=4,
        dimension in 1_usize..=4,
        extra in 1_usize..=3,
    ) {
        let value_count = rows
            .saturating_mul(dimension)
            .saturating_add(extra);
        let values = vec![0.0_f32; value_count];

        let provider_rejected = matches!(
            provider_from_rows("bench", rows, dimension, values.clone()),
            Err(FixtureError::MatrixShape { .. })
        );
        let batch_rejected = matches!(
            PackedQueryBatch::new(&values, rows, dimension, &[]),
            Err(FixtureError::MatrixShape { .. })
        );
        prop_assert!(provider_rejected);
        prop_assert!(batch_rejected);
    }

    /// A generated query matches a hand-written scalar loop for every candidate.
    #[test]
    fn packed_batch_matches_the_scalar_loop(
        case in (1_usize..=4, 1_usize..=4).prop_flat_map(|(rows, dimension)| {
            let value_count = rows
                .saturating_mul(dimension);
            (
                Just(rows),
                Just(dimension),
                prop::collection::vec(-4.0_f32..4.0, value_count),
            )
        })
    ) {
        let (rows, dimension, values) = case;
        let candidates = (1..rows).collect::<Vec<_>>();
        let query = values
            .get(..dimension)
            .expect("the query row exists");
        let batch = PackedQueryBatch::new(&values, rows, dimension, &candidates)
            .expect("the generated shape is consistent");
        let mut actual = vec![0.0_f32; batch.point_count()];
        batch.score(query, &mut actual).expect("the buffers match the batch");

        let point_rows = values
            .chunks_exact(dimension)
            .skip(1)
            .collect::<Vec<_>>();
        for (index, (row, actual_distance)) in point_rows.iter().zip(&actual).enumerate() {
            let squared = row
                .iter()
                .zip(query)
                .map(|(point_value, query_value)| {
                    let delta = query_value - point_value;
                    delta * delta
                })
                .sum::<f32>();
            let expected = squared.sqrt();
            let delta = (*actual_distance - expected).abs();
            prop_assert!(
                delta <= EPSILON,
                "candidate {index}: actual={actual_distance}, expected={expected}, delta={delta}",
            );
        }
    }

    /// Buffer-shape errors are returned for every mismatched query or output.
    #[test]
    fn buffer_shape_errors_cover_both_buffers(
        rows in 1_usize..=4,
        dimension in 1_usize..=4,
        query_extra in 1_usize..=2,
        out_extra in 0_usize..=2,
    ) {
        let value_count = rows
            .saturating_mul(dimension);
        let values = vec![0.0_f32; value_count];
        let batch = PackedQueryBatch::new(&values, rows, dimension, &[0])
            .expect("the generated shape is consistent");
        let mut query = vec![0.0_f32; dimension.saturating_add(query_extra)];
        let mut out = vec![0.0_f32; batch.point_count().saturating_add(out_extra)];

        let result = if out_extra == 0 {
            batch.score(&query, &mut out)
        } else {
            query.truncate(dimension);
            batch.score(&query, &mut out)
        };
        let buffer_rejected = matches!(result, Err(FixtureError::BufferShape { .. }));
        prop_assert!(buffer_rejected);
    }
}
