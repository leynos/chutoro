//! Integration tests validating the distance helpers exported by `chutoro-core`.

use std::cmp::Ordering;

use chutoro_core::{CosineNorms, DistanceError, VectorKind, cosine_distance, euclidean_distance};
use rstest::rstest;

/// Absolute tolerance for derived floating-point distance values.
const DERIVED_DISTANCE_TOLERANCE: f32 = 1.0e-5_f32;

fn assert_same_float(actual: f32, expected: f32) {
    assert_eq!(actual.total_cmp(&expected), Ordering::Equal);
}

#[expect(
    clippy::float_arithmetic,
    reason = "derived floating-point distance checks need an absolute delta"
)]
fn assert_derived_distance_matches(actual: f32, expected: f32) {
    let delta = (actual - expected).abs();
    assert!(
        delta <= DERIVED_DISTANCE_TOLERANCE,
        "actual={actual}, expected={expected}, delta={delta}, tolerance={DERIVED_DISTANCE_TOLERANCE}"
    );
}

#[rstest]
#[case(vec![0.0_f32, 0.0], vec![0.0_f32, 0.0], 0.0_f32)]
#[case(vec![1.0_f32, 2.0], vec![4.0_f32, 6.0], 5.0_f32)]
#[case(vec![1.0_f32, 2.0, 3.0], vec![4.0_f32, 6.0, 8.0], 50.0_f32.sqrt())]
fn euclidean_distance_returns_expected(
    #[case] left: Vec<f32>,
    #[case] right: Vec<f32>,
    #[case] expected: f32,
) {
    let distance = euclidean_distance(&left, &right).expect("distance should succeed");
    assert_derived_distance_matches(distance.value(), expected);
}

#[test]
fn euclidean_distance_rejects_dimension_mismatch() {
    let error =
        euclidean_distance(&[1.0_f32], &[1.0_f32, 2.0_f32]).expect_err("dimensions must match");
    assert!(matches!(
        error,
        DistanceError::DimensionMismatch { left: 1, right: 2 }
    ));
}

#[test]
fn euclidean_distance_rejects_zero_length() {
    let empty: [f32; 0] = [];
    let error = euclidean_distance(&empty, &empty).expect_err("empty input");
    assert!(matches!(error, DistanceError::ZeroLength));
}

#[test]
fn euclidean_distance_rejects_non_finite_values() {
    let error = euclidean_distance(&[f32::NAN], &[0.0_f32]).expect_err("reject NaN");
    match error {
        DistanceError::NonFinite {
            which: VectorKind::Left,
            index: 0,
            value,
        } => assert!(value.is_nan()),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[rstest]
#[case(vec![1.0_f32, 0.0], vec![1.0_f32, 0.0], 0.0_f32)]
#[case(vec![1.0_f32, 0.0], vec![-1.0_f32, 0.0], 2.0_f32)]
#[case(vec![1.0_f32, 0.0, 0.0], vec![0.0_f32, 1.0, 0.0], 1.0_f32)]
fn cosine_distance_returns_expected(
    #[case] left: Vec<f32>,
    #[case] right: Vec<f32>,
    #[case] expected: f32,
) {
    let distance = cosine_distance(&left, &right, None).expect("distance should succeed");
    assert_derived_distance_matches(distance.value(), expected);
}

#[test]
fn cosine_distance_respects_precomputed_norms() {
    let left = vec![1.0_f32, 2.0, 3.0];
    let right = vec![4.0_f32, 5.0, 6.0];

    let baseline = cosine_distance(&left, &right, None).expect("baseline distance");
    let norms = CosineNorms::from_vectors(&left, &right).expect("norms from vectors");
    assert_same_float(norms.left_norm().value(), norms.left());
    assert_same_float(norms.right_norm().value(), norms.right());

    let cached = cosine_distance(&left, &right, Some(norms)).expect("cached distance");

    assert_same_float(baseline.value(), cached.value());
}

#[test]
fn cosine_distance_rejects_zero_magnitude_vectors() {
    let uncached_error = cosine_distance(&[0.0_f32, 0.0], &[1.0_f32, 0.0], None)
        .expect_err("zero magnitude must fail");
    assert!(matches!(
        uncached_error,
        DistanceError::ZeroMagnitude {
            which: VectorKind::Left
        }
    ));

    let norms = CosineNorms::new(1.0_f32, 1.0_f32).expect("valid norms");
    let cached_error = cosine_distance(&[0.0_f32, 0.0], &[1.0_f32, 0.0], Some(norms))
        .expect_err("zero vector must fail even with cached norms");
    assert!(matches!(
        cached_error,
        DistanceError::ZeroMagnitude {
            which: VectorKind::Left
        }
    ));
}

#[test]
fn cosine_distance_rejects_invalid_norms() {
    let nan_error = CosineNorms::new(f32::NAN, 1.0_f32).expect_err("reject NaN norm");
    assert!(matches!(
        nan_error,
        DistanceError::InvalidNorm {
            which: VectorKind::Left,
            value
        } if value.is_nan()
    ));

    let zero_error = CosineNorms::new(0.0_f32, 1.0_f32).expect_err("reject zero norm");
    assert!(matches!(
        zero_error,
        DistanceError::ZeroMagnitude {
            which: VectorKind::Left
        }
    ));

    let negative_error = CosineNorms::new(-1.0_f32, 1.0_f32).expect_err("reject negative norm");
    assert!(matches!(
        negative_error,
        DistanceError::InvalidNorm {
            which: VectorKind::Left,
            value: v
        } if v < 0.0
    ));
}

#[test]
fn cosine_distance_rejects_non_finite_values() {
    let error = cosine_distance(&[f32::INFINITY], &[1.0_f32], None).expect_err("reject infinity");
    assert!(matches!(
        error,
        DistanceError::NonFinite {
            which: VectorKind::Left,
            index: 0,
            value
        } if value.is_infinite()
    ));
}

// ============================================================================
// Distance Kernel Consistency Tests (Symmetry, Identity, Non-negativity)
// ============================================================================

#[rstest]
#[case::unit_vectors(&[1.0_f32, 0.0, 0.0], &[0.0_f32, 1.0, 0.0])]
#[case::identical_vectors(&[1.0_f32, 2.0, 3.0], &[1.0_f32, 2.0, 3.0])]
#[case::opposite_vectors(&[1.0_f32, 0.0], &[-1.0_f32, 0.0])]
#[case::arbitrary_vectors(&[3.5_f32, 2.7, 1.4], &[1.0_f32, 2.0, 3.0])]
fn euclidean_is_symmetric(#[case] a: &[f32], #[case] b: &[f32]) {
    let ab = euclidean_distance(a, b).expect("a to b should succeed");
    let ba = euclidean_distance(b, a).expect("b to a should succeed");
    assert_same_float(ab.value(), ba.value());
}

#[rstest]
#[case::zeros(&[0.0_f32, 0.0, 0.0])]
#[case::unit(&[1.0_f32, 0.0, 0.0])]
#[case::arbitrary(&[3.5_f32, 2.7, 1.4])]
fn euclidean_zero_on_identical(#[case] v: &[f32]) {
    let d = euclidean_distance(v, v).expect("identical vectors should succeed");
    assert!(
        d.value().abs() < 1e-6,
        "euclidean distance to itself should be zero, got {}",
        d.value()
    );
}

#[rstest]
#[case::different_vectors(&[1.0_f32, 0.0], &[0.0_f32, 1.0])]
#[case::distant_vectors(&[0.0_f32, 0.0, 0.0], &[10.0_f32, 10.0, 10.0])]
fn euclidean_is_non_negative(#[case] a: &[f32], #[case] b: &[f32]) {
    let d = euclidean_distance(a, b).expect("distance should succeed");
    assert!(
        d.value() >= 0.0,
        "euclidean distance should be non-negative, got {}",
        d.value()
    );
}

#[rstest]
#[case::unit_vectors(&[1.0_f32, 0.0, 0.0], &[0.0_f32, 1.0, 0.0])]
#[case::identical_vectors(&[1.0_f32, 2.0, 3.0], &[1.0_f32, 2.0, 3.0])]
#[case::opposite_vectors(&[1.0_f32, 0.0], &[-1.0_f32, 0.0])]
#[case::arbitrary_vectors(&[3.5_f32, 2.7, 1.4], &[1.0_f32, 2.0, 3.0])]
fn cosine_is_symmetric(#[case] a: &[f32], #[case] b: &[f32]) {
    let ab = cosine_distance(a, b, None).expect("a to b should succeed");
    let ba = cosine_distance(b, a, None).expect("b to a should succeed");
    assert_same_float(ab.value(), ba.value());
}

#[rstest]
#[case::unit(&[1.0_f32, 0.0, 0.0])]
#[case::arbitrary(&[3.5_f32, 2.7, 1.4])]
#[case::negative(&[-1.0_f32, -2.0, -3.0])]
fn cosine_zero_on_identical(#[case] v: &[f32]) {
    let d = cosine_distance(v, v, None).expect("identical vectors should succeed");
    assert!(
        d.value().abs() < 1e-6,
        "cosine distance to itself should be zero, got {}",
        d.value()
    );
}

#[rstest]
#[case::orthogonal(&[1.0_f32, 0.0], &[0.0_f32, 1.0])]
#[case::parallel(&[1.0_f32, 2.0, 3.0], &[2.0_f32, 4.0, 6.0])]
#[case::opposite(&[1.0_f32, 0.0], &[-1.0_f32, 0.0])]
fn cosine_is_bounded_zero_to_two(#[case] a: &[f32], #[case] b: &[f32]) {
    let d = cosine_distance(a, b, None).expect("distance should succeed");
    assert!(
        d.value() >= 0.0 && d.value() <= 2.0,
        "cosine distance should be in [0, 2], got {}",
        d.value()
    );
}

/// One vector component at a boundary of the `f32` domain.
struct Coordinate(f32);

#[rstest]
#[case::underflow(Coordinate(f32::from_bits(1)))]
#[case::large(Coordinate(f32::MAX))]
#[case::normal(Coordinate(f32::MIN_POSITIVE))]
fn cached_cosine_matches_at_scale_boundaries(#[case] Coordinate(magnitude): Coordinate) {
    let a = [magnitude, -0.0];
    let b = [0.0, magnitude];
    let norms = CosineNorms::from_vectors(&a, &b).expect("representable norms");
    let direct = cosine_distance(&a, &b, None).expect("nonzero vectors");
    let cached = cosine_distance(&a, &b, Some(norms)).expect("matching norms");
    assert_same_float(direct.value(), 1.0);
    assert_same_float(cached.value(), direct.value());
    let distance = euclidean_distance(&[magnitude], &[-0.0]).expect("representable difference");
    assert_same_float(distance.value(), magnitude);
}

/// Rounding both norms to `f32` hides the 45 degree angle between these
/// vectors, whose exact distance is about 0.293. This pins the documented
/// result; it is not an accuracy claim.
#[test]
fn subnormal_norm_rounding_can_hide_an_angle() {
    let smallest = f32::from_bits(1);
    let a = [smallest, smallest];
    let b = [smallest, 0.0];
    let norms = CosineNorms::from_vectors(&a, &b).expect("nonzero norms");
    for cached in [None, Some(norms)] {
        let distance = cosine_distance(&a, &b, cached).expect("nonzero vectors");
        assert_same_float(distance.value(), 0.0);
    }
}

#[rstest]
#[case::rounds_down_to_max(Coordinate(2.0_f32.powi(115)), Some(f32::MAX))]
#[case::rounds_up_to_infinity(Coordinate(2.0_f32.powi(116)), None)]
fn distances_just_above_max_round_to_nearest(
    #[case] Coordinate(offset): Coordinate,
    #[case] expected: Option<f32>,
) {
    let result = euclidean_distance(&[f32::MAX, offset], &[0.0, 0.0]);
    match expected {
        Some(value) => assert_same_float(result.expect("rounds to a finite value").value(), value),
        None => assert_eq!(result, Err(DistanceError::DistanceOverflow)),
    }
}

#[rstest]
fn unrepresentable_distances_and_norms_are_errors() {
    assert_eq!(
        euclidean_distance(&[f32::MAX], &[-f32::MAX]),
        Err(DistanceError::DistanceOverflow)
    );
    let large = [f32::MAX; 2];
    assert!(matches!(
        cosine_distance(&large, &large, None),
        Err(DistanceError::InvalidNorm { .. })
    ));
}

#[rstest]
#[case::nan(Coordinate(f32::NAN))]
#[case::positive(Coordinate(f32::INFINITY))]
#[case::negative(Coordinate(f32::NEG_INFINITY))]
fn non_finite_coordinates_are_rejected(#[case] Coordinate(value): Coordinate) {
    for result in [
        euclidean_distance(&[value], &[1.0]),
        cosine_distance(&[value], &[1.0], None),
    ] {
        assert!(matches!(
            result,
            Err(DistanceError::NonFinite {
                which: VectorKind::Left,
                index: 0,
                ..
            })
        ));
    }
}
