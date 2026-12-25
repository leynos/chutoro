//! Property tests for the distance helpers over generated finite vectors.
//!
//! These check finite-precision behaviour, not exact-real metric axioms. The
//! tables in `distance.rs` pin the exact rounding boundaries; the properties
//! here cover the inputs between them.

use chutoro_core::{CosineNorms, DistanceError, cosine_distance, euclidean_distance};
use chutoro_test_support::ci::property_test_profile::{PROPTEST_RNG_SEED, ProptestRunProfile};
use num_traits::cast;
use proptest::{
    num::f32::{NEGATIVE, NORMAL, POSITIVE, SUBNORMAL, ZERO},
    prelude::*,
    strategy::ValueTree as _,
    test_runner::{Config as ProptestConfig, RngSeed, TestRunner},
};

/// Largest generated dimension.
const MAX_DIMENSION: usize = 8;

/// Build the suite proptest configuration from the shared CI profile.
fn suite_proptest_config(default_cases: u32) -> ProptestConfig {
    let profile = ProptestRunProfile::load(default_cases, false);
    ProptestConfig {
        cases: profile.cases(),
        fork: profile.fork(),
        // Rejects are a budget for the whole run, so a deep run needs one in
        // proportion to the cases it asks for. See #260.
        max_global_rejects: profile.max_global_rejects(),
        rng_seed: RngSeed::Fixed(PROPTEST_RNG_SEED),
        ..ProptestConfig::default()
    }
}

/// Generate vectors of coordinate pairs drawn from one strategy.
fn pairs_of(coordinate: BoxedStrategy<f32>) -> impl Strategy<Value = Vec<(f32, f32)>> {
    prop::collection::vec((coordinate.clone(), coordinate), 1..=MAX_DIMENSION)
}

/// Generate finite vector pairs, one scale per case.
///
/// Drawing every coordinate from the whole `f32` range would almost never
/// overflow, so a third of the cases stay near `f32::MAX` and a third are
/// subnormal or zero.
fn finite_pairs() -> impl Strategy<Value = (Vec<f32>, Vec<f32>)> {
    // Lowering the exponent by one halves the magnitude and keeps the sign.
    let half_max = f32::from_bits(f32::MAX.to_bits() - (1 << 23));
    let half_min = f32::from_bits(f32::MIN.to_bits() - (1 << 23));
    prop_oneof![
        pairs_of((POSITIVE | NEGATIVE | NORMAL | SUBNORMAL | ZERO).boxed()),
        pairs_of(prop_oneof![half_max..=f32::MAX, f32::MIN..=half_min].boxed()),
        pairs_of((POSITIVE | NEGATIVE | SUBNORMAL | ZERO).boxed()),
    ]
    .prop_map(|pairs| pairs.into_iter().unzip())
}

/// Bound the Euclidean distance without computing it.
///
/// The largest coordinate difference is a lower bound and the sum of the
/// differences is an upper bound. The upper bound allows for `f64` rounding.
/// Either bound is infinite when it rounds to infinity as an `f32`.
#[expect(
    clippy::float_arithmetic,
    reason = "the bounds are derived from floating-point differences"
)]
fn distance_bounds(left: &[f32], right: &[f32]) -> (f32, f32) {
    let differences = || {
        left.iter()
            .zip(right)
            .map(|(&l, &r)| (f64::from(l) - f64::from(r)).abs())
    };
    let largest = differences().fold(0.0, f64::max);
    let total = differences().sum::<f64>() * (1.0 + 1.0e-12);
    (nearest_f32(largest), nearest_f32(total))
}

/// Round to the nearest `f32`, which is infinite beyond the finite range.
fn nearest_f32(value: f64) -> f32 {
    cast(value).unwrap_or(f32::NAN)
}

proptest! {
    #![proptest_config(suite_proptest_config(256))]

    /// Finite inputs give a finite distance within the bounds, or an overflow
    /// error only when the upper bound allows one.
    #[test]
    fn euclidean_distance_is_finite_or_overflows((left, right) in finite_pairs()) {
        let (lower, upper) = distance_bounds(&left, &right);
        match euclidean_distance(&left, &right) {
            Ok(distance) => {
                prop_assert!(distance.value().is_finite());
                prop_assert!(lower <= distance.value() && distance.value() <= upper);
            }
            Err(error) => {
                prop_assert_eq!(error, DistanceError::DistanceOverflow);
                prop_assert!(upper.is_infinite());
            }
        }
    }

    /// Norms cached from the same vectors change neither the result nor the
    /// error, and every result is in range.
    #[test]
    fn cached_norms_do_not_change_cosine_distance((left, right) in finite_pairs()) {
        let direct = cosine_distance(&left, &right, None);
        let cached = CosineNorms::from_vectors(&left, &right)
            .and_then(|norms| cosine_distance(&left, &right, Some(norms)));
        prop_assert_eq!(&cached, &direct);
        if let Ok(distance) = direct {
            prop_assert!((0.0..=2.0).contains(&distance.value()));
        }
    }
}

/// Guards the generator: both properties need successes and errors.
#[test]
fn finite_pairs_reach_every_outcome() {
    let mut runner = TestRunner::deterministic();
    let strategy = finite_pairs();
    let mut euclidean = [0_u32; 2];
    let mut cosine = [0_u32; 2];
    for _ in 0..256 {
        let (left, right) = strategy
            .new_tree(&mut runner)
            .expect("the strategy has no rejection filters")
            .current();
        let [measured, overflowed] = &mut euclidean;
        match euclidean_distance(&left, &right) {
            Ok(_) => *measured += 1,
            Err(_) => *overflowed += 1,
        }
        let [compared, rejected] = &mut cosine;
        match cosine_distance(&left, &right, None) {
            Ok(_) => *compared += 1,
            Err(_) => *rejected += 1,
        }
    }
    assert!(euclidean.iter().all(|&count| count >= 16), "{euclidean:?}");
    assert!(cosine.iter().all(|&count| count >= 16), "{cosine:?}");
}
