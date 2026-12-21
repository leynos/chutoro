//! Regression coverage for equality across the HNSW and MST ordering keys.

use super::{CandidateEdge, MstEdge};
use crate::Neighbour;
use proptest::prelude::*;
use rstest::rstest;

/// Check the trait laws without using floating-point equality as an oracle.
fn check_order<T: Copy + Ord + std::fmt::Debug>([a, b, c]: [T; 3]) {
    let copy = a;
    assert_eq!(a, copy);
    assert_eq!(a == b, a.cmp(&b).is_eq());
    assert_eq!(a.partial_cmp(&b), Some(a.cmp(&b)));
    if a <= b && b <= c {
        assert!(a <= c);
    }
}

/// Exercise the public constructors and the internal MST representation.
fn check_distances(values: [f32; 3]) {
    check_order(values.map(|distance| Neighbour { id: 1, distance }));
    check_order(values.map(|distance| CandidateEdge::new(0, 1, distance, 0)));
    check_order(values.map(|weight| MstEdge {
        source: 0,
        target: 1,
        weight,
        sequence: 0,
    }));
}

#[rstest]
#[case::signed_zero([-0.0, 0.0, 1.0])]
#[case::infinities([f32::NEG_INFINITY, 0.0, f32::INFINITY])]
#[case::nan_payloads([f32::NAN, f32::from_bits(0x7fc0_0001), -f32::NAN])]
fn exceptional_distances(#[case] values: [f32; 3]) {
    check_distances(values);
}

proptest! {
    #[test]
    fn all_distance_encodings(bits in any::<[u32; 3]>()) {
        check_distances(bits.map(f32::from_bits));
    }
}
