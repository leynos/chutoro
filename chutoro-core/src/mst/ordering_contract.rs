//! Regression coverage for equality across the HNSW and MST ordering keys.
//!
//! Each type's `==` must agree with its `Ord` key, which compares distances
//! with `f32::total_cmp` (issue 390). Expected equality is read from raw
//! fields and distance bits, never from the type under test.

use super::{CandidateEdge, MstEdge};
use crate::Neighbour;
use proptest::prelude::*;
use rstest::rstest;

/// Number of distance bit patterns shared by one generated triple.
///
/// Equal slots give equal distance bits, so a small pool makes equal
/// distances common without hand-picking them.
const POOL_LEN: usize = 3;

/// Exclusive upper bound for generated node identifiers.
const NODE_RANGE: usize = 3;

/// Bit pattern of a quiet NaN with a non-default payload.
const QUIET_NAN_BITS: u32 = 0x7fc0_0001;

/// Bit pattern of `-0.0`.
const NEGATIVE_ZERO_BITS: u32 = 0x8000_0000;

/// Field values drawn for one element, with the distance held as a pool slot.
#[derive(Clone, Copy, Debug)]
struct Fields {
    slot: usize,
    source: usize,
    target: usize,
    sequence: u64,
}

impl Fields {
    const fn new(slot: usize, source: usize, target: usize, sequence: u64) -> Self {
        Self {
            slot,
            source,
            target,
            sequence,
        }
    }
}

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

/// Check one pair in both directions against the independent `key` oracle.
fn check_pair<T, K>(left: &T, right: &T, key: &impl Fn(&T) -> K)
where
    T: PartialEq + std::fmt::Debug,
    K: PartialEq,
{
    let expected = key(left) == key(right);
    assert_eq!(
        left == right,
        expected,
        "equality disagrees with the field oracle: {left:?}, {right:?}",
    );
    assert_eq!(
        right == left,
        expected,
        "equality must be symmetric: {left:?}, {right:?}",
    );
}

/// Check that `==` is an equivalence relation that agrees with `key`.
///
/// The oracle must read raw fields and bits. Routing it through `==` or `cmp`
/// would let a regression in `PartialEq` agree with itself and pass.
fn check_equivalence<T, K>([a, b, c]: [T; 3], key: impl Fn(&T) -> K)
where
    T: PartialEq + std::fmt::Debug,
    K: PartialEq,
{
    check_pair(&a, &b, &key);
    check_pair(&b, &c, &key);
    check_pair(&a, &c, &key);
    if a == b && b == c {
        assert!(a == c, "equality must be transitive: {a:?}, {b:?}, {c:?}");
    }
}

/// Oracle for `Neighbour` equality: every field, with the distance as bits.
fn neighbour_key(neighbour: &Neighbour) -> (usize, u32) {
    (neighbour.id, neighbour.distance.to_bits())
}

/// Oracle for `CandidateEdge` equality: every field, with the distance as bits.
fn candidate_key(edge: &CandidateEdge) -> (usize, usize, u32, u64) {
    (
        edge.source(),
        edge.target(),
        edge.distance().to_bits(),
        edge.sequence(),
    )
}

/// Oracle for `MstEdge` equality: every field, with the weight as bits.
fn mst_key(edge: &MstEdge) -> (usize, usize, u32, u64) {
    (
        edge.source(),
        edge.target(),
        edge.weight().to_bits(),
        edge.sequence(),
    )
}

fn check_neighbours(values: [Neighbour; 3]) {
    check_order(values);
    check_equivalence(values, neighbour_key);
}

fn check_candidates(values: [CandidateEdge; 3]) {
    check_order(values);
    check_equivalence(values, candidate_key);
}

fn check_mst_edges(values: [MstEdge; 3]) {
    check_order(values);
    check_equivalence(values, mst_key);
}

fn neighbour_at(distance: f32) -> Neighbour {
    Neighbour { id: 1, distance }
}

fn mst_edge_at(weight: f32) -> MstEdge {
    MstEdge {
        source: 0,
        target: 1,
        weight,
        sequence: 0,
    }
}

/// Exercise the public constructors and the internal MST representation.
fn check_distances(values: [f32; 3]) {
    check_neighbours(values.map(neighbour_at));
    check_candidates(values.map(|distance| CandidateEdge::new(0, 1, distance, 0)));
    check_mst_edges(values.map(mst_edge_at));
}

/// Look up a drawn distance from the shared pool.
fn pooled_distance(pool: &[u32; POOL_LEN], fields: Fields) -> f32 {
    let bits = pool
        .get(fields.slot)
        .expect("slots are drawn within the pool");
    f32::from_bits(*bits)
}

/// Build one triple per type from drawn fields, with distances from `pool`.
///
/// Non-distance fields vary here, so equality must consider them too.
fn check_fields(pool: [u32; POOL_LEN], fields: [Fields; 3]) {
    check_neighbours(fields.map(|drawn| Neighbour {
        id: drawn.source,
        distance: pooled_distance(&pool, drawn),
    }));
    check_candidates(fields.map(|drawn| {
        CandidateEdge::new(
            drawn.source,
            drawn.target,
            pooled_distance(&pool, drawn),
            drawn.sequence,
        )
    }));
    check_mst_edges(fields.map(|drawn| MstEdge {
        source: drawn.source,
        target: drawn.target,
        weight: pooled_distance(&pool, drawn),
        sequence: drawn.sequence,
    }));
}

/// Draw each element's fields from small ranges, so equal elements are common.
fn fields_strategy() -> impl Strategy<Value = Fields> {
    (0..POOL_LEN, 0..NODE_RANGE, 0..NODE_RANGE, 0_u64..3)
        .prop_map(|(slot, source, target, sequence)| Fields::new(slot, source, target, sequence))
}

/// Draw a shared distance pool together with three elements that index it.
fn triple_strategy() -> impl Strategy<Value = ([u32; POOL_LEN], [Fields; 3])> {
    (
        any::<[u32; POOL_LEN]>(),
        proptest::array::uniform3(fields_strategy()),
    )
}

#[rstest]
#[case::signed_zeros_differ(NEGATIVE_ZERO_BITS, 0x0000_0000, false)]
#[case::identical_nan_bits_are_equal(QUIET_NAN_BITS, QUIET_NAN_BITS, true)]
fn explicit_distance_bits_equality(
    #[case] left_bits: u32,
    #[case] right_bits: u32,
    #[case] expected: bool,
) {
    let left = f32::from_bits(left_bits);
    let right = f32::from_bits(right_bits);
    assert_eq!(
        neighbour_at(left) == neighbour_at(right),
        expected,
        "Neighbour equality must follow distance bits",
    );
    assert_eq!(
        mst_edge_at(left) == mst_edge_at(right),
        expected,
        "MstEdge equality must follow weight bits",
    );
}

/// Fixed triples that guarantee equal and unequal pairs, whatever the proptest
/// run draws. Each case names the property it pins down. The identical triples
/// always satisfy both premises of the transitivity check.
#[rstest]
#[case::equal_pair_split_by_sequence(
    [0x0000_0000, NEGATIVE_ZERO_BITS, QUIET_NAN_BITS],
    [Fields::new(0, 1, 2, 0), Fields::new(0, 1, 2, 0), Fields::new(0, 1, 2, 1)],
)]
#[case::identical_zero_triple(
    [0x0000_0000, NEGATIVE_ZERO_BITS, QUIET_NAN_BITS],
    [Fields::new(0, 1, 2, 0); 3],
)]
#[case::identical_nan_triple(
    [0x0000_0000, NEGATIVE_ZERO_BITS, QUIET_NAN_BITS],
    [Fields::new(2, 1, 2, 0); 3],
)]
#[case::signed_zero_between_equal_slots(
    [0x0000_0000, NEGATIVE_ZERO_BITS, QUIET_NAN_BITS],
    [Fields::new(0, 1, 2, 0), Fields::new(1, 1, 2, 0), Fields::new(0, 1, 2, 0)],
)]
#[case::identical_nan_slots_split_by_target(
    [0x0000_0000, NEGATIVE_ZERO_BITS, QUIET_NAN_BITS],
    [Fields::new(2, 1, 2, 0), Fields::new(2, 1, 2, 0), Fields::new(2, 1, 3, 0)],
)]
fn fixed_pool_triples(#[case] pool: [u32; POOL_LEN], #[case] fields: [Fields; 3]) {
    check_fields(pool, fields);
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

    #[test]
    fn pooled_distances_with_varying_fields((pool, fields) in triple_strategy()) {
        check_fields(pool, fields);
    }
}
