//! Shared core-distance selection rule.
//!
//! FISHDBC and HDBSCAN define a point's core distance as the distance to its
//! `m`-th nearest neighbour, where `m` is the minimum cluster size. The batch
//! CPU pipeline, the incremental session path, and the benchmark harness all
//! consume the same rule, so it lives here once instead of being re-implemented
//! per call site. Adapter code is still responsible for searching HNSW and
//! removing the query point from the neighbour list.

use std::num::NonZeroUsize;

use crate::Neighbour;

/// Computes a point's core distance from its sorted non-self neighbours.
///
/// `neighbours` must be ordered by ascending distance and must not contain the
/// query point. The function itself never panics: it reads the `m - 1` element
/// when at least `m` neighbours are available, falls back to the farthest
/// supplied neighbour when the list is shorter, and returns `0.0` for an empty
/// list. Because selection is positional, equal-distance neighbours resolve in
/// list order, which keeps results deterministic for a given search result.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use chutoro_core::{Neighbour, core_distance_from_neighbours};
///
/// let neighbours = [
///     Neighbour { id: 1, distance: 0.5 },
///     Neighbour { id: 2, distance: 1.5 },
///     Neighbour { id: 3, distance: 2.5 },
/// ];
/// let min_cluster_size = NonZeroUsize::new(2).expect("two is non-zero");
///
/// // At least `m` neighbours: take the `m - 1` element.
/// assert_eq!(core_distance_from_neighbours(&neighbours, min_cluster_size), 1.5);
///
/// // Too few neighbours: take the farthest available one.
/// let large = NonZeroUsize::new(5).expect("five is non-zero");
/// assert_eq!(core_distance_from_neighbours(&neighbours, large), 2.5);
/// assert_eq!(core_distance_from_neighbours(&[], large), 0.0);
/// ```
#[must_use]
pub fn core_distance_from_neighbours(
    neighbours: &[Neighbour],
    min_cluster_size: NonZeroUsize,
) -> f32 {
    neighbours
        .get(min_cluster_size.get().saturating_sub(1))
        .or_else(|| neighbours.last())
        .map_or(0.0, |neighbour| neighbour.distance)
}

#[cfg(kani)]
mod kani_proofs {
    //! Bounded production checks for the core-distance selector.
    //!
    //! The Verus model in `verus/session_core_distance.rs` reasons about a
    //! `Seq<int>`. These harnesses exercise the shipped `f32` selector over
    //! symbolic lengths, distances, and cluster sizes, and compare the result
    //! by bit pattern. They connect the model's *rule* to the Rust function;
    //! they do not establish a refinement between integer and floating-point
    //! representations.

    use std::num::NonZeroUsize;

    use crate::Neighbour;

    use super::core_distance_from_neighbours;

    /// Verifies the positional selection rule against the exact result bits.
    ///
    /// The input distances are arbitrary, including descending orders, signed
    /// zeros, and NaN payloads. That shows the selector reads the slice
    /// positionally: it neither sorts the input nor rejects non-finite values.
    /// Ascending order is the documented caller precondition, not something
    /// this function establishes.
    ///
    /// # Verification Bounds
    ///
    /// - **Length**: `0..=4`
    /// - **Cluster size**: `1..=5`, arbitrary `NonZeroUsize`
    /// - **Distances**: Arbitrary `f32` bit patterns
    /// - **Unwind**: 4
    #[kani::proof]
    #[kani::solver(kissat)]
    #[kani::unwind(4)]
    fn verify_core_distance_selection_by_bits() {
        let length: usize = kani::any();
        kani::assume(length <= 4);
        let raw_cluster_size: usize = kani::any();
        kani::assume(raw_cluster_size >= 1 && raw_cluster_size <= 5);
        let Some(min_cluster_size) = NonZeroUsize::new(raw_cluster_size) else {
            kani::assert(false, "the assumed cluster size is non-zero");
            return;
        };

        let neighbours = [
            Neighbour {
                id: 0,
                distance: kani::any(),
            },
            Neighbour {
                id: 1,
                distance: kani::any(),
            },
            Neighbour {
                id: 2,
                distance: kani::any(),
            },
            Neighbour {
                id: 3,
                distance: kani::any(),
            },
        ];
        let slice = &neighbours[..length];
        let selected = core_distance_from_neighbours(slice, min_cluster_size);

        if let Some(indexed) = slice.get(min_cluster_size.get() - 1) {
            kani::assert(
                selected.to_bits() == indexed.distance.to_bits(),
                "the `m - 1` element must be selected when it exists",
            );
            kani::cover!(true, "`m - 1` selection branch is reachable");
        } else if let Some(last) = slice.last() {
            kani::assert(
                selected.to_bits() == last.distance.to_bits(),
                "the last element must be the fallback when fewer than `m` exist",
            );
            kani::cover!(true, "last-element fallback branch is reachable");
        } else {
            kani::assert(
                selected.to_bits() == 0.0_f32.to_bits(),
                "an empty slice must yield positive zero",
            );
            kani::cover!(true, "empty-slice branch is reachable");
        }
    }
}

#[cfg(test)]
mod tests {
    //! Selection-rule tests covering dense, sparse, empty, and tie cases.

    use std::num::NonZeroUsize;

    use rstest::rstest;

    use super::core_distance_from_neighbours;
    use crate::Neighbour;

    /// Builds neighbours with increasing distances starting at `first`.
    #[expect(
        clippy::float_arithmetic,
        clippy::cast_precision_loss,
        reason = "fixture distances are small whole numbers built from indices"
    )]
    fn neighbours(count: usize, first: f32) -> Vec<Neighbour> {
        (0..count)
            .map(|index| Neighbour {
                id: index,
                distance: first + index as f32,
            })
            .collect()
    }

    /// Returns `count` as a non-zero cluster size.
    fn min_cluster_size(count: usize) -> NonZeroUsize {
        NonZeroUsize::new(count).expect("test cluster sizes are non-zero")
    }

    #[rstest]
    #[case::exactly_m(3, 3, 2.0)]
    #[case::more_than_m(5, 3, 2.0)]
    #[case::fewer_than_m(2, 3, 1.0)]
    #[case::singleton_list(1, 4, 0.0)]
    fn selects_the_ranked_neighbour_or_the_farthest(
        #[case] available: usize,
        #[case] cluster_size: usize,
        #[case] expected: f32,
    ) {
        let neighbours = neighbours(available, 0.0);

        assert_eq!(
            core_distance_from_neighbours(&neighbours, min_cluster_size(cluster_size)),
            expected
        );
    }

    #[test]
    fn empty_list_has_zero_core_distance() {
        assert_eq!(core_distance_from_neighbours(&[], min_cluster_size(2)), 0.0);
    }

    #[test]
    fn minimum_cluster_size_one_selects_the_nearest_neighbour() {
        let neighbours = neighbours(3, 0.5);

        assert_eq!(
            core_distance_from_neighbours(&neighbours, min_cluster_size(1)),
            0.5
        );
    }

    #[test]
    fn equal_distances_resolve_in_list_order() {
        let tied = [
            Neighbour {
                id: 7,
                distance: 1.0,
            },
            Neighbour {
                id: 9,
                distance: 1.0,
            },
            Neighbour {
                id: 4,
                distance: 1.0,
            },
        ];

        assert_eq!(
            core_distance_from_neighbours(&tied, min_cluster_size(2)),
            1.0
        );
        assert_eq!(
            core_distance_from_neighbours(&tied, min_cluster_size(9)),
            1.0
        );
    }
}
