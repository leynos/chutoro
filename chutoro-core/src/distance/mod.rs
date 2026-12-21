//! Distance primitives for built-in numeric metrics.
//!
//! The walking skeleton exposes scalar implementations for Euclidean and
//! cosine distances. These routines validate their inputs and surface detailed
//! errors so callers can react appropriately during ingestion or algorithmic
//! execution.

mod cosine;
mod euclidean;
mod helpers;
mod types;

pub use self::cosine::cosine_distance;
pub use self::euclidean::euclidean_distance;
pub use self::types::{CosineNorms, Distance, DistanceError, Norm, Result, VectorKind};

// ============================================================================
// Kani Formal Verification
// ============================================================================

#[cfg(kani)]
mod kani_proofs {
    //! Kani proof harnesses for distance kernel invariants.
    //!
    //! The six harnesses range over three coordinates in {-1, ±0, 1}.
    //! Cosine inputs have non-zero magnitude. Successful evaluation is
    //! required throughout this domain. Comparisons use a 1e-5 tolerance.

    use super::{cosine_distance, euclidean_distance};

    // ------------------------------------------------------------------------
    // Constants
    // ------------------------------------------------------------------------

    /// Tolerance for floating-point comparisons in distance functions.
    const EPSILON: f32 = 1e-5;

    // ------------------------------------------------------------------------
    // Helper Functions
    // ------------------------------------------------------------------------

    /// Creates a 3D f32 array with nondeterministic finite values.
    fn make_finite_3d_vector() -> [f32; 3] {
        let v: [f32; 3] = [kani::any(), kani::any(), kani::any()];
        // Keep the floating-point proof domain bounded enough for CBMC to finish.
        for &x in &v {
            kani::assume(x.is_finite());
            kani::assume(x == -1.0 || x == 0.0 || x == 1.0);
        }
        v
    }

    /// Creates a 3D f32 array with nondeterministic finite non-zero values.
    ///
    /// At least one component is constrained to be non-zero to ensure
    /// the vector has a non-zero norm.
    fn make_finite_nonzero_3d_vector() -> [f32; 3] {
        let v: [f32; 3] = [kani::any(), kani::any(), kani::any()];
        // Keep the floating-point proof domain bounded enough for CBMC to finish.
        for &x in &v {
            kani::assume(x.is_finite());
            kani::assume(x == -1.0 || x == 0.0 || x == 1.0);
        }
        // Ensure at least one component is non-zero
        kani::assume(v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0);
        v
    }

    /// Returns `true` if two distance results are symmetric.
    fn is_symmetric_result(
        d1: super::Result<super::Distance>,
        d2: super::Result<super::Distance>,
    ) -> bool {
        match (d1, d2) {
            (Ok(dist1), Ok(dist2)) => {
                let left = dist1.value();
                let right = dist2.value();
                if left == right {
                    true
                } else if left.is_finite() && right.is_finite() {
                    (left - right).abs() < EPSILON
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Returns `true` when a distance result is zero within tolerance.
    fn is_zero_distance(d: super::Result<super::Distance>) -> bool {
        d.map(|dist| dist.value().abs() < EPSILON).unwrap_or(false)
    }

    /// Asserts symmetry of a distance function over two nondeterministic 3-D vectors.
    fn assert_symmetry_3d<F>(generate: fn() -> [f32; 3], distance_fn: F)
    where
        F: Fn(&[f32; 3], &[f32; 3]) -> super::Result<super::Distance>,
    {
        let a = generate();
        let b = generate();
        let ab = distance_fn(&a, &b);
        let ba = distance_fn(&b, &a);
        kani::assert(is_symmetric_result(ab, ba), "distance symmetry violated");
    }

    // ------------------------------------------------------------------------
    // Proof Harnesses
    // ------------------------------------------------------------------------

    /// Verifies Euclidean distance symmetry: d(a, b) = d(b, a).
    ///
    /// This harness uses 3-dimensional vectors with nondeterministic finite
    /// values and verifies that the distance function is symmetric.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_euclidean_symmetry_3d() {
        assert_symmetry_3d(make_finite_3d_vector, |a, b| euclidean_distance(a, b));
    }

    /// Verifies Euclidean distance is zero on identical inputs: d(v, v) = 0.
    ///
    /// This harness verifies that the distance from a vector to itself is zero
    /// (within floating-point tolerance). Euclidean distance is defined for
    /// all finite vectors, so errors are treated as failures.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_euclidean_zero_on_identical_3d() {
        let v = make_finite_3d_vector();

        kani::assert(
            is_zero_distance(euclidean_distance(&v, &v)),
            "euclidean distance not zero on identical inputs",
        );
    }

    /// Verifies Euclidean distance is non-negative: d(a, b) >= 0.
    ///
    /// This harness verifies the non-negativity property of the Euclidean
    /// distance metric.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_euclidean_non_negative_3d() {
        let a = make_finite_3d_vector();
        let b = make_finite_3d_vector();

        let d = euclidean_distance(&a, &b);
        kani::assert(d.is_ok(), "bounded inputs must succeed");
        if let Ok(d) = d {
            kani::assert(d.value() >= 0.0, "euclidean distance must be non-negative");
        }
    }

    /// Verifies cosine distance symmetry: d(a, b) = d(b, a).
    ///
    /// This harness uses 3-dimensional vectors with nondeterministic finite
    /// values and verifies that the cosine distance function is symmetric.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_cosine_symmetry_3d() {
        assert_symmetry_3d(make_finite_nonzero_3d_vector, |a, b| {
            cosine_distance(a, b, None)
        });
    }

    /// Verifies cosine distance is zero on identical non-zero inputs: d(v, v) = 0.
    ///
    /// This harness verifies that the cosine distance from a non-zero vector
    /// to itself is zero (within floating-point tolerance). The vector is
    /// constrained to have non-zero norm so that cosine distance is defined.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_cosine_zero_on_identical_3d() {
        let v = make_finite_nonzero_3d_vector();

        kani::assert(
            is_zero_distance(cosine_distance(&v, &v, None)),
            "cosine distance not zero on identical non-zero inputs",
        );
    }

    /// Verifies cosine distance is bounded: 0 <= d(a, b) <= 2.
    ///
    /// Cosine similarity ranges from -1 to 1, so cosine distance (1 - similarity)
    /// ranges from 0 to 2.
    #[kani::proof]
    #[kani::unwind(6)]
    fn verify_cosine_bounded_3d() {
        let a = make_finite_nonzero_3d_vector();
        let b = make_finite_nonzero_3d_vector();

        let d = cosine_distance(&a, &b, None);
        kani::assert(d.is_ok(), "nonzero bounded inputs must succeed");
        if let Ok(d) = d {
            kani::assert(
                d.value() >= 0.0 && d.value() <= 2.0,
                "cosine distance must be in [0, 2]",
            );
        }
    }
}
