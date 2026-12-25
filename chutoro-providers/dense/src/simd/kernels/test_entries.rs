//! Resolves the kernels of a test-selected backend.
//!
//! Parity tests compare each backend with the scalar oracle, so they need the
//! entry points of a backend that runtime selection might not choose. Only
//! tests compile this module.
//!
//! It is also the only route to a native entry point other than runtime
//! selection, so it hands out none that this host cannot run.

use super::*;

/// Holds both kernel function pointers for a single backend.
///
/// Used by parity tests to resolve a specific backend's pairwise and
/// query-to-points kernels in a single dispatch, avoiding the need to
/// repeat the backend match in every test helper.
struct BackendKernels {
    pairwise: EuclideanKernel,
    query_points: EuclideanQueryPointsKernel,
}

/// Returns both kernel entry-points for `backend`, or `None` when the
/// corresponding compile-time feature gate is not active or `enabled` omits it.
///
/// This is the single source of truth for the backend-to-function-pointer
/// mapping used by [`pairwise_entry`] and [`query_points_entry`]. Callers
/// outside this file's own tests pass [`dispatch::enabled_backends`]: the
/// native entry points are sound only for a backend the host reports.
fn backend_kernels(
    backend: dispatch::EuclideanBackend,
    enabled: &[dispatch::EuclideanBackend],
) -> Option<BackendKernels> {
    if !enabled.contains(&backend) {
        return None;
    }
    match backend {
        dispatch::EuclideanBackend::Scalar => Some(BackendKernels {
            pairwise: euclidean_distance_scalar,
            query_points: euclidean_distance_query_points_scalar,
        }),
        #[cfg(all(
            feature = "simd_avx2",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        dispatch::EuclideanBackend::Avx2 => Some(BackendKernels {
            pairwise: euclidean_distance_avx2_entry,
            query_points: euclidean_distance_query_points_avx2_entry,
        }),
        #[cfg(all(
            feature = "simd_avx512",
            any(target_arch = "x86", target_arch = "x86_64")
        ))]
        dispatch::EuclideanBackend::Avx512 => Some(BackendKernels {
            pairwise: euclidean_distance_avx512_entry,
            query_points: euclidean_distance_query_points_avx512_entry,
        }),
        #[cfg(all(
            feature = "simd_neon",
            any(target_arch = "arm", target_arch = "aarch64")
        ))]
        dispatch::EuclideanBackend::Neon => Some(BackendKernels {
            pairwise: euclidean_distance_neon_entry,
            query_points: euclidean_distance_query_points_neon_entry,
        }),
        #[cfg(all(feature = "nightly_portable_simd", nightly))]
        dispatch::EuclideanBackend::PortableSimd => Some(BackendKernels {
            pairwise: euclidean_distance_portable_simd_entry,
            query_points: euclidean_distance_query_points_portable_simd_entry,
        }),
        _ => None,
    }
}

/// Returns the pairwise entrypoint for a test-selected backend.
pub(in crate::simd) fn pairwise_entry(
    backend: dispatch::EuclideanBackend,
) -> Option<EuclideanKernel> {
    backend_kernels(backend, &dispatch::enabled_backends()).map(|kernels| kernels.pairwise)
}

/// Returns the query-to-points entrypoint for a test-selected backend.
pub(in crate::simd) fn query_points_entry(
    backend: dispatch::EuclideanBackend,
) -> Option<EuclideanQueryPointsKernel> {
    backend_kernels(backend, &dispatch::enabled_backends()).map(|kernels| kernels.query_points)
}

/// Every backend, whether or not this target compiles it.
const ALL_BACKENDS: [dispatch::EuclideanBackend; 5] = [
    dispatch::EuclideanBackend::Scalar,
    dispatch::EuclideanBackend::Avx2,
    dispatch::EuclideanBackend::Avx512,
    dispatch::EuclideanBackend::Neon,
    dispatch::EuclideanBackend::PortableSimd,
];

/// An empty enabled set stands for a host that lacks the backend, so the
/// refusal is tested the same way on every machine. The scalar kernels exist in
/// every build, so dropping the check fails this everywhere.
#[test]
fn the_resolver_refuses_a_backend_the_host_lacks() {
    for backend in ALL_BACKENDS {
        assert!(backend_kernels(backend, &[]).is_none(), "{backend:?}");
    }
}

#[test]
fn test_entry_points_exist_only_for_enabled_backends() {
    let enabled = dispatch::enabled_backends();
    for backend in ALL_BACKENDS {
        let expected = enabled.contains(&backend);
        assert_eq!(pairwise_entry(backend).is_some(), expected, "{backend:?}");
        assert_eq!(
            query_points_entry(backend).is_some(),
            expected,
            "{backend:?}"
        );
    }
}
