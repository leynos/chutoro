//! Dense providers for f32 vectors backed by contiguous storage.
//!
//! The `simd_avx2`, `simd_avx512` and `simd_neon` features compile the native
//! kernels, which hold the crate's only unsafe Rust. With all three disabled
//! the whole crate forbids unsafe Rust and uses the safe kernels.
#![cfg_attr(
    not(any(feature = "simd_avx2", feature = "simd_avx512", feature = "simd_neon")),
    forbid(unsafe_code)
)]
#![cfg_attr(
    all(feature = "nightly_portable_simd", nightly),
    feature(portable_simd)
)]

mod errors;
mod ingest;
mod parquet_path;
mod provider;
mod simd;
mod source;

pub use errors::DenseMatrixProviderError;
pub use provider::DenseMatrixProvider;
pub use source::DenseSource;

#[cfg(any(test, feature = "testing"))]
pub mod testing;

#[cfg(test)]
mod tests;
