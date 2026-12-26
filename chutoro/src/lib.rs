//! FISHDBC density-based clustering over pluggable distance sources.
//!
//! This crate is the single dependency for Chutoro. It re-exports the public
//! API of [`chutoro-core`](chutoro_core) at its root, and offers the bundled
//! data sources behind optional features. It adds no behaviour of its own, so
//! a type imported from here is the same type as the one in `chutoro-core`.
//!
//! # Features
//!
//! | Feature   | Default | Effect                                                             |
//! | --------- | ------- | ------------------------------------------------------------------ |
//! | `cpu`     | Yes     | The CPU backend, sessions, and the HNSW, MST, and hierarchy types. |
//! | `metrics` | No      | Emits metrics through the `metrics` crate.                         |
//! | `gpu`     | No      | Lets `GpuPreferred` pass `build`; no GPU backend exists yet.       |
//! | `dense`   | No      | `chutoro::dense`, Parquet and Arrow `f32` vectors.                 |
//! | `text`    | No      | `chutoro::text`, UTF-8 text compared by Levenshtein distance.      |
//!
//! `cpu`, `metrics`, and `gpu` forward to the `chutoro-core` features of the
//! same names, so `default-features = false` turns off the CPU backend here as
//! it does there.
//!
//! `dense` enables `chutoro-providers-dense` with that crate's default
//! features, which compile its AVX2, AVX-512, and NEON kernels. The facade does
//! not forward the provider's own features. To enable `nightly_portable_simd`
//! or `testing`, also depend on `chutoro-providers-dense`; to leave a SIMD
//! kernel out, depend on `chutoro-core` and the provider directly instead of
//! on this crate.
//!
//! # Example
//!
//! Tell Chutoro how far apart the items are by implementing [`DataSource`],
//! then build a [`Chutoro`] with [`ChutoroBuilder`] and run it:
//!
//! ```
//! use chutoro::{ChutoroBuilder, ChutoroError, DataSource, DataSourceError};
//!
//! /// Readings along one axis; distance is the gap between two readings.
//! struct Readings(Vec<f32>);
//!
//! impl DataSource for Readings {
//!     fn len(&self) -> usize { self.0.len() }
//!     fn name(&self) -> &str { "readings" }
//!     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
//!         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
//!         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
//!         Ok((a - b).abs())
//!     }
//! }
//!
//! fn main() -> Result<(), ChutoroError> {
//!     let readings = Readings(vec![1.0, 1.1, 1.2, 1.3, 8.0, 8.1, 8.2, 8.3]);
//!
//!     let chutoro = ChutoroBuilder::new().with_min_cluster_size(3).build()?;
//!     let result = chutoro.run(&readings)?;
//!
//!     assert_eq!(result.cluster_count(), 2);
//!     Ok(())
//! }
//! ```

pub use chutoro_core::*;

/// Dense `f32` vector data source; requires the `dense` feature.
///
/// This is `chutoro-providers-dense` under a shorter path.
///
/// # Examples
///
/// ```
/// use chutoro::{DataSource, dense::DenseMatrixProvider};
///
/// fn name_of(points: &DenseMatrixProvider) -> &str { points.name() }
/// ```
#[cfg(feature = "dense")]
pub use chutoro_providers_dense as dense;

/// UTF-8 text data source; requires the `text` feature.
///
/// This is `chutoro-providers-text` under a shorter path.
///
/// # Examples
///
/// ```
/// use chutoro::{DataSource, text::TextProvider};
///
/// fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let fruit = TextProvider::new("fruit", vec!["pear".into(), "peer".into()])?;
///     assert_eq!(fruit.distance(0, 1)?, 1.0);
///     Ok(())
/// }
/// ```
#[cfg(feature = "text")]
pub use chutoro_providers_text as text;

/// Compiles and runs the Rust examples in this crate's README, the copy of the
/// repository README that `lading bump` adopts for the crates.io page.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
