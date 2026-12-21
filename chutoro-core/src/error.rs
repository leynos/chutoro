//! Error types for the Chutoro core library.
//!
//! Defines error enums exposed by the public API and a convenient result alias.

use std::{num::NonZeroUsize, sync::Arc};

use thiserror::Error;

use crate::builder::ExecutionStrategy;

/// Define an error-code enum and map its variants to stable strings.
///
/// Each mapping names the error variant's pattern so the generated `code()`
/// can destructure it. A variant may be a unit variant (no pattern), a struct
/// variant (a brace group such as `{ .. }`), or a tuple variant (a
/// parenthesized group such as `(_)`).
///
/// Every generated code enum is `#[non_exhaustive]` and implements `Display`,
/// so routine growth of an error taxonomy does not break downstream exhaustive
/// matches. Each also carries an `ALL` slice listing its variants in
/// declaration order, so tests and documentation checks can enumerate the
/// taxonomy without a hand-maintained list. The expansion names `::core::fmt`
/// by absolute path, so call sites do not need to import `fmt`.
macro_rules! define_error_codes {
    (
        $(#[$enum_meta:meta])*
        enum $CodeTy:ident for $ErrTy:ident {
            $(
                $(#[$variant_meta:meta])*
                $CodeVariant:ident => $ErrVariant:ident
                    $( { $($struct_pattern:tt)* } )?
                    $( ( $($tuple_pattern:tt)* ) )?
                    => $code:expr
            ),+ $(,)?
        }
    ) => {
        $(#[$enum_meta])*
        #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
        #[non_exhaustive]
        pub enum $CodeTy {
            $(
                $(#[$variant_meta])*
                $CodeVariant,
            )+
        }

        impl $CodeTy {
            /// Every variant of this code enum, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$CodeVariant,)+];

            /// Return the stable machine-readable representation of this error code.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$CodeVariant => $code,)+
                }
            }
        }

        impl ::core::fmt::Display for $CodeTy {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl $ErrTy {
            #[doc = concat!(
                "Retrieve the stable [`",
                stringify!($CodeTy),
                "`] for this error."
            )]
            #[must_use]
            pub const fn code(&self) -> $CodeTy {
                match self {
                    $(
                        Self::$ErrVariant
                            $( { $($struct_pattern)* } )?
                            $( ( $($tuple_pattern)* ) )?
                            => $CodeTy::$CodeVariant,
                    )+
                }
            }
        }
    };
}

// Re-exported so the CPU error modules generate their code enums with the same
// contract instead of hand-writing one.
#[cfg(feature = "cpu")]
pub(crate) use define_error_codes;

/// An error produced by [`crate::DataSource`] operations.
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum DataSourceError {
    /// Requested index was outside the source's bounds.
    #[error("index {index} is out of bounds")]
    OutOfBounds {
        /// The requested row that exceeded the source bounds.
        index: usize,
    },
    /// Provided output buffer length did not match number of pairs.
    #[error("output buffer has length {out} but {expected} pairs were given")]
    OutputLengthMismatch {
        /// Caller-provided buffer length.
        out: usize,
        /// Expected number of vector pairs required for the operation.
        expected: usize,
    },
    /// Compared vectors had different dimensions.
    #[error("dimension mismatch: left={left}, right={right}")]
    DimensionMismatch {
        /// Dimensionality of the left-hand vector.
        left: usize,
        /// Dimensionality of the right-hand vector.
        right: usize,
    },
    /// Data source contained no rows.
    #[error("data source contains no rows")]
    EmptyData,
    /// Data source rows must have positive dimension.
    #[error("data source vectors must have positive dimension")]
    ZeroDimension,
    /// Padded storage would exceed the addressable allocation size.
    #[error("packed point layout is too large")]
    PackedLayoutOverflow,
}

define_error_codes! {
    /// Stable codes describing [`DataSourceError`] variants.
    enum DataSourceErrorCode for DataSourceError {
        /// Requested index was outside the source's bounds.
        OutOfBounds => OutOfBounds { .. } => "DATA_SOURCE_OUT_OF_BOUNDS",
        /// Provided output buffer length did not match number of pairs.
        OutputLengthMismatch => OutputLengthMismatch { .. } => "DATA_SOURCE_OUTPUT_LENGTH_MISMATCH",
        /// Compared vectors had different dimensions.
        DimensionMismatch => DimensionMismatch { .. } => "DATA_SOURCE_DIMENSION_MISMATCH",
        /// Data source contained no rows.
        EmptyData => EmptyData => "DATA_SOURCE_EMPTY",
        /// Data source rows must have positive dimension.
        ZeroDimension => ZeroDimension => "DATA_SOURCE_ZERO_DIMENSION",
        /// Packed storage exceeds the addressable allocation size.
        PackedLayoutOverflow => PackedLayoutOverflow => "DATA_SOURCE_PACKED_LAYOUT_OVERFLOW",
    }
}

/// Error type produced when constructing or running [`crate::Chutoro`].
#[non_exhaustive]
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ChutoroError {
    /// Minimum cluster size must be greater than zero.
    #[error("min_cluster_size must be at least 1 (got {got})")]
    InvalidMinClusterSize {
        /// The invalid minimum cluster size supplied by the caller.
        got: usize,
    },
    /// The supplied [`crate::DataSource`] contained no items.
    #[error("data source `{data_source}` contains no items")]
    EmptySource {
        /// Identifier for the empty data source.
        data_source: Arc<str>,
    },
    /// The [`crate::DataSource`] did not contain enough items for the configured
    /// `min_cluster_size`.
    #[error(
        "data source `{data_source}` has {items} items but min_cluster_size requires {min_cluster_size}"
    )]
    InsufficientItems {
        /// Identifier for the data source that lacked sufficient items.
        data_source: Arc<str>,
        /// Number of items available in the data source.
        items: usize,
        /// Minimum cluster size required by the algorithm.
        min_cluster_size: NonZeroUsize,
    },
    /// The requested execution strategy is unavailable in the current build.
    #[error("the requested execution strategy {requested:?} is not available in this build")]
    BackendUnavailable {
        /// Strategy that could not be satisfied by the current build.
        requested: ExecutionStrategy,
    },
    /// A [`crate::DataSource`] operation failed while running the algorithm.
    #[error("data source `{data_source}` failed: {error}")]
    DataSource {
        /// Identifier for the data source that produced the error.
        data_source: Arc<str>,
        #[source]
        /// Underlying data source error bubbled up by the algorithm.
        error: DataSourceError,
    },
    /// CPU HNSW construction/search failed.
    #[error("cpu hnsw failed ({code}): {message}")]
    CpuHnswFailure {
        /// Underlying HNSW error code for diagnostic purposes.
        code: Arc<str>,
        /// Human-readable description of the failure.
        message: Arc<str>,
    },
    /// CPU MST construction failed.
    #[error("cpu mst failed ({code}): {message}")]
    CpuMstFailure {
        /// Underlying MST error code for diagnostic purposes.
        code: Arc<str>,
        /// Human-readable description of the failure.
        message: Arc<str>,
    },
    /// CPU hierarchy extraction failed.
    #[error("cpu hierarchy failed ({code}): {message}")]
    CpuHierarchyFailure {
        /// Underlying hierarchy error code for diagnostic purposes.
        code: Arc<str>,
        /// Human-readable description of the failure.
        message: Arc<str>,
    },
    /// Estimated memory exceeds the configured limit.
    #[error(
        "estimated memory for {point_count} points from `{data_source}` \
         is {estimated_display}, which exceeds the configured limit of \
         {limit_display}"
    )]
    MemoryLimitExceeded {
        /// Identifier for the data source.
        data_source: Arc<str>,
        /// Number of points in the data source.
        point_count: usize,
        /// Estimated peak memory in bytes.
        estimated_bytes: u64,
        /// Configured memory limit in bytes.
        max_bytes: u64,
        /// Human-readable estimated memory (e.g., "2.4 GiB").
        estimated_display: Arc<str>,
        /// Human-readable limit (e.g., "1.0 GiB").
        limit_display: Arc<str>,
    },
}

define_error_codes! {
    /// Stable codes describing [`ChutoroError`] variants.
    enum ChutoroErrorCode for ChutoroError {
        /// Minimum cluster size must be greater than zero.
        InvalidMinClusterSize => InvalidMinClusterSize { .. } => "CHUTORO_INVALID_MIN_CLUSTER_SIZE",
        /// The supplied [`crate::DataSource`] contained no items.
        EmptySource => EmptySource { .. } => "CHUTORO_EMPTY_SOURCE",
        /// The [`crate::DataSource`] did not contain enough items for the configured
        /// minimum cluster size.
        InsufficientItems => InsufficientItems { .. } => "CHUTORO_INSUFFICIENT_ITEMS",
        /// The requested execution strategy is unavailable in the current build.
        BackendUnavailable => BackendUnavailable { .. } => "CHUTORO_BACKEND_UNAVAILABLE",
        /// A [`crate::DataSource`] operation failed while running the algorithm.
        DataSourceFailure => DataSource { .. } => "CHUTORO_DATA_SOURCE_FAILURE",
        /// CPU HNSW construction/search failed.
        CpuHnswFailure => CpuHnswFailure { .. } => "CHUTORO_CPU_HNSW_FAILURE",
        /// CPU MST construction failed.
        CpuMstFailure => CpuMstFailure { .. } => "CHUTORO_CPU_MST_FAILURE",
        /// CPU hierarchy extraction failed.
        CpuHierarchyFailure => CpuHierarchyFailure { .. } => "CHUTORO_CPU_HIERARCHY_FAILURE",
        /// Estimated memory exceeds the configured limit.
        MemoryLimitExceeded => MemoryLimitExceeded { .. } => "CHUTORO_MEMORY_LIMIT_EXCEEDED",
    }
}

impl ChutoroError {
    /// Retrieve the inner [`DataSourceErrorCode`] when the error originated in a [`crate::DataSource`].
    #[must_use]
    pub const fn data_source_code(&self) -> Option<DataSourceErrorCode> {
        match self {
            Self::DataSource { error, .. } => Some(error.code()),
            _ => None,
        }
    }
}

/// Convenient alias for results returned by the core API.
pub type Result<T> = core::result::Result<T, ChutoroError>;
