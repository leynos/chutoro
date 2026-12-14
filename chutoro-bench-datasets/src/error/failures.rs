//! Second-tier failure payloads for the transfer and archive stages.
//!
//! [`RecipeError`](super::RecipeError) boxes each of these enums behind its own
//! 8-byte pointer, so the concrete variants Stages B (resumable transfer) and
//! C (archive extraction) add cannot enlarge the top-level error past its fixed
//! size budget. The enums begin empty: an empty enum is uninhabited, so no
//! value can be constructed until a stage adds a real variant, and each
//! [`FailureClass`](super::FailureClass) mapping in
//! [`RecipeError::class`](super::RecipeError::class) is a total function over an
//! empty domain until then.

use std::fmt;

use super::FailureClass;

/// Declare an uninhabited second-tier failure enum.
///
/// The macro emits the type, its manual [`fmt::Display`] and
/// [`std::error::Error`] implementations (an empty enum cannot use `thiserror`'s
/// derive, which requires a `#[error(...)]` attribute on a variant), and an
/// inherent `class` that is a total function over no values.
macro_rules! declared_failure {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        ///
        /// The enum has no variants yet; later stages add them. It is
        /// `#[non_exhaustive]` so those additions stay source-compatible for
        /// downstream matchers once the type is inhabited.
        #[non_exhaustive]
        #[derive(Clone, Debug, Eq, PartialEq)]
        pub enum $name {}

        impl $name {
            /// Classify this failure, which cannot currently exist.
            ///
            /// A total function over the empty domain: once a variant is
            /// added, this match must classify it or fail to compile, which is
            /// the point of the declared-but-empty shape. Visible to the
            /// parent module so [`RecipeError::class`](super::RecipeError::class)
            /// can delegate to it.
            pub(super) const fn class(&self) -> FailureClass {
                match *self {}
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, _formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                match *self {}
            }
        }

        impl std::error::Error for $name {}
    };
}

declared_failure!(
    TransferFailure,
    "Failure raised by the resumable transfer path (Stages B)."
);
declared_failure!(
    ArchiveFailure,
    "Failure raised by archive extraction (Stage C)."
);

// Second-tier budgets. Each is boxed inside `RecipeError`, so its own size is
// free to grow to the `clippy::result_large_err` default of 128 bytes; these
// assertions bound the headroom rather than leaving it unmeasured, and a
// variant that blows the bound fails the build instead of silently generating
// oversized second-tier `Result`s.
const _: () = assert!(std::mem::size_of::<TransferFailure>() <= 128);
const _: () = assert!(std::mem::size_of::<ArchiveFailure>() <= 128);

// `RecipeError` boxes each payload as `dyn Error + Send + Sync`, so every
// payload must satisfy the same bounds as any other boxed source.
const _: fn() = || {
    const fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    assert_send_sync_static::<super::CleanupFailure>();
    assert_send_sync_static::<TransferFailure>();
    assert_send_sync_static::<ArchiveFailure>();
};
