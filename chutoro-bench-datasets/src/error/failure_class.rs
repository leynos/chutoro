//! Coarse failure taxonomy for routing a [`RecipeError`](super::RecipeError).
//!
//! [`FailureClass`] answers one question per failure: should an automated
//! caller retry it, escalate it to an operator, or stop and report a defect?
//! It is deliberately *not* `#[non_exhaustive]`, so adding a class is a compile
//! error at every dispatch site that must then decide what the new class means.
//!
//! The taxonomy is coarser than the fine-grained retry classification that
//! Stages B and C build per adapter: this type classifies a whole
//! [`RecipeError`](super::RecipeError), while an adapter may refine its own
//! transport failures further.

/// Broad category used to decide whether a failure should be retried.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum FailureClass {
    /// A retry may succeed without intervention: contention or a transient
    /// transport fault.
    Transient,
    /// A local resource problem, such as a missing file, a permission error,
    /// or a full disk. Retrying the same operation will not help.
    Local,
    /// The fetched bytes do not satisfy the pinned digest.
    Pin,
    /// The input is unsafe or adversarial, such as an entry that escapes an
    /// extraction root or an archive that would exceed its expansion budget.
    Hostile,
    /// Misuse of the API, a programming defect, or an unclassified failure.
    ///
    /// An unclassified failure is a `Contract` failure on purpose: a default
    /// of `Transient` would silently retry a defect until the retry schedule
    /// ran out.
    Contract,
}

impl FailureClass {
    /// Report whether a failure of this class is worth retrying automatically.
    ///
    /// Only [`FailureClass::Transient`] is retryable. Every other class either
    /// needs an operator, a changed pin, or a code fix.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_bench_datasets::FailureClass;
    ///
    /// assert!(FailureClass::Transient.is_retryable());
    /// assert!(!FailureClass::Pin.is_retryable());
    /// ```
    #[must_use]
    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::Transient)
    }
}
