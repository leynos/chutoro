//! Steps of one mutation case, and the observer told of each one.
//!
//! The mutation property reports its progress here and knows nothing of who
//! listens, so it does not depend on the case record.

use std::fmt;

use proptest::test_runner::TestCaseError;

/// A step of one case, reported as it is entered.
#[derive(Clone, Copy)]
pub(super) enum Phase {
    Build,
    BootstrapInvariants,
    Operation(usize),
    Invariants(usize),
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build => f.write_str("build"),
            Self::BootstrapInvariants => f.write_str("invariants bootstrap"),
            Self::Operation(step) => write!(f, "operation {step}"),
            Self::Invariants(step) => write!(f, "invariants {step}"),
        }
    }
}

/// Told of each phase that a case enters.
///
/// An error fails the case. That is deliberate: a weekly run whose evidence
/// cannot be written must not pass as though it had been recorded.
pub(super) trait PhaseObserver {
    fn enter(&self, phase: Phase) -> Result<(), TestCaseError>;
}

/// Ignores every phase. A replay uses it, so it cannot change the record.
pub(super) struct Unobserved;

impl PhaseObserver for Unobserved {
    fn enter(&self, _phase: Phase) -> Result<(), TestCaseError> {
        Ok(())
    }
}
