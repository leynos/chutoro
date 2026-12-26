//! Compile-fail fixture: `HnswInvariantViolation` cannot be matched exhaustively.

use chutoro_core::HnswInvariantViolation;

fn describe(value: &HnswInvariantViolation) -> &'static str {
    match value {
        HnswInvariantViolation::LayerConsistency { .. } => "known",
        HnswInvariantViolation::DegreeBounds { .. } => "known",
        HnswInvariantViolation::ConfigError { .. } => "known",
        HnswInvariantViolation::MissingEntryPoint => "known",
        HnswInvariantViolation::UnreachableNode { .. } => "known",
        HnswInvariantViolation::SelfLoop { .. } => "known",
        HnswInvariantViolation::DuplicateNeighbour { .. } => "known",
        HnswInvariantViolation::NonMaximalEntry { .. } => "known",
        HnswInvariantViolation::BaseUnreachable { .. } => "known",
        HnswInvariantViolation::MissingBacklink { .. } => "known",
    }
}

fn main() {
    let _ = describe(&HnswInvariantViolation::MissingEntryPoint);
}
