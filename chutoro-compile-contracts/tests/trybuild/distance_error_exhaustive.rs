//! Compile-fail fixture: `DistanceError` cannot be matched exhaustively.

use chutoro_core::DistanceError;

fn describe(error: &DistanceError) -> &'static str {
    match error {
        DistanceError::ZeroLength => "zero length",
        DistanceError::DimensionMismatch { .. } => "dimension mismatch",
        DistanceError::NonFinite { .. } => "non-finite value",
        DistanceError::ZeroMagnitude { .. } => "zero magnitude",
        DistanceError::DistanceOverflow => "distance overflow",
        DistanceError::InvalidNorm { .. } => "invalid norm",
    }
}

fn main() {
    let _ = describe(&DistanceError::DistanceOverflow);
}
