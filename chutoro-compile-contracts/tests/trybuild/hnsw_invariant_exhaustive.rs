//! Compile-fail fixture: `HnswInvariant` cannot be matched exhaustively.

use chutoro_core::HnswInvariant;

fn describe(value: HnswInvariant) -> &'static str {
    match value {
        HnswInvariant::LayerConsistency => "known",
        HnswInvariant::DegreeBounds => "known",
        HnswInvariant::Reachability => "known",
        HnswInvariant::BidirectionalLinks => "known",
        HnswInvariant::NeighbourIntegrity => "known",
        HnswInvariant::MaximalEntry => "known",
        HnswInvariant::BaseReachability => "known",
    }
}

fn main() {
    let _ = describe(HnswInvariant::MaximalEntry);
}
