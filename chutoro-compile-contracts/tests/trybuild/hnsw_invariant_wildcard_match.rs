//! Compile-pass fixture: wildcard arms accept future invariants and violations.

use chutoro_core::{HnswInvariant, HnswInvariantViolation};

fn describe_invariant(invariant: HnswInvariant) -> &'static str {
    match invariant {
        HnswInvariant::BaseReachability => "base reachability",
        _ => "other invariant",
    }
}

fn describe_violation(violation: &HnswInvariantViolation) -> &'static str {
    match violation {
        HnswInvariantViolation::BaseUnreachable { .. } => "base unreachable",
        _ => "other violation",
    }
}

fn main() {
    let [_, _, _, _, _, _, last] = HnswInvariant::all();
    let _ = describe_invariant(last);
    let _ = describe_violation(&HnswInvariantViolation::BaseUnreachable { node: 3 });
}
