//! Compile-pass fixture: a wildcard arm accepts future distance errors.

use chutoro_core::DistanceError;

fn describe(error: &DistanceError) -> &'static str {
    match error {
        DistanceError::DistanceOverflow => "distance overflow",
        _ => "other distance failure",
    }
}

fn main() {
    let _ = describe(&DistanceError::DistanceOverflow);
}
