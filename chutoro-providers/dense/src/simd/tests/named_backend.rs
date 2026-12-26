//! Shows that a build which names its backend really selects it.
//!
//! The Miri lane enables one target feature per run and names the backend it
//! expects in `CHUTORO_EXPECTED_SIMD_BACKEND` at compile time. Without this, a
//! lost compiler flag would leave the run passing while it tested only the
//! scalar kernels.

use super::*;

/// Under Miri the name is mandatory: a run without one does not compile.
#[cfg(miri)]
const EXPECTED: Option<&str> = Some(env!(
    "CHUTORO_EXPECTED_SIMD_BACKEND",
    "a Miri run must name the backend it covers"
));
#[cfg(not(miri))]
const EXPECTED: Option<&str> = option_env!("CHUTORO_EXPECTED_SIMD_BACKEND");

#[test]
fn the_selected_backend_is_the_one_the_build_names() {
    if let Some(expected) = EXPECTED {
        assert_eq!(selected_backend_name(), expected);
        assert!(dispatch::enabled_backends().contains(&dispatch::euclidean_backend()));
    }
}
