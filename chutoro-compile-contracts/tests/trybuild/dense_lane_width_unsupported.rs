//! Compile-fail fixture: a width that splits a packed stride is rejected.

use chutoro_providers_dense::testing::require_aligned_lane_width;

fn main() {
    require_aligned_lane_width::<3>();
}
