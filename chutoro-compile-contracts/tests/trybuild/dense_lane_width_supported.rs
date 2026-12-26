//! Compile-pass fixture: every register width the kernels use is accepted.

use chutoro_providers_dense::testing::require_aligned_lane_width;

fn main() {
    require_aligned_lane_width::<4>();
    require_aligned_lane_width::<8>();
    require_aligned_lane_width::<16>();
}
