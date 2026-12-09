//! Compile-pass contract: the testing-gated dense benchmark fixtures are usable.

use chutoro_providers_dense::testing::{
    PackedQueryBatch, provider_from_rows, selected_backend_name,
};

fn main() {
    let values = vec![0.0, 0.0, 3.0, 4.0];
    let provider = provider_from_rows("fixture", 2, 2, values.clone()).expect("valid shape");
    assert_eq!(provider.dimension(), 2);

    let batch = PackedQueryBatch::new(&values, 2, 2, &[1]).expect("valid shape");
    let mut out = vec![0.0_f32; batch.point_count()];
    batch.score(&[0.0, 0.0], &mut out).expect("matching buffers");
    assert_eq!(batch.dimension(), 2);
    assert!(
        ["scalar", "avx2", "avx512", "neon", "portable_simd"]
            .contains(&selected_backend_name())
    );
}