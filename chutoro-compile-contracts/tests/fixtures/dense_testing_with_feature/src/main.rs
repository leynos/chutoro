//! Downstream consumer fixture that imports the opt-in dense test builders.

use chutoro_providers_dense::testing::{
    FixtureError, PackedQueryBatch, build_array, feature_field, provider_from_rows,
    selected_backend_name, write_parquet_with_field,
};

fn main() -> Result<(), FixtureError> {
    let array = build_array(&[[1.0, 2.0]])?;
    let field = feature_field(2, false, false)?;
    let parquet = write_parquet_with_field(field, array)?;
    assert!(!parquet.is_empty());

    let values = vec![0.0, 0.0, 3.0, 4.0];
    let provider = provider_from_rows("fixture", 2, 2, values.clone())?;
    assert_eq!(provider.dimension(), 2);
    let batch = PackedQueryBatch::new(&values, 2, 2, &[1])?;
    let mut out = vec![0.0_f32; batch.point_count()];
    batch.score(&[0.0, 0.0], &mut out)?;
    assert_eq!(batch.dimension(), 2);
    assert!(
        ["scalar", "avx2", "avx512", "neon", "portable_simd"]
            .contains(&selected_backend_name())
    );
    Ok(())
}
