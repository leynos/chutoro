//! Compile-fail contract: `PackedQueryBatch` hides its packed view.

use chutoro_providers_dense::testing::PackedQueryBatch;

fn main() {
    let batch = PackedQueryBatch::new(&[0.0; 2], 1, 2, &[0]).expect("valid shape");
    let _view = batch.view;
}