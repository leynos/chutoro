//! Fresh-consumer canary: use the public API as a new dependant would.

/// Run by the consumer check: compiling against the public path is the point.
fn main() {
    // A provider needs Arrow or Parquet input, so this only names a method.
    let _ = chutoro_providers_dense::DenseMatrixProvider::dimension;
}
