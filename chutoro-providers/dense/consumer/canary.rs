//! Fresh-consumer canary: use the public API as a new dependant would.

/// Run by the consumer check: compiling and linking the calls is the point.
fn main() {
    let dimension = chutoro_providers_dense::DenseMatrixProvider::dimension;
    drop(dimension);
}
