//! Fresh-consumer canary: use the public API as a new dependant would.

fn main() {
    let dimension = chutoro_providers_dense::DenseMatrixProvider::dimension;
    drop(dimension);
}
