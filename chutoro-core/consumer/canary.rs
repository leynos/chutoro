//! Fresh-consumer canary: use the public API as a new dependant would.

fn main() {
    let result = chutoro_core::ChutoroBuilder::new().build();
    assert!(result.is_ok(), "the default builder must build: {result:?}");
}
