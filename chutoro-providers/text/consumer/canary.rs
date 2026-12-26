//! Fresh-consumer canary: use the public API as a new dependant would.

/// Run by the consumer check: compiling and linking the calls is the point.
fn main() {
    let result = chutoro_providers_text::TextProvider::new("canary", vec!["one".to_owned()]);
    assert!(result.is_ok(), "one line must make a provider: {result:?}");
}
