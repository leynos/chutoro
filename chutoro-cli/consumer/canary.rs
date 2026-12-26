//! Fresh-consumer canary: use the public API as a new dependant would.

fn main() {
    drop(chutoro_cli::cli::run_cli);
}
