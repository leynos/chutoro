//! Fresh-consumer canary: use the public API as a new dependant would.

/// Run by the consumer check: compiling against the public path is the point.
fn main() {
    // Naming the entry point checks its public path without running a command.
    let _ = chutoro_cli::cli::run_cli;
}
