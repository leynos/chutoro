//! Fresh-consumer canary: use the public API as a new dependant would.

/// Run by the consumer check: compiling and linking the calls is the point.
fn main() {
    // Naming the entry point links the library without running a command.
    let _ = chutoro_cli::cli::run_cli;
}
