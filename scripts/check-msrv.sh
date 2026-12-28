#!/usr/bin/env bash
# Prove that the Rust version the manifest declares still compiles the
# published crates.
#
# The version comes from `rust-version` in the workspace manifest, so there is
# no second copy to drift. The check is a `cargo check` of the libraries and
# binaries a consumer receives from crates.io, never a build or a test run: the
# pinned nightly already builds and tests everything (concordat RT-026).
# Development-only targets stay out because their dependencies may need a newer
# compiler than the published crates do.

set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
msrv=$(sed -n 's/^rust-version *= *"\(.*\)"$/\1/p' "$repo_root/Cargo.toml")
if [[ -z $msrv ]]; then
    echo "msrv: Cargo.toml declares no rust-version" >&2
    exit 1
fi

# A separate target directory, so these artefacts cannot displace the pinned
# nightly's.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$repo_root/target/msrv}"

echo "==> Installing Rust $msrv"
rustup toolchain install "$msrv" --profile minimal --no-self-update

echo "==> Checking the published crates on Rust $msrv from the lock file"
# `.cargo/config.toml` passes `-Zthreads`, which a stable compiler rejects.
# Assigning RUSTFLAGS displaces every configured source, and a blank value
# clears them. Cargo ranks CARGO_ENCODED_RUSTFLAGS above RUSTFLAGS, so a caller
# that exports it would still hand the nightly flag to the stable compiler;
# `env -u` removes it for this invocation only.
(
    cd "$repo_root"
    env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS=" " \
        cargo "+$msrv" check --locked --lib --bins \
        -p chutoro-core -p chutoro-providers-dense -p chutoro-providers-text \
        -p chutoro -p chutoro-cli \
        --features chutoro/dense,chutoro/text
    # Features unify across the packages of one command, so the facade's own
    # combinations are checked alone: its defaults, none, and each provider.
    for selection in "" --no-default-features "--features dense" \
        "--features text" --all-features; do
        read -ra flags <<<"$selection"
        env -u CARGO_ENCODED_RUSTFLAGS RUSTFLAGS=" " \
            cargo "+$msrv" check --locked --lib -p chutoro "${flags[@]}"
    done
)

echo "==> Rust $msrv compiles the published crates"
