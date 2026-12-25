#!/usr/bin/env bash
# Exercise a published release as a reader would, from crates.io alone.
#
# The consumer crate lives outside the repository, so it sees none of its
# Cargo configuration and no path dependency. Representative README and
# users'-guide examples are compiled and run against the exact published
# libraries, the exact CLI is installed from the registry, and the documented
# text-cluster commands are replayed against that binary.
#
# The same examples are then checked, and the CLI installed again, with the
# minimum Rust version the workspace declares. A consumer does not inherit this
# repository's lockfile, so only a fresh resolution shows what a reader on that
# compiler gets.
#
# Given a candidate directory of packaged `.crate` archives as well, only the
# documented Rust examples are built and run, against the unpacked archives.
# That needs nothing published, so it runs before the upload.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: consumer-smoke.sh <version> [candidate-directory]" >&2
    exit 2
fi
version=$1
candidate=${2:-}
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
helper="$repo_root/scripts/release/release_consumer.py"
# The consumer lives outside the checkout, where rustup cannot see the
# repository's rust-toolchain.toml. Pin the active toolchain explicitly.
toolchain=$(cd "$repo_root" && rustup show active-toolchain)
toolchain=${toolchain%% *}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
consumer="$work/consumer"

run_helper() {
    uv run --no-project --python 3.14 "$helper" "$@"
}

# Read before anything is built, so an unreadable floor fails at once.
floor=$(run_helper floor --repository-root "$repo_root")

run_helper materialize \
    --version "$version" --repository-root "$repo_root" --destination "$consumer"

# A candidate is not on crates.io, so point Cargo at its unpacked archives from
# the command line. The consumer manifest keeps no path or patch entry.
origin=crates.io
overrides=()
if [[ -n $candidate ]]; then
    origin="the packaged candidate"
    mkdir "$work/candidate"
    libraries=$(run_helper libraries)
    for crate in $libraries; do
        tar -xzf "$candidate/$crate-$version.crate" -C "$work/candidate"
        unpacked="$work/candidate/$crate-$version"
        if [[ ! -f $unpacked/Cargo.toml ]]; then
            echo "consumer-smoke: $crate-$version.crate does not unpack to $crate-$version/" >&2
            exit 1
        fi
        overrides+=(--config "patch.crates-io.$crate.path=\"$unpacked\"")
    done
fi

while IFS= read -r example; do
    (
        cd "$consumer"
        cargo "+$toolchain" run --quiet "${overrides[@]}" --bin "$example"
    )
    echo "consumer-smoke: ran $example against $origin"
done <"$consumer/bins.txt"

if [[ -n $candidate ]]; then
    echo "consumer-smoke: chutoro $version examples built and ran from $origin"
    exit 0
fi

(
    cd "$consumer"
    cargo "+$toolchain" metadata --format-version 1
) >"$work/metadata.json"
run_helper assert-registry \
    --version "$version" --metadata "$work/metadata.json" \
    --manifest "$consumer/Cargo.toml"

(
    cd "$work"
    cargo "+$toolchain" install --version "=$version" --locked \
        --registry crates-io --root "$work/cli" chutoro-cli
)
cli="$work/cli/bin/chutoro-cli"

# Isolate configuration discovery from the runner. The CLI reads
# `$HOME/.chutoro.toml`, the XDG configuration tree, `./.chutoro.toml`, and
# `CHUTORO_CMDS_*`; a runner or caller with any of those set could change the
# documented output. The remaining environment is inherited so the command
# still sees its normal inputs.
cli_home="$work/home"
cli_xdg="$work/xdg"
cli_xdg_dirs="$work/xdg-dirs"
mkdir -p "$cli_home" "$cli_xdg" "$cli_xdg_dirs"
run_cli() {
    env -u CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE \
        -u CHUTORO_CMDS_RUN_MAX_BYTES \
        -u CHUTORO_CMDS_TEXT_NAME \
        -u CHUTORO_CMDS_PARQUET_NAME \
        HOME="$cli_home" \
        XDG_CONFIG_HOME="$cli_xdg" \
        XDG_CONFIG_DIRS="$cli_xdg_dirs" \
        "$cli" "$@"
}

run_cli --help >/dev/null
echo "consumer-smoke: installed chutoro-cli $version from crates.io"

for case_dir in "$consumer"/cli/*; do
    name=$(basename "$case_dir")
    (
        cd "$work"
        cp "$case_dir/corpus.txt" "$(cat "$case_dir/file.txt")"
        mapfile -t arguments <"$case_dir/arguments.txt"
        run_cli "${arguments[@]}" >"$work/actual.txt"
        diff -u "$case_dir/expected.txt" "$work/actual.txt"
    )
    echo "consumer-smoke: $name printed the documented output"
done

rustup toolchain install "$floor" --profile minimal --no-self-update

# Resolver 3 prefers dependency versions that declare support for the floor.
# Resolver 2 takes the newest compatible versions whatever they declare, so it
# is the control that shows what resolver 3 would otherwise hide.
check_floor() {
    local resolver=$1 policy=fallback
    local directory="$work/floor-resolver$1"
    if [[ $resolver == 2 ]]; then
        policy=allow
    fi
    run_helper materialize \
        --version "$version" --repository-root "$repo_root" \
        --destination "$directory" --floor-resolver "$resolver" &&
        (
            cd "$directory" &&
                CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=$policy \
                    cargo "+$floor" check --bins
        )
}

floor_failures=0
# Run and report every floor check, so one failure does not hide another.
report_floor() {
    local label=$1
    shift
    if "$@"; then
        echo "consumer-smoke: Rust $floor $label: passed"
    else
        echo "consumer-smoke: Rust $floor $label: FAILED"
        floor_failures=$((floor_failures + 1))
    fi
}

install_floor_cli() {
    (
        cd "$work" &&
            cargo "+$floor" install --version "=$version" --locked \
                --registry crates-io --root "$work/cli-floor" chutoro-cli
    )
}

for resolver in 3 2; do
    report_floor "examples with resolver $resolver" check_floor "$resolver"
done
report_floor "install of chutoro-cli $version" install_floor_cli
if ((floor_failures > 0)); then
    echo "consumer-smoke: $floor_failures check(s) failed on Rust $floor" >&2
    exit 1
fi

echo "consumer-smoke: chutoro $version built and ran from crates.io alone"
