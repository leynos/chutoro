#!/usr/bin/env bash
# Exercise a published release as a reader would, from crates.io alone.
#
# The consumer crate lives outside the repository, so it sees none of its
# Cargo configuration and no path dependency. Representative README and
# users'-guide examples are compiled and run against the exact published
# libraries, the exact CLI is installed from the registry, and the documented
# text-cluster commands are replayed against that binary.

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: consumer-smoke.sh <version>" >&2
    exit 2
fi
version=$1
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

run_helper materialize \
    --version "$version" --repository-root "$repo_root" --destination "$consumer"

while IFS= read -r example; do
    (
        cd "$consumer"
        cargo "+$toolchain" run --quiet --bin "$example"
    )
    echo "consumer-smoke: ran $example against crates.io"
done <"$consumer/bins.txt"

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

echo "consumer-smoke: chutoro $version built and ran from crates.io alone"
