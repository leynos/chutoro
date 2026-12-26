#!/usr/bin/env bash
# Run the weekly HNSW mutation property as 25 replayable batches of 1,000 cases.
#
# Called by the "Run property suite" step of `property-tests-weekly` in
# `.github/workflows/property-tests.yml`, under `timeout ... 1800s`.
#
# Each batch logs its seed, records its cases in `<record root>/batch-N` and
# prints a summary line, which is partial if the batch fails or is terminated.
# `active_s` is the time spent in a case that had not finished. `overhead_s` is
# the wall time left after all case time: input generation, forking and process
# start-up (and, in the first batch, any build). The record root is
# `CHUTORO_HNSW_CASE_RECORD_DIR`, by default `/tmp/property-hnsw-cases`.
#
# Replay the first case that failed, may have failed or was interrupted, or else
# the last case started, giving an absolute batch directory:
#
#   CHUTORO_HNSW_CASE_RECORD_DIR=/path/to/batch-N cargo test -p chutoro-core \
#     --lib -- --ignored --exact --nocapture \
#     hnsw::tests::property::mutation_property::case_record::tests::replay_last_recorded_case
#
# A replay repeats the recorded input, but cannot guarantee the same graph
# (#570).
set -euo pipefail
export PROPTEST_CASES=1000 PROPTEST_TIMEOUT=10000
export CHUTORO_PBT_FORK=true PROPTEST_FORK=true
export PROPTEST_MAX_SHRINK_TIME=30000
test_name=hnsw::tests::property::tests::hnsw_mutations_preserve_invariants_proptest
# Cargo runs tests from the package directory, so the path must be absolute.
record_root=$(realpath -m -- "${CHUTORO_HNSW_CASE_RECORD_DIR:-/tmp/property-hnsw-cases}")
summary_script="$(dirname -- "${BASH_SOURCE[0]}")/hnsw_batch_summary.py"
# Non-empty only while a batch is running and has no summary yet.
batch_dir=""
runner=""

summarize() {
    python3 "$summary_script" "$1" "$batch" "$batch_dir" "$batch_started" ||
        echo "summary unavailable batch=$batch"
}

summarize_unfinished() {
    if [[ -n "$batch_dir" ]]; then
        summarize incomplete
        batch_dir=""
    fi
}

# `timeout` sends SIGKILL to the process group only while this script lives.
# Keep waiting for the runner, so that one which ignores TERM is still killed.
on_term() {
    summarize_unfinished
    if [[ -n "$runner" ]]; then
        wait "$runner" || true
    fi
    exit 143
}

on_exit() {
    local status=$?
    summarize_unfinished
    exit "$status"
}
trap on_exit EXIT
trap on_term TERM

for batch in {1..25}; do
    export PROPTEST_RNG_SEED=$((0x600D5EEDC0470207 + batch - 1))
    export CHUTORO_HNSW_CASE_RECORD_DIR="$record_root/batch-$batch"
    mkdir -p -- "$CHUTORO_HNSW_CASE_RECORD_DIR"
    rm -f -- "$CHUTORO_HNSW_CASE_RECORD_DIR"/{last-case.json,phases.log,cases.jsonl}
    rm -f -- "$CHUTORO_HNSW_CASE_RECORD_DIR"/{failure-seen,first-failure.json,first-failure-phases.log}
    batch_dir=$CHUTORO_HNSW_CASE_RECORD_DIR batch_started=$EPOCHREALTIME
    echo "starting batch=$batch cases=$PROPTEST_CASES seed=$PROPTEST_RNG_SEED elapsed=$SECONDS"
    # Waiting on a background job lets the TERM trap run at once; a foreground
    # command would defer it until SIGKILL.
    cargo nextest run --profile ci -p chutoro-core -E "test(=$test_name)" &
    runner=$!
    wait "$runner"
    summarize completed
    batch_dir=""
    echo "completed batch=$batch elapsed=$SECONDS"
done
