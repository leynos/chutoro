#!/usr/bin/env bash
# Keep the last started batch replayable even if nextest or its child hangs.
set -euo pipefail
export PROPTEST_CASES=1000 PROGTEST_CASES=1000 PROPTEST_TIMEOUT=10000
export CHUTORO_PBT_FORK=true PROPTEST_FORK=true
export PROPTEST_MAX_SHRINK_TIME=30000
test_name=hnsw::tests::property::tests::hnsw_mutations_preserve_invariants_proptest
for batch in {1..25}; do
    export PROPTEST_RNG_SEED=$((0x600D5EEDC0470207 + batch - 1))
    echo "starting batch=$batch cases=$PROPTEST_CASES seed=$PROPTEST_RNG_SEED elapsed=$SECONDS"
    cargo nextest run --profile ci -p chutoro-core -E "test(=$test_name)"
    echo "completed batch=$batch elapsed=$SECONDS"
done
