#!/usr/bin/env bash
#
# Sample peak memory and disk use, and the minimum free disk, during a CI job.
#
# Right-sizing a runner needs figures the job does not otherwise report: how
# much memory and disk it actually used at its peak, and how close it came to
# filling the volume. Both belong to the shape, not to the workload: Cargo
# scales parallelism with the processor count, so a peak measured on one shape
# does not transfer to another. Sample on the shape you intend to use.
#
# Usage:
#   ci-resource-sampler.sh start    # begin sampling in the background
#   ci-resource-sampler.sh report   # stop, print the peaks, write the summary
#
# This entrypoint owns the state layout and dispatch; the reading and gap
# codes live in `lib/ci-resource-sampler-readings.sh`, the report action in
# `lib/ci-resource-sampler-report.sh`, and the process lifecycle in
# `lib/ci-resource-sampler-process.sh`. The script belongs to
# `build-test` and `coverage-upload`: a job may call it only when its shape is
# a sizing decision, and the benchmark jobs must not.
#
# The sampler wakes every SAMPLER_INTERVAL_SECONDS (default 15) and shells out,
# which is negligible for a compile job and unacceptable for one whose output
# is a timing. Do not run it on a benchmark job.
#
# `report` runs with `if: always()`, because a job killed by its shape is
# exactly the job whose peak decides the next move. It writes to the log and
# to GITHUB_STEP_SUMMARY, and it does not fail the step: a missing measurement
# is a gap in the evidence, not a defect in the code under test.
#
# Test seams: SAMPLER_MEMINFO points the memory reading at another file and
# SAMPLER_DF names the df command, so a contract test can drive known readings
# through the real sampler. SAMPLER_STATE_ROOT and GITHUB_JOB isolate one
# job's state and process from every other job's, and SAMPLER_GAP_MARKER asks
# the loop to mark each failed sample for a test.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/ci-resource-sampler-readings.sh
source "${ROOT_DIR}/lib/ci-resource-sampler-readings.sh"
# shellcheck source=scripts/lib/ci-resource-sampler-process.sh
source "${ROOT_DIR}/lib/ci-resource-sampler-process.sh"
# shellcheck source=scripts/lib/ci-resource-sampler-report.sh
source "${ROOT_DIR}/lib/ci-resource-sampler-report.sh"

STATE_ROOT="${SAMPLER_STATE_ROOT:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/ci-resource-sampler-${UID}}"
JOB_STATE_DIR="${STATE_ROOT}/${GITHUB_JOB:-local}"
PEAK_FILE="${JOB_STATE_DIR}/peak-memory-kib"
# The disk peak and the capacity it was measured against are one record:
# written together, they cannot describe different samples.
DISK_PEAK_FILE="${JOB_STATE_DIR}/peak-disk"
FREE_FILE="${JOB_STATE_DIR}/min-free-kib"
# The gap count and how much of the shutdown transfer it already includes are
# one record: merged together, a crash before the transfer is removed cannot
# count its gaps twice.
GAPS_FILE="${JOB_STATE_DIR}/incomplete-samples"
COMPLETE_FILE="${JOB_STATE_DIR}/complete-samples"
LOWER_BOUND_FILE="${JOB_STATE_DIR}/incomplete-lower-bound"
LOWER_BOUND_ROOT_FILE="${STATE_ROOT}/incomplete-lower-bound-${GITHUB_JOB:-local}"
PENDING_TRANSFER_FILE="${STATE_ROOT}/incomplete-pending-${GITHUB_JOB:-local}"
PID_FILE="${JOB_STATE_DIR}/sampler.pid"
STOP_PIPE="${JOB_STATE_DIR}/sampler.stop"
STOPPED_FILE="${JOB_STATE_DIR}/sampler.stopped"
READY_FILE="${JOB_STATE_DIR}/sampler.ready"
UNCONFIRMED_FILE="${JOB_STATE_DIR}/sampler.unconfirmed"
LOG_FILE="${JOB_STATE_DIR}/sampler.log"
MEMINFO="${SAMPLER_MEMINFO:-/proc/meminfo}"
DF_COMMAND="${SAMPLER_DF:-df}"
INTERVAL="${SAMPLER_INTERVAL_SECONDS:-15}"
STOP_TIMEOUT="${SAMPLER_STOP_TIMEOUT_SECONDS:-15}"
# Test seam: a contract can ask for a marker when a background sample
# records a gap.
GAP_MARKER="${SAMPLER_GAP_MARKER:-}"

# A value no real volume can exceed, so the first sample always wins the
# minimum.
FREE_DISK_SEED_KIB="$((1 << 60))"

# Gaps that could not be persisted yet, for example because the disk filled.
# The loop keeps them in memory and retries on every sample; the report adds
# any pending count to what it reads, so a persistence failure still surfaces.
PENDING_GAPS=0
GAPS=0
GAPS_LOWER_BOUND=0
# Set by the report command when the loop never became ready.
START_MISSING=0
# Set by stop_sampler when this run actually had a sampler to stop.
STOPPED_SAMPLER=0

# Neither action may fail the job. A full disk, an unwritable RUNNER_TEMP or a
# kernel without MemAvailable leaves a gap in the evidence; it does not mean
# the code under test is broken. The warning stays in the log for the reader
# who has to explain the missing row in the summary.
case "${1:-}" in
  start)
    start_sampler || printf 'resource sampler: start failed\n' >&2
    ;;
  report)
    report_sampler || printf 'resource sampler: report failed\n' >&2
    ;;
  *)
    printf 'usage: %s {start|report}\n' "${0##*/}" >&2
    exit 2
    ;;
esac