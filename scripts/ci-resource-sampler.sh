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
# This entrypoint owns the state layout and dispatch; the reading, gap and
# summary codes live in `lib/ci-resource-sampler-readings.sh`, and the process
# lifecycle in `lib/ci-resource-sampler-process.sh`. The script belongs to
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
# job's state and process from every other job's. SAMPLER_PROC_ROOT points the
# process-identity read at a controlled tree.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/lib/ci-resource-sampler-readings.sh
source "${ROOT_DIR}/lib/ci-resource-sampler-readings.sh"
# shellcheck source=scripts/lib/ci-resource-sampler-process.sh
source "${ROOT_DIR}/lib/ci-resource-sampler-process.sh"

STATE_ROOT="${SAMPLER_STATE_ROOT:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/ci-resource-sampler-${UID}}"
JOB_STATE_DIR="${STATE_ROOT}/${GITHUB_JOB:-local}"
PEAK_FILE="${JOB_STATE_DIR}/peak-memory-kib"
PEAK_DISK_FILE="${JOB_STATE_DIR}/peak-disk-used-kib"
DISK_TOTAL_FILE="${JOB_STATE_DIR}/disk-total-kib"
FREE_FILE="${JOB_STATE_DIR}/min-free-kib"
GAPS_FILE="${JOB_STATE_DIR}/incomplete-samples"
COMPLETE_FILE="${JOB_STATE_DIR}/complete-samples"
PENDING_TRANSFER_FILE="${STATE_ROOT}/incomplete-pending-${GITHUB_JOB:-local}"
PID_FILE="${JOB_STATE_DIR}/sampler.pid"
PID_START_FILE="${JOB_STATE_DIR}/sampler-start-ticks"
READY_FILE="${JOB_STATE_DIR}/sampler.ready"
LOG_FILE="${JOB_STATE_DIR}/sampler.log"
MEMINFO="${SAMPLER_MEMINFO:-/proc/meminfo}"
DF_COMMAND="${SAMPLER_DF:-df}"
INTERVAL="${SAMPLER_INTERVAL_SECONDS:-15}"
STOP_TIMEOUT="${SAMPLER_STOP_TIMEOUT_SECONDS:-15}"
# Test seam: a contract can point the identity read at a controlled tree.
PROC_ROOT="${SAMPLER_PROC_ROOT:-/proc}"

# A value no real volume can exceed, so the first sample always wins the
# minimum.
FREE_DISK_SEED_KIB="$((1 << 60))"

# Memory in use is total minus available, not total minus free: page cache is
# reclaimable, and counting it as used would report every job as near its
# limit.
used_memory_kib() {
  # A missing field and a non-numeric one are different failures, but awk
  # converts the second to zero: `MemAvailable: invalid` would otherwise read
  # as 100 % used. Require both fields to be digits before subtracting.
  awk '
    /^MemTotal:/ { total = $2 }
    /^MemAvailable:/ { available = $2 }
    END {
      if (total !~ /^[0-9]+$/ || available !~ /^[0-9]+$/) exit 1
      print total - available
    }
  ' "${MEMINFO}"
}

total_memory_kib() {
  awk '
    /^MemTotal:/ { total = $2 }
    END {
      if (total !~ /^[0-9]+$/) exit 1
      print total
    }
  ' "${MEMINFO}"
}

# One filesystem line, in KiB: capacity, used and available. All three are
# kept because peak use against capacity is the percentage a resize decision
# reads, while available is the low-water mark a full-disk failure shows. Name
# GITHUB_WORKSPACE rather than `.` so the reading is the workspace volume even
# if a caller invokes the script from another directory; the workflow's steps
# happen to start in the workspace, which is what hid the ambiguity.
disk_reading() {
  "${DF_COMMAND}" -Pk "${GITHUB_WORKSPACE:-.}" |
    awk 'NR == 2 { print $2, $3, $4 }'
}

# Write through a temporary file and rename, so a reader sees either the old
# value or the new one and never a truncated file. This is not sufficient on
# its own, because the update is a read-modify-write, but it removes the
# empty-file window that `set -u` would turn into a failed report. The OR-list
# callers suppress `errexit` inside this function, so a failed write has to
# return before the rename: a full disk would otherwise move the empty file
# the failed write left behind over the valid measurement.
write_atomic() {
  local path="$1" value="$2"
  printf '%s\n' "${value}" > "${path}.tmp" || return 1
  mv -f "${path}.tmp" "${path}"
}

# Refuse a state directory another user could have prepared. GitHub sets
# RUNNER_TEMP, so the shared-host case is a local run; there, a predictable
# directory under /tmp can be created first and owned by someone else, and a
# symlinked state file would make a later write follow it. Create the
# directory, then require it to be a real directory owned by this user and
# close its mode to group and others.
ensure_state_dir() {
  local dir="$1" mode
  # A private umask makes a new directory 700 without changing one that
  # already exists; an existing directory is checked below instead.
  if ! (umask 077 && mkdir -p "${dir}"); then
    printf 'resource sampler: cannot create state directory %s\n' \
      "${dir}" >&2
    return 1
  fi
  if [[ -L "${dir}" || ! -O "${dir}" ]]; then
    printf 'resource sampler: refusing untrusted state directory %s\n' \
      "${dir}" >&2
    return 1
  fi
  mode="$(stat -c '%a' "${dir}" 2>/dev/null || true)"
  if [[ ! "${mode}" =~ ^[0-7]+$ ]] || (((8#${mode} & 8#022) != 0)); then
    printf 'resource sampler: state directory %s is writable by group or others\n' \
      "${dir}" >&2
    return 1
  fi
}

read_number() {
  local path="$1" fallback="$2" value
  value="$(cat "${path}" 2>/dev/null || true)"
  if [[ "${value}" =~ ^[0-9]+$ ]]; then
    printf '%s\n' "${value}"
  else
    printf '%s\n' "${fallback}"
  fi
}

# Gaps that could not be persisted yet, for example because the disk filled.
# The loop keeps them in memory and retries on every sample; the report adds
# any pending count to what it reads, so a persistence failure still surfaces.
PENDING_GAPS=0
# Set by stop_sampler when this run actually had a sampler to stop, so the
# report can distinguish "no start" from "the loop exited without a transfer".
STOPPED_SAMPLER=0
GAPS=0
GAPS_LOWER_BOUND=0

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