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
# job's state and process from every other job's.

set -euo pipefail

STATE_ROOT="${SAMPLER_STATE_ROOT:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/ci-resource-sampler-${UID}}"
JOB_STATE_DIR="${STATE_ROOT}/${GITHUB_JOB:-local}"
PEAK_FILE="${JOB_STATE_DIR}/peak-memory-kib"
PEAK_DISK_FILE="${JOB_STATE_DIR}/peak-disk-used-kib"
DISK_TOTAL_FILE="${JOB_STATE_DIR}/disk-total-kib"
FREE_FILE="${JOB_STATE_DIR}/min-free-kib"
GAPS_FILE="${JOB_STATE_DIR}/incomplete-samples"
PENDING_TRANSFER_FILE="${STATE_ROOT}/incomplete-pending-${GITHUB_JOB:-local}"
PID_FILE="${JOB_STATE_DIR}/sampler.pid"
PID_START_FILE="${JOB_STATE_DIR}/sampler-start-ticks"
READY_FILE="${JOB_STATE_DIR}/sampler.ready"
LOG_FILE="${JOB_STATE_DIR}/sampler.log"
MEMINFO="${SAMPLER_MEMINFO:-/proc/meminfo}"
DF_COMMAND="${SAMPLER_DF:-df}"
INTERVAL="${SAMPLER_INTERVAL_SECONDS:-15}"
STOP_TIMEOUT="${SAMPLER_STOP_TIMEOUT_SECONDS:-15}"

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

flush_pending_gaps() {
  local persisted
  ((PENDING_GAPS > 0)) || return 0
  persisted="$(read_number "${GAPS_FILE}" 0)"
  if write_atomic "${GAPS_FILE}" "$((persisted + PENDING_GAPS))"; then
    PENDING_GAPS=0
  fi
}

record_gap() {
  PENDING_GAPS=$((PENDING_GAPS + 1))
  flush_pending_gaps || true
}

# Memory and disk are recorded independently. A transient df failure must not
# hide a valid memory peak, and a reading that could not be persisted is not
# complete even when the value itself was readable.
sample_once() {
  local used disk total used_disk free previous complete=0 disk_ok
  flush_pending_gaps
  used="$(used_memory_kib 2>/dev/null || true)"
  disk="$(disk_reading 2>/dev/null || true)"
  read -r total used_disk free <<<"${disk}"
  if [[ "${used}" =~ ^[0-9]+$ ]]; then
    previous="$(read_number "${PEAK_FILE}" 0)"
    if ((used > previous)); then
      if write_atomic "${PEAK_FILE}" "${used}"; then
        complete=$((complete + 1))
      fi
    else
      # The stored peak already covers this reading; no write is needed.
      complete=$((complete + 1))
    fi
  fi
  if [[ "${total}" =~ ^[0-9]+$ &&
    "${used_disk}" =~ ^[0-9]+$ &&
    "${free}" =~ ^[0-9]+$ ]]; then
    disk_ok=1
    previous="$(read_number "${PEAK_DISK_FILE}" 0)"
    if ((used_disk > previous)); then
      write_atomic "${PEAK_DISK_FILE}" "${used_disk}" || disk_ok=0
    fi
    # Capacity identifies what the peak is a percentage of, so the latest
    # reading replaces the previous one.
    write_atomic "${DISK_TOTAL_FILE}" "${total}" || disk_ok=0
    previous="$(read_number "${FREE_FILE}" "${FREE_DISK_SEED_KIB}")"
    if ((free < previous)); then
      write_atomic "${FREE_FILE}" "${free}" || disk_ok=0
    fi
    if ((disk_ok)); then
      complete=$((complete + 1))
    fi
  fi
  if ((complete < 2)); then
    record_gap
    return 1
  fi
}

# Reached through the loop's signal trap. Killing the sleep directly keeps a
# stop from waiting out the rest of the interval. A gap whose write failed
# earlier may be persistable by the time the loop stops, so try once more
# before the process's pending count is lost; shutdown stays non-fatal.
stop_sampling_loop() {
  if [[ -n "${sleep_pid:-}" ]]; then
    kill "${sleep_pid}" 2>/dev/null || true
  fi
  flush_pending_gaps || true
  # The job directory may still be unwritable. Try the state root, which is
  # a separate directory and may have recovered; the report adds this count
  # to what it reads. A zero is still a transfer: its presence tells the
  # report that the loop shut down cleanly and the persisted count is exact.
  printf '%s\n' "${PENDING_GAPS}" > "${PENDING_TRANSFER_FILE}" 2>/dev/null ||
    true
  exit 0
}

sampling_loop() {
  local sleep_pid=""
  # A step shell can deliver SIGHUP as it exits; the sampler must outlive the
  # step that started it. SIGTERM is the deliberate stop and is handled below.
  trap '' HUP
  trap 'stop_sampling_loop' INT TERM
  # The parent waits for this marker, so a report cannot send TERM before the
  # trap that writes the shutdown transfer is installed.
  : > "${READY_FILE}"
  while :; do
    sample_once || true
    sleep "${INTERVAL}" &
    sleep_pid=$!
    wait "${sleep_pid}" 2>/dev/null || true
    sleep_pid=""
  done
}

# A pid alone is not an identity. Record the process start time from
# /proc/<pid>/stat and compare it before signalling, so a pid reused after the
# sampler exited cannot make the report kill an unrelated process.
process_start_time() {
  local pid="$1" stat
  stat="$(cat "/proc/${pid}/stat" 2>/dev/null || true)"
  [[ -n "${stat}" ]] || return 1
  # Drop "pid (comm) "; comm may contain spaces and parentheses, so strip
  # through the final ") ". After that, state is $1 and starttime is $20.
  stat="${stat##*) }"
  printf '%s\n' "${stat}" | awk '{ print $20 }'
}

start_sampler() {
  local pid start_ticks waited
  ensure_state_dir "${STATE_ROOT}" || return 1
  # A second start in one job must not leave two samplers racing the same
  # state files.
  stop_sampler || return 1
  ensure_state_dir "${JOB_STATE_DIR}" || return 1
  # A transfer left by an earlier run in this job would be misread as this
  # run's pending count.
  rm -f "${PENDING_TRANSFER_FILE}" || true
  printf '0\n' > "${PEAK_FILE}"
  printf '0\n' > "${PEAK_DISK_FILE}"
  printf '0\n' > "${DISK_TOTAL_FILE}"
  printf '0\n' > "${GAPS_FILE}"
  printf '%s\n' "${FREE_DISK_SEED_KIB}" > "${FREE_FILE}"
  # Take the first reading in the foreground. A job that finishes inside one
  # interval then still reports a real figure rather than the seed values.
  sample_once || true
  rm -f "${READY_FILE}" || true
  : > "${LOG_FILE}"
  # Redirect both streams so the step exits: a background process holding the
  # step's stdout pipe open makes the runner wait for it.
  sampling_loop </dev/null >>"${LOG_FILE}" 2>&1 &
  pid=$!
  # Without a pid file nothing can stop the loop, so a failed write must stop
  # it here rather than leave it sampling an unreadable state directory.
  if ! printf '%s\n' "${pid}" > "${PID_FILE}"; then
    kill "${pid}" 2>/dev/null || true
    return 1
  fi
  start_ticks="$(process_start_time "${pid}" 2>/dev/null || true)"
  if [[ ! "${start_ticks}" =~ ^[0-9]+$ ]] ||
    ! printf '%s\n' "${start_ticks}" > "${PID_START_FILE}"; then
    printf 'resource sampler: could not record the sampler identity\n' >&2
    kill "${pid}" 2>/dev/null || true
    rm -f "${PID_FILE}"
    return 1
  fi
  waited=0
  while [[ ! -f "${READY_FILE}" ]]; do
    sleep 0.1
    waited=$((waited + 1))
    if ((waited >= 50)); then
      printf 'resource sampler: the loop did not become ready\n' >&2
      kill "${pid}" 2>/dev/null || true
      rm -f "${PID_FILE}" "${PID_START_FILE}"
      return 1
    fi
  done
  printf 'resource sampler: started, interval %ss, state %s\n' \
    "${INTERVAL}" "${JOB_STATE_DIR}"
}

# Stop the background loop and wait for it to go. Killing it and reading
# immediately races the loop's own read-modify-write: the report can catch a
# state file mid-rewrite, read an empty value, and then fail on arithmetic
# under `set -u`. Waiting is the only way to be sure no writer remains.
stop_sampler() {
  local pid recorded_start current_start waited
  [[ -d "${JOB_STATE_DIR}" ]] || return 0
  ensure_state_dir "${JOB_STATE_DIR}" || return 1
  [[ -f "${PID_FILE}" ]] || return 0
  STOPPED_SAMPLER=1
  pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  [[ -n "${pid}" ]] || return 0
  recorded_start="$(cat "${PID_START_FILE}" 2>/dev/null || true)"
  current_start="$(process_start_time "${pid}" 2>/dev/null || true)"
  if [[ -z "${current_start}" ]]; then
    # The process is already gone; its pid may now belong to anything.
    rm -f "${PID_FILE}" "${PID_START_FILE}" || true
    return 0
  fi
  if [[ -z "${recorded_start}" || "${recorded_start}" != "${current_start}" ]]; then
    printf 'resource sampler: pid %s is not the sampler this job started; ' \
      "${pid}" >&2
    printf 'leaving it alone\n' >&2
    rm -f "${PID_FILE}" "${PID_START_FILE}" || true
    return 0
  fi
  kill "${pid}" 2>/dev/null || true
  # `wait` applies only to a child of this shell, which the loop is when
  # `report` runs in the same process as `start`. It is not when they are
  # separate steps, so poll for the process to disappear as well.
  wait "${pid}" 2>/dev/null || true
  waited=0
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 1
    waited=$((waited + 1))
    if ((waited >= STOP_TIMEOUT)); then
      printf 'resource sampler: sampler %s did not exit; killing\n' \
        "${pid}" >&2
      kill -9 "${pid}" 2>/dev/null || true
      break
    fi
  done
  # A read-only state directory must not turn a successful stop into a
  # failure that the report mistakes for an untrusted directory.
  rm -f "${PID_FILE}" "${PID_START_FILE}" || true
}

# Reconcile the persisted gaps, the report process's own pending gaps, and
# the loop's shutdown transfer. A missing transfer after a real sampler means
# the loop could not write it, so the total is only a lower bound.
collect_gaps() {
  local transferred
  GAPS="$(read_number "${GAPS_FILE}" 0)"
  GAPS=$((GAPS + PENDING_GAPS))
  if [[ -f "${PENDING_TRANSFER_FILE}" ]]; then
    transferred="$(read_number "${PENDING_TRANSFER_FILE}" 0)"
    GAPS=$((GAPS + transferred))
    GAPS_LOWER_BOUND=0
    write_atomic "${GAPS_FILE}" "${GAPS}" || true
    rm -f "${PENDING_TRANSFER_FILE}" || true
  elif ((STOPPED_SAMPLER)); then
    GAPS_LOWER_BOUND=1
  else
    GAPS_LOWER_BOUND=0
  fi
}

publish_summary() {
  local memory_value="$1" disk_value="$2" free_value="$3" gaps="$4"
  local lower_bound="$5" label="Incomplete samples"
  if ((lower_bound)); then
    label="Incomplete samples (lower bound)"
  fi
  [[ -n "${GITHUB_STEP_SUMMARY:-}" ]] || return 0
  {
    printf '### Resource sampler (%s)\n\n' "${GITHUB_JOB:-job}"
    printf '| Measure | Value |\n| --- | --- |\n'
    printf '| Peak memory used | %s |\n' "${memory_value}"
    printf '| Peak disk used | %s |\n' "${disk_value}"
    printf '| Minimum free disk | %s |\n' "${free_value}"
    printf '| %s | %s |\n' "${label}" "${gaps}"
  } >>"${GITHUB_STEP_SUMMARY}" ||
    printf 'resource sampler: could not write the job summary\n' >&2
}

publish_empty_summary() {
  local gaps="$1" lower_bound="$2"
  [[ -n "${GITHUB_STEP_SUMMARY:-}" ]] || return 0
  {
    printf '### Resource sampler (%s)\n\n' "${GITHUB_JOB:-job}"
    if ((lower_bound)); then
      printf 'No samples were recorded; at least %s incomplete sample(s).\n' \
        "${gaps}"
    else
      printf 'No samples were recorded; %s incomplete sample(s).\n' "${gaps}"
    fi
  } >>"${GITHUB_STEP_SUMMARY}" ||
    printf 'resource sampler: could not write the job summary\n' >&2
}

report_sampler() {
  local peak_kib peak_disk_kib disk_total_kib free_kib total_kib
  local peak_mib peak_disk_mib disk_total_mib total_mib
  local memory_value disk_value free_value
  if ! ensure_state_dir "${STATE_ROOT}"; then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    return 0
  fi
  if ! stop_sampler; then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    return 0
  fi
  if [[ ! -f "${PEAK_FILE}" || ! -f "${FREE_FILE}" ]]; then
    collect_gaps
    printf 'resource sampler: no samples recorded (%s incomplete%s)\n' \
      "${GAPS}" "$([[ ${GAPS_LOWER_BOUND} -eq 1 ]] && printf ', lower bound')"
    publish_empty_summary "${GAPS}" "${GAPS_LOWER_BOUND}"
    return 0
  fi
  # Take one final sample, so a job that finishes inside a single interval
  # still reports a real figure rather than the seed values. No writer remains
  # by this point, so this cannot race.
  sample_once || printf 'resource sampler: the final sample failed\n' >&2
  collect_gaps
  peak_kib="$(read_number "${PEAK_FILE}" 0)"
  peak_disk_kib="$(read_number "${PEAK_DISK_FILE}" 0)"
  disk_total_kib="$(read_number "${DISK_TOTAL_FILE}" 0)"
  free_kib="$(read_number "${FREE_FILE}" "${FREE_DISK_SEED_KIB}")"
  if ((peak_kib == 0 && free_kib == FREE_DISK_SEED_KIB)); then
    printf 'resource sampler: no samples recorded (%s incomplete%s)\n' \
      "${GAPS}" "$([[ ${GAPS_LOWER_BOUND} -eq 1 ]] && printf ', lower bound')"
    publish_empty_summary "${GAPS}" "${GAPS_LOWER_BOUND}"
    return 0
  fi
  peak_mib="$((peak_kib / 1024))"
  peak_disk_mib="$((peak_disk_kib / 1024))"
  disk_total_mib="$((disk_total_kib / 1024))"
  total_kib="$(total_memory_kib 2>/dev/null || true)"
  if ((peak_kib > 0)) &&
    [[ "${total_kib}" =~ ^[0-9]+$ ]] &&
    ((total_kib > 0)); then
    total_mib="$((total_kib / 1024))"
    memory_value="$(printf '%s MiB of %s MiB (%s%%)' \
      "${peak_mib}" "${total_mib}" "$((peak_kib * 100 / total_kib))")"
  elif ((peak_kib > 0)); then
    memory_value="$(printf '%s MiB (total unavailable)' "${peak_mib}")"
  else
    memory_value="unavailable"
  fi
  if ((disk_total_kib > 0)); then
    disk_value="$(printf '%s MiB of %s MiB (%s%%)' \
      "${peak_disk_mib}" "${disk_total_mib}" \
      "$((peak_disk_kib * 100 / disk_total_kib))")"
  else
    disk_value="unavailable"
  fi
  if ((free_kib == FREE_DISK_SEED_KIB)); then
    free_value="unavailable"
  else
    free_value="$(printf '%s MiB' "$((free_kib / 1024))")"
  fi
  printf 'resource sampler: peak memory used %s\n' "${memory_value}"
  printf 'resource sampler: peak disk used %s\n' "${disk_value}"
  printf 'resource sampler: minimum free disk %s\n' "${free_value}"
  printf 'resource sampler: incomplete samples %s%s\n' \
    "${GAPS}" "$([[ ${GAPS_LOWER_BOUND} -eq 1 ]] && printf ', lower bound')"
  publish_summary "${memory_value}" "${disk_value}" "${free_value}" \
    "${GAPS}" "${GAPS_LOWER_BOUND}"
}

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