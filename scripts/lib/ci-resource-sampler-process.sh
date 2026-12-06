# shellcheck shell=bash
#
# Process lifecycle for the CI resource sampler.
#
# This file is sourced by `scripts/ci-resource-sampler.sh`; it owns the
# background loop, its signal traps, readiness, identity-checked stop and the
# escalation path. The entrypoint owns the state layout and dispatch.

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
  stat="$(cat "${PROC_ROOT}/${pid}/stat" 2>/dev/null || true)"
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
  printf '0\n' > "${COMPLETE_FILE}"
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
  # Read by collect_gaps in the readings library.
  # shellcheck disable=SC2034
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
      # The pid may have been reused while this loop waited. Re-check the
      # identity before escalating; a mismatch is not our sampler.
      current_start="$(process_start_time "${pid}" 2>/dev/null || true)"
      if [[ -n "${current_start}" && "${recorded_start}" == "${current_start}" ]]; then
        printf 'resource sampler: sampler %s did not exit; killing\n' \
          "${pid}" >&2
        kill -9 "${pid}" 2>/dev/null || true
      else
        printf 'resource sampler: pid %s no longer belongs to the sampler; ' \
          "${pid}" >&2
        printf 'not escalating\n' >&2
      fi
      break
    fi
  done
  # A read-only state directory must not turn a successful stop into a
  # failure that the report mistakes for an untrusted directory.
  rm -f "${PID_FILE}" "${PID_START_FILE}" || true
}
