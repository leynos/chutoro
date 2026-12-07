# shellcheck shell=bash
#
# Process lifecycle for the CI resource sampler.
#
# This file is sourced by `scripts/ci-resource-sampler.sh`; it owns the
# background loop, its readiness marker, the per-job stop pipe and the
# shutdown handshake. The entrypoint owns the state layout and dispatch.

# Ask the loop to stop through its own pipe. A detached, bounded writer keeps
# the caller from blocking when the loop is gone, and no signal is ever sent
# to a pid.
request_stop() {
  [[ -p "${STOP_PIPE}" ]] || return 0
  # shellcheck disable=SC2016
  (timeout 5 bash -c 'printf "stop\n" > "$1"' _ "${STOP_PIPE}") \
    >/dev/null 2>&1 &
}

# Abandon a start that could not record its pid. The marker makes a later
# report require the stopped handshake instead of sampling beside a possible
# writer; it is cleared only once the child has actually gone.
abandon_start() {
  local pid="$1" waited=0
  write_atomic "${UNCONFIRMED_FILE}" 1 || true
  request_stop
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 1
    waited=$((waited + 1))
    if ((waited >= 5)); then
      break
    fi
  done
  if ! kill -0 "${pid}" 2>/dev/null; then
    rm -f "${UNCONFIRMED_FILE}" || true
  fi
  return 1
}

sampling_loop() {
  local stop_fd
  # The loop ignores termination signals: the report stops it through its own
  # pipe, which cannot reach a reused pid like a signal can.
  trap '' HUP INT TERM
  : > "${READY_FILE}"
  # Open the pipe read-write so the report's write cannot block, and keep it
  # open for the loop's lifetime.
  exec {stop_fd}<>"${STOP_PIPE}"
  while :; do
    sample_once || true
    if read -r -t "${INTERVAL}" -u "${stop_fd}" _; then
      break
    fi
  done
  exec {stop_fd}>&-
  flush_pending_gaps || true
  # The job directory may still be unwritable. Try the state root, which is
  # a separate directory and may have recovered; the report adds this count
  # to what it reads. A zero is still a transfer: its presence tells the
  # report that the loop shut down cleanly and the persisted count is exact.
  # The write is atomic so a failed write leaves no empty transfer behind.
  write_atomic "${PENDING_TRANSFER_FILE}" "${PENDING_GAPS}" || true
  : > "${STOPPED_FILE}"
  exit 0
}

start_sampler() {
  local pid waited
  # `read -t` rejects a suffix such as `15s` and returns at once, which would
  # spin the loop without ever reading the stop pipe. Require a plain decimal
  # number of seconds, and require it to be positive so the wait has a point.
  if ! [[ "${INTERVAL}" =~ ^[0-9]+([.][0-9]+)?$ ]] ||
    ! awk -v value="${INTERVAL}" 'BEGIN { exit !(value + 0 > 0) }'; then
    printf 'resource sampler: the interval must be a positive number of seconds\n' \
      >&2
    return 1
  fi
  ensure_state_dir "${STATE_ROOT}" || return 1
  # A second start in one job must not leave two samplers racing the same
  # state files.
  stop_sampler || return 1
  ensure_state_dir "${JOB_STATE_DIR}" || return 1
  # A transfer or a qualification belongs to the previous measurement. The
  # reset below drops the counts they describe, so refuse to start when one
  # cannot be removed: a surviving transfer would otherwise be merged into
  # this run's count, and a surviving ready marker would make a later start
  # believe its own loop had become ready.
  if ! rm -f "${PENDING_TRANSFER_FILE}" "${LOWER_BOUND_FILE}" \
    "${LOWER_BOUND_ROOT_FILE}" || ! rm -f "${READY_FILE}" "${STOPPED_FILE}" \
    "${STOP_PIPE}" "${UNCONFIRMED_FILE}"; then
    printf 'resource sampler: cannot clear the previous measurement\n' >&2
    return 1
  fi
  if ! mkfifo -m 600 "${STOP_PIPE}"; then
    printf 'resource sampler: cannot create the stop pipe\n' >&2
    return 1
  fi
  printf '0 0\n' > "${PEAK_FILE}"
  printf '0 0\n' > "${DISK_PEAK_FILE}"
  printf '0 0\n' > "${GAPS_FILE}"
  printf '0\n' > "${COMPLETE_FILE}"
  printf '%s\n' "${FREE_DISK_SEED_KIB}" > "${FREE_FILE}"
  # Record the guard before the loop exists. If this write fails, no loop is
  # launched, so a later report can never sample beside an unrecorded writer.
  if ! write_atomic "${UNCONFIRMED_FILE}" 1; then
    printf 'resource sampler: cannot record the startup guard\n' >&2
    return 1
  fi
  # Take the first reading in the foreground. A job that finishes inside one
  # interval then still reports a real figure rather than the seed values.
  sample_once || true
  : > "${LOG_FILE}"
  # Redirect both streams so the step exits: a background process holding the
  # step's stdout pipe open makes the runner wait for it.
  sampling_loop </dev/null >>"${LOG_FILE}" 2>&1 &
  pid=$!
  # Without a pid file nothing can report when the loop has stopped, so a
  # failed write must stop it here rather than leave it unreadable.
  if ! printf '%s\n' "${pid}" > "${PID_FILE}"; then
    # No signal: ask the loop to stop through its own pipe and leave a marker
    # until it is gone, so a later report never samples beside a writer.
    abandon_start "${pid}"
    return 1
  fi
  waited=0
  while [[ ! -f "${READY_FILE}" ]]; do
    sleep 0.1
    waited=$((waited + 1))
    if ((waited >= 50)); then
      printf 'resource sampler: the loop did not become ready\n' >&2
      abandon_start "${pid}"
      rm -f "${PID_FILE}"
      return 1
    fi
  done
  rm -f "${UNCONFIRMED_FILE}" || true
  printf 'resource sampler: started, interval %ss, state %s\n' \
    "${INTERVAL}" "${JOB_STATE_DIR}"
}

# Stop a run that has no trustworthy pid, either because its startup was not
# confirmed or because the pid file cannot be read. The loop is asked through
# its own pipe and must write its stopped marker; no signal reaches a pid.
stop_unconfirmed_sampler() {
  local waited=0
  request_stop
  while [[ ! -f "${STOPPED_FILE}" ]]; do
    sleep 1
    waited=$((waited + 1))
    if ((waited >= STOP_TIMEOUT)); then
      printf 'resource sampler: an unconfirmed start did not stop\n' >&2
      return 1
    fi
  done
  # Read by collect_gaps in the readings library.
  # shellcheck disable=SC2034
  STOPPED_SAMPLER=1
  rm -f "${UNCONFIRMED_FILE}" "${PID_FILE}" || true
  return 0
}

# Ask the loop to stop through its own pipe and wait for its stopped marker.
# A pid alone is not trusted: the liveness probe only decides whether to keep
# waiting, and no signal is ever sent to the pid. A timeout returns non-zero
# so the report can skip the final sample rather than race a live writer.
stop_sampler() {
  local pid waited
  [[ -d "${JOB_STATE_DIR}" ]] || return 0
  # 2 means the state itself is untrusted, which the report must refuse; 1 is
  # a sampler that did not stop in time.
  ensure_state_dir "${JOB_STATE_DIR}" || return 2
  if [[ -f "${UNCONFIRMED_FILE}" ]]; then
    stop_unconfirmed_sampler
    return $?
  fi
  [[ -f "${PID_FILE}" ]] || return 0
  # Read by collect_gaps in the readings library.
  # shellcheck disable=SC2034
  STOPPED_SAMPLER=1
  pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ ! "${pid}" =~ ^[0-9]+$ ]]; then
    # An empty or corrupt pid file cannot prove a clean stop, but the loop may
    # still be alive and writing. Mark the start as unconfirmed and run the
    # same pipe handshake, so the report stops it rather than leaving it
    # behind and skipping the final sample.
    printf 'resource sampler: the pid file is unreadable; ' >&2
    printf 'treating the start as unconfirmed\n' >&2
    write_atomic "${UNCONFIRMED_FILE}" 1 || true
    stop_unconfirmed_sampler
    return $?
  fi
  if [[ ! -f "${STOPPED_FILE}" ]]; then
    request_stop
  fi
  waited=0
  while [[ ! -f "${STOPPED_FILE}" ]]; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      # The process is gone; no writer remains.
      rm -f "${PID_FILE}" || true
      return 0
    fi
    sleep 1
    waited=$((waited + 1))
    if ((waited >= STOP_TIMEOUT)); then
      printf 'resource sampler: sampler %s did not stop within %ss\n' \
        "${pid}" "${STOP_TIMEOUT}" >&2
      # Keep the pid file; a later report or start must retry the shutdown
      # rather than treat the still-running loop as absent.
      return 1
    fi
  done
  rm -f "${PID_FILE}" || true
  return 0
}
