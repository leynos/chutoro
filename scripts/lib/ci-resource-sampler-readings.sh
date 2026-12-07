# shellcheck shell=bash
#
# Readings, gap accounting and summary rendering for the CI resource sampler.
#
# This file is sourced by `scripts/ci-resource-sampler.sh`; it owns the memory
# and disk readings, the atomic state writes, the incomplete-sample count and
# the job summary. The entrypoint owns the state layout and dispatch.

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
  if [[ -n "${GAP_MARKER:-}" ]]; then
    : > "${GAP_MARKER}" 2>/dev/null || true
  fi
}

# Memory and disk are recorded independently. A transient df failure must not
# hide a valid memory peak, and a reading that could not be persisted is not
# complete even when the value itself was readable.
sample_once() {
  local used disk total used_disk free previous previous_total complete=0 disk_ok
  flush_pending_gaps
  if ! used="$(used_memory_kib 2>/dev/null)"; then
    used=""
  fi
  if ! disk="$(disk_reading 2>/dev/null)"; then
    disk=""
  fi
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
    # Only the first field is compared here; the capacity is read back
    # together with it by the report, so the pair always describes one sample.
    read -r previous previous_total \
      <<<"$(cat "${DISK_PEAK_FILE}" 2>/dev/null || true)"
    if [[ ! "${previous}" =~ ^[0-9]+$ ]]; then
      previous=0
    fi
    if [[ ! "${previous_total}" =~ ^[0-9]+$ ]]; then
      previous_total=0
    fi
    # A first valid reading must be recorded even when used space is zero.
    if ((used_disk > previous || previous_total == 0)); then
      # Capacity identifies what the peak is a percentage of, so the pair is
      # written as one record and can never describe different samples.
      write_atomic "${DISK_PEAK_FILE}" "${used_disk} ${total}" || disk_ok=0
    fi
    previous="$(read_number "${FREE_FILE}" "${FREE_DISK_SEED_KIB}")"
    if ((free < previous)); then
      write_atomic "${FREE_FILE}" "${free}" || disk_ok=0
    fi
    if ((disk_ok)); then
      complete=$((complete + 1))
    fi
  fi
  if ((complete == 2)); then
    local complete_count
    complete_count="$(read_number "${COMPLETE_FILE}" 0)"
    if write_atomic "${COMPLETE_FILE}" "$((complete_count + 1))"; then
      return 0
    fi
    # The readings landed but their completeness could not be persisted, so
    # this attempt is not a countable complete sample.
  fi
  record_gap
  return 1
}

# Reconcile the persisted gaps, the report process's own pending gaps, and
# the loop's shutdown transfer. A missing transfer after a real sampler means
# the loop could not write it, so the total is only a lower bound.
mark_lower_bound() {
  write_atomic "${LOWER_BOUND_FILE}" 1 || true
  # The job directory may be the unwritable one; the state root may not be.
  write_atomic "${LOWER_BOUND_ROOT_FILE}" 1 || true
}

lower_bound_is_marked() {
  [[ -f "${LOWER_BOUND_FILE}" || -f "${LOWER_BOUND_ROOT_FILE}" ]]
}

# Reconcile the persisted gaps, this report's own pending gaps and the loop's
# shutdown transfer. `stop_status` is non-zero when the loop did not confirm a
# clean stop, in which case the transfer is not final and is left alone.
collect_gaps() {
  local stop_status="${1:-0}" transferred consumed merged persisted
  persisted="$(read_number "${GAPS_FILE}" 0)"
  GAPS=$((persisted + PENDING_GAPS))
  merged="${GAPS}"

  if ((stop_status != 0)); then
    GAPS_LOWER_BOUND=1
    GAPS="${merged}"
    mark_lower_bound
    return 0
  fi

  if [[ -f "${PENDING_TRANSFER_FILE}" ]]; then
    transferred="$(read_number "${PENDING_TRANSFER_FILE}" 0)"
    consumed="$(read_number "${TRANSFER_CONSUMED_FILE}" 0)"
    if ((transferred > consumed)); then
      merged=$((GAPS + transferred - consumed))
    fi
  fi

  # Persist the total, including this report's own pending gaps, before any
  # recovery state is discarded: a later report that cannot see this process
  # would otherwise read a count that omits them. A failed write keeps the
  # qualification in writable storage so the next report stays honest.
  if [[ "${merged}" != "${persisted}" ]] &&
    ! write_atomic "${GAPS_FILE}" "${merged}"; then
    GAPS="${merged}"
    GAPS_LOWER_BOUND=1
    mark_lower_bound
    return 0
  fi
  GAPS="${merged}"

  if [[ -f "${PENDING_TRANSFER_FILE}" ]]; then
    if ((transferred > consumed)); then
      write_atomic "${TRANSFER_CONSUMED_FILE}" "${transferred}" || true
    fi
    rm -f "${PENDING_TRANSFER_FILE}" || true
    # A transfer proves the loop shut down cleanly enough to write its final
    # count; only an earlier qualification can still make this a lower bound.
    if lower_bound_is_marked; then
      GAPS_LOWER_BOUND=1
    else
      GAPS_LOWER_BOUND=0
    fi
  elif ((STOPPED_SAMPLER)); then
    # A sampler that ran and left no transfer may have died before it could
    # write one, so its gaps are not known.
    GAPS_LOWER_BOUND=1
    mark_lower_bound
  elif lower_bound_is_marked; then
    GAPS_LOWER_BOUND=1
  else
    GAPS_LOWER_BOUND=0
  fi
}

publish_summary() {
  local memory_value="$1" disk_value="$2" free_value="$3" gaps="$4"
  local complete="$5" lower_bound="$6" start_missing="$7"
  local label="Incomplete samples"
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
    printf '| Complete samples | %s |\n' "${complete}"
    printf '| %s | %s |\n' "${label}" "${gaps}"
    if ((start_missing)); then
      printf '\nThe periodic sampler did not run; this is the final sample only.\n'
    fi
  } >>"${GITHUB_STEP_SUMMARY}" ||
    printf 'resource sampler: could not write the job summary\n' >&2
}

publish_empty_summary() {
  local gaps="$1" complete="$2" lower_bound="$3" start_missing="$4"
  [[ -n "${GITHUB_STEP_SUMMARY:-}" ]] || return 0
  {
    printf '### Resource sampler (%s)\n\n' "${GITHUB_JOB:-job}"
    if ((lower_bound)); then
      printf 'No samples were recorded; %s complete, at least %s incomplete sample(s).\n' \
        "${complete}" "${gaps}"
    else
      printf 'No samples were recorded; %s complete, %s incomplete sample(s).\n' \
        "${complete}" "${gaps}"
    fi
    if ((start_missing)); then
      printf '\nThe periodic sampler did not run.\n'
    fi
  } >>"${GITHUB_STEP_SUMMARY}" ||
    printf 'resource sampler: could not write the job summary\n' >&2
}

publish_unavailable_summary() {
  local reason="$1"
  [[ -n "${GITHUB_STEP_SUMMARY:-}" ]] || return 0
  {
    printf '### Resource sampler (%s)\n\n' "${GITHUB_JOB:-job}"
    printf 'No measurement: %s.\n' "${reason}"
  } >>"${GITHUB_STEP_SUMMARY}" ||
    printf 'resource sampler: could not write the job summary\n' >&2
}

report_sampler() {
  local peak_kib peak_disk_kib disk_total_kib free_kib total_kib
  local peak_mib peak_disk_mib disk_total_mib total_mib complete_samples
  local memory_value disk_value free_value stop_status=0 start_missing=0
  if ! ensure_state_dir "${STATE_ROOT}"; then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    publish_unavailable_summary "the state directory cannot be created"
    return 0
  fi
  # Start may have failed before it could create the job directory. Create and
  # validate it now, so a volume that recovered can still take a final reading,
  # but record that the periodic window never ran.
  # READY is written by the loop itself, unlike the seed files: a start that
  # failed after seeding but before the loop ran must still be flagged.
  if [[ ! -d "${JOB_STATE_DIR}" || ! -f "${READY_FILE}" ]]; then
    start_missing=1
  fi
  if ! ensure_state_dir "${JOB_STATE_DIR}"; then
    printf 'resource sampler: refusing to report from untrusted job state\n' >&2
    publish_unavailable_summary "the job state directory cannot be created"
    return 0
  fi
  stop_sampler || stop_status=$?
  if ((stop_status == 2)); then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    publish_unavailable_summary "the state directory is untrusted"
    return 0
  fi
  if ((stop_status == 0)); then
    # Take one final sample, so a job that finishes inside a single interval
    # still reports a real figure rather than the seed values. Also covers the
    # case where start could not persist its seeds but the volume has since
    # recovered. No writer remains, so this cannot race.
    sample_once || printf 'resource sampler: the final sample failed\n' >&2
  else
    printf 'resource sampler: final sample skipped; the sampler did not stop\n' \
      >&2
  fi
  collect_gaps "${stop_status}"
  complete_samples="$(read_number "${COMPLETE_FILE}" 0)"
  peak_kib="$(read_number "${PEAK_FILE}" 0)"
  read -r peak_disk_kib disk_total_kib \
    <<<"$(cat "${DISK_PEAK_FILE}" 2>/dev/null || true)"
  [[ "${peak_disk_kib}" =~ ^[0-9]+$ ]] || peak_disk_kib=0
  [[ "${disk_total_kib}" =~ ^[0-9]+$ ]] || disk_total_kib=0
  free_kib="$(read_number "${FREE_FILE}" "${FREE_DISK_SEED_KIB}")"
  if ((peak_kib == 0 && free_kib == FREE_DISK_SEED_KIB)); then
    printf 'resource sampler: no samples recorded (%s complete, %s incomplete%s)\n' \
      "${complete_samples}" "${GAPS}" \
      "$([[ ${GAPS_LOWER_BOUND} -eq 1 ]] && printf ', lower bound')"
    publish_empty_summary "${GAPS}" "${complete_samples}" "${GAPS_LOWER_BOUND}" \
      "${start_missing}"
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
  printf 'resource sampler: complete samples %s\n' "${complete_samples}"
  printf 'resource sampler: incomplete samples %s%s\n' \
    "${GAPS}" "$([[ ${GAPS_LOWER_BOUND} -eq 1 ]] && printf ', lower bound')"
  publish_summary "${memory_value}" "${disk_value}" "${free_value}" \
    "${GAPS}" "${complete_samples}" "${GAPS_LOWER_BOUND}" "${start_missing}"
}
