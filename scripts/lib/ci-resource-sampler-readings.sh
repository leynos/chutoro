# shellcheck shell=bash
#
# Readings and gap accounting for the CI resource sampler.
#
# This file is sourced by `scripts/ci-resource-sampler.sh`; it owns the memory
# and disk readings, the atomic state writes and the incomplete-sample count.
# The report action and summary rendering live in
# `ci-resource-sampler-report.sh`, the loop lifecycle in
# `ci-resource-sampler-process.sh`, and the entrypoint owns the state layout
# and dispatch.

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

# The gap count and the transfer count it already includes are stored as one
# record. They must be written together: merging the transfer into a count
# stored in one file and marking the transfer consumed in another leaves a
# crash window in which the next report adds the same gaps again. A record
# written by an older version has only the count, and reads as "not consumed".
read_gaps_record() {
  local count consumed
  read -r count consumed <<<"$(cat "${GAPS_FILE}" 2>/dev/null || true)"
  if [[ ! "${count}" =~ ^[0-9]+$ ]]; then
    count=0
  fi
  if [[ ! "${consumed}" =~ ^[0-9]+$ ]]; then
    consumed=0
  fi
  printf '%s %s\n' "${count}" "${consumed}"
}

flush_pending_gaps() {
  local persisted consumed
  ((PENDING_GAPS > 0)) || return 0
  read -r persisted consumed <<<"$(read_gaps_record)"
  if write_atomic "${GAPS_FILE}" "$((persisted + PENDING_GAPS)) ${consumed}"; then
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
  local used disk total used_disk free previous previous_total mem_total
  local complete=0 disk_ok
  flush_pending_gaps
  if ! used="$(used_memory_kib 2>/dev/null)"; then
    used=""
  fi
  if ! disk="$(disk_reading 2>/dev/null)"; then
    disk=""
  fi
  read -r total used_disk free <<<"${disk}"
  if [[ "${used}" =~ ^[0-9]+$ ]]; then
    # The capacity is stored beside the peak, so the reported percentage
    # still describes this sample if the report cannot read /proc/meminfo.
    read -r previous _ <<<"$(cat "${PEAK_FILE}" 2>/dev/null || true)"
    if [[ ! "${previous}" =~ ^[0-9]+$ ]]; then
      previous=0
    fi
    if ((used > previous)); then
      mem_total="$(total_memory_kib 2>/dev/null || true)"
      if [[ ! "${mem_total}" =~ ^[0-9]+$ ]]; then
        mem_total=0
      fi
      if write_atomic "${PEAK_FILE}" "${used} ${mem_total}"; then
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
  local stop_status="${1:-0}" transferred=0 consumed=0 merged persisted
  local transfer_present=0
  read -r persisted consumed <<<"$(read_gaps_record)"
  GAPS=$((persisted + PENDING_GAPS))
  merged="${GAPS}"

  if ((stop_status != 0)); then
    GAPS_LOWER_BOUND=1
    GAPS="${merged}"
    mark_lower_bound
    return 0
  fi

  if [[ -f "${PENDING_TRANSFER_FILE}" ]]; then
    transfer_present=1
    transferred="$(read_number "${PENDING_TRANSFER_FILE}" 0)"
    if ((transferred > consumed)); then
      merged=$((GAPS + transferred - consumed))
    fi
  fi

  # Persist the total, including this report's own pending gaps and the part
  # of the transfer not already counted, before any recovery state is
  # discarded: a later report that cannot see this process would otherwise
  # read a count that omits them. The merged count and the consumed transfer
  # share one atomic record, so a crash before the transfer is removed cannot
  # count the same gaps twice. A failed write keeps the qualification in
  # writable storage so the next report stays honest.
  if [[ "${merged}" != "${persisted}" ]] ||
    [[ "${transfer_present}" -eq 1 && "${transferred}" != "${consumed}" ]]; then
    if ! write_atomic "${GAPS_FILE}" "${merged} ${transferred}"; then
      GAPS="${merged}"
      GAPS_LOWER_BOUND=1
      mark_lower_bound
      return 0
    fi
  fi
  GAPS="${merged}"

  if ((transfer_present)); then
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
    # Read by the report library, which the entrypoint sources after this one.
    # shellcheck disable=SC2034
    GAPS_LOWER_BOUND=0
  fi
}
