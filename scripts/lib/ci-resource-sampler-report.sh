# shellcheck shell=bash
#
# Report action for the CI resource sampler.
#
# This file is sourced by `scripts/ci-resource-sampler.sh`; it stops the
# loop, takes the final reading, reconciles the incomplete-sample count and
# renders the log lines and job summary. The entrypoint owns the state
# layout, the readings library owns measurement and gap accounting, and the
# process library owns the loop lifecycle.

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

# Command: stop the loop, take the final sample and reconcile the gap count.
# Sets START_MISSING when no loop ever became ready. Returns 2 when the state
# cannot be trusted, after publishing the reason.
collect_report_measurements() {
  local stop_status=0
  if ! ensure_state_dir "${STATE_ROOT}"; then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    publish_unavailable_summary "the state directory cannot be created"
    return 2
  fi
  # Start may have failed before it could create the job directory. Create and
  # validate it now, so a volume that recovered can still take a final reading,
  # but record that the periodic window never ran.
  # READY is written by the loop itself, unlike the seed files: a start that
  # failed after seeding but before the loop ran must still be flagged.
  if [[ ! -d "${JOB_STATE_DIR}" || ! -f "${READY_FILE}" ]]; then
    START_MISSING=1
  fi
  if ! ensure_state_dir "${JOB_STATE_DIR}"; then
    printf 'resource sampler: refusing to report from untrusted job state\n' >&2
    publish_unavailable_summary "the job state directory cannot be created"
    return 2
  fi
  stop_sampler || stop_status=$?
  if ((stop_status == 2)); then
    printf 'resource sampler: refusing to report from an untrusted state\n' >&2
    publish_unavailable_summary "the state directory is untrusted"
    return 2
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
}

# Query: read the reconciled state and render the log lines and summary.
render_report() {
  local peak_kib peak_total_kib peak_disk_kib disk_total_kib free_kib total_kib
  local peak_mib peak_disk_mib disk_total_mib total_mib complete_samples
  local memory_value disk_value free_value start_missing="${START_MISSING}"
  complete_samples="$(read_number "${COMPLETE_FILE}" 0)"
  read -r peak_kib peak_total_kib \
    <<<"$(cat "${PEAK_FILE}" 2>/dev/null || true)"
  [[ "${peak_kib}" =~ ^[0-9]+$ ]] || peak_kib=0
  read -r peak_disk_kib disk_total_kib \
    <<<"$(cat "${DISK_PEAK_FILE}" 2>/dev/null || true)"
  [[ "${peak_disk_kib}" =~ ^[0-9]+$ ]] || peak_disk_kib=0
  [[ "${disk_total_kib}" =~ ^[0-9]+$ ]] || disk_total_kib=0
  free_kib="$(read_number "${FREE_FILE}" "${FREE_DISK_SEED_KIB}")"
  if ((peak_kib == 0 && peak_disk_kib == 0 &&
    free_kib == FREE_DISK_SEED_KIB)); then
    # GAPS is assigned by the readings library, which the entrypoint sources
    # before this file.
    # shellcheck disable=SC2153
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
  # The capacity stored with the peak describes the sample; a report that
  # cannot read /proc/meminfo still prints a percentage rather than giving up.
  if [[ "${peak_total_kib}" =~ ^[0-9]+$ ]] && ((peak_total_kib > 0)); then
    total_kib="${peak_total_kib}"
  fi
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

# The report action: collect the final measurement, then render it.
report_sampler() {
  collect_report_measurements || return 0
  render_report
}
