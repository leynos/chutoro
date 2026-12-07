#!/usr/bin/env bash
#
# Capture bounded runner-placement telemetry for one CI lane.
#
# The collector joins the record this script writes with GitHub's REST job
# data, so the lane record only carries what REST cannot know: the runner arm
# the lane took, the cache restore classification, the sccache counters, and
# the disk readings. Every value is a member of a closed enumeration or an
# integer; a cache key is never written, even when one is passed in to classify
# the restore.
#
# Output lives only under "$RUNNER_TEMP/ci-telemetry". The workflow uploads
# that directory as an artefact. Operational failures are allowed to exit
# nonzero: the workflow marks each telemetry step continue-on-error, so a
# broken measurement never fails the lane it measures.
#
# Subcommands:
#   disk <checkpoint>   Record one disk reading, in bytes.
#   sccache-stats       Capture the raw sccache JSON and a status marker.
#   finalize            Compose record.kv from the environment and readings.

set -euo pipefail

readonly SCHEMA_VERSION=1
readonly MAX_SCCACHE_BYTES=65536
readonly MAX_DISK_CHECKPOINTS=4
readonly MAX_RECORD_BYTES=16384
readonly MAX_RECORD_LINES=64

usage() {
  printf 'usage: %s {disk <checkpoint>|sccache-stats|finalize}\n' "${0##*/}" >&2
}

fail() {
  printf 'ci-telemetry: %s\n' "$1" >&2
  exit 2
}

# Print the telemetry directory, or fail when the runner has not set one.
telemetry_dir() {
  if [[ -z "${RUNNER_TEMP:-}" ]]; then
    printf 'ci-telemetry: RUNNER_TEMP is not set\n' >&2
    return 2
  fi
  printf '%s/ci-telemetry' "${RUNNER_TEMP}"
}

# Validate a value against the record's closed character set.
require_value() {
  local name="$1" value="$2"
  if [[ ! "${value}" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    fail "${name} is not a bounded record value"
  fi
}

# Validate a required environment variable.
require_env() {
  local name="$1"
  local value="${!name:-}"
  if [[ -z "${value}" ]]; then
    fail "${name} is not set"
  fi
  require_value "${name}" "${value}"
}

# Validate a checkpoint label.
require_checkpoint() {
  local checkpoint="$1"
  if [[ ! "${checkpoint}" =~ ^[a-z][a-z0-9-]{0,23}$ ]]; then
    fail "the disk checkpoint is not bounded"
  fi
}

# Write one file atomically.
write_file() {
  local path="$1" content="$2"
  local temporary="${path}.tmp"
  printf '%s\n' "${content}" > "${temporary}"
  mv -f "${temporary}" "${path}"
}

# Record one disk reading in bytes.
command_disk() {
  local checkpoint="${1:-}"
  [[ "$#" -eq 1 ]] || fail "disk takes exactly one checkpoint"
  require_checkpoint "${checkpoint}"

  local directory
  directory="$(telemetry_dir)" || return 0
  mkdir -p "${directory}"

  local total available
  if ! read -r total available < <(df -P -B1 . | awk 'NR == 2 { print $2, $4 }'); then
    fail "df returned no byte reading"
  fi
  if [[ ! "${total}" =~ ^[0-9]+$ || ! "${available}" =~ ^[0-9]+$ ]]; then
    fail "df returned no byte reading"
  fi
  if ((total == 0 || available > total)); then
    fail "df returned an impossible byte reading"
  fi

  write_file "${directory}/disk-${checkpoint}.kv" \
    "disk_label=${checkpoint}
disk_total_bytes=${total}
disk_available_bytes=${available}"
}

# Capture the raw sccache JSON and a status marker.
command_sccache_stats() {
  local directory
  directory="$(telemetry_dir)" || return 0
  mkdir -p "${directory}"

  local status="${directory}/sccache-status.kv"
  local payload="${directory}/sccache.json"
  rm -f "${payload}"

  if ! command -v sccache >/dev/null 2>&1; then
    write_file "${status}" "sccache_status=unavailable"
    return 0
  fi

  local temporary="${payload}.tmp"
  if ! sccache --show-stats --stats-format json > "${temporary}" 2>/dev/null; then
    rm -f "${temporary}"
    write_file "${status}" "sccache_status=unavailable"
    return 0
  fi

  local size
  size="$(wc -c < "${temporary}" | tr -d ' ')"
  if [[ ! "${size}" =~ ^[0-9]+$ ]] || ((size == 0 || size > MAX_SCCACHE_BYTES)); then
    rm -f "${temporary}"
    write_file "${status}" "sccache_status=unavailable"
    return 0
  fi

  mv -f "${temporary}" "${payload}"
  write_file "${status}" "sccache_status=ok"
}

# Derive the runner-selection arm from the event and the pull-request fields.
derive_arm() {
  local event="$1" fork="$2" author="$3"
  case "${event}" in
    pull_request)
      if [[ "${fork}" == "true" ]]; then
        printf 'fork-fallback\n'
      elif [[ "${author}" == "dependabot[bot]" ]]; then
        printf 'dependabot-fallback\n'
      else
        printf 'pull-request\n'
      fi
      ;;
    push) printf 'push\n' ;;
    schedule) printf 'scheduled\n' ;;
    workflow_dispatch) printf 'dispatch\n' ;;
    *) return 1 ;;
  esac
}

# Map the reported runner environment to its billing class.
derive_class() {
  case "$1" in
    self-hosted) printf 'paid\n' ;;
    github-hosted) printf 'hosted\n' ;;
    *) return 1 ;;
  esac
}

# Classify the archive restore without emitting either key.
classify_restore() {
  local kind="$1" outcome="$2" hit="$3" matched="$4" primary="$5"
  if [[ "${kind}" == "none" ]]; then
    printf 'not-applicable\n'
    return 0
  fi
  if [[ "${outcome}" != "success" ]]; then
    printf 'failed\n'
    return 0
  fi
  if [[ "${hit}" == "true" ]]; then
    printf 'exact-hit\n'
    return 0
  fi
  if [[ -n "${matched}" && "${matched}" == "${primary}" ]]; then
    printf 'exact-hit\n'
    return 0
  fi
  if [[ -n "${matched}" ]]; then
    printf 'prefix-hit\n'
    return 0
  fi
  printf 'miss\n'
}

# Return the reset outcome, closed to the four GitHub step outcomes.
classify_reset() {
  local kind="$1" outcome="$2"
  if [[ "${kind}" != "sccache" ]]; then
    printf 'not-applicable\n'
    return 0
  fi
  case "${outcome}" in
    success | failure | cancelled | skipped) printf '%s\n' "${outcome}" ;;
    *) printf 'skipped\n' ;;
  esac
}

# Read the sccache status marker a compiler-cache lane wrote.
read_sccache_status() {
  local kind="$1" directory="$2"
  if [[ "${kind}" != "sccache" ]]; then
    printf 'not-applicable\n'
    return 0
  fi
  local status_file="${directory}/sccache-status.kv"
  if [[ -s "${status_file}" && -s "${directory}/sccache.json" ]]; then
    case "$(cat "${status_file}")" in
      sccache_status=ok) printf 'ok\n' ;;
      *) printf 'unavailable\n' ;;
    esac
    return 0
  fi
  printf 'unavailable\n'
}

# Collect the disk readings into record lines.
disk_lines() {
  local directory="$1"
  local count=0
  local file
  for file in "${directory}"/disk-*.kv; do
    [[ -e "${file}" ]] || continue
    count=$((count + 1))
    if ((count > MAX_DISK_CHECKPOINTS)); then
      fail "too many disk checkpoints"
    fi
    # Each file starts empty: a partial reading must not inherit the previous
    # file's label or byte counts.
    local label="" origin="" value="" total="" available=""
    while IFS='=' read -r origin value; do
      case "${origin}" in
        disk_label) label="${value}" ;;
        disk_total_bytes) total="${value}" ;;
        disk_available_bytes) available="${value}" ;;
        *) fail "a disk reading has an unknown field" ;;
      esac
    done < "${file}"
    require_checkpoint "${label}"
    if [[ ! "${total:-}" =~ ^[0-9]+$ || ! "${available:-}" =~ ^[0-9]+$ ]]; then
      fail "a disk reading is incomplete"
    fi
    if ((total == 0 || available > total)); then
      fail "a disk reading is impossible"
    fi
    printf 'disk_%s_total_bytes=%s\n' "${label}" "${total}"
    printf 'disk_%s_available_bytes=%s\n' "${label}" "${available}"
  done
}

# Compose and write the lane record.
command_finalize() {
  [[ "$#" -eq 0 ]] || fail "finalize takes no arguments"

  local directory
  directory="$(telemetry_dir)" || return 0
  mkdir -p "${directory}"

  require_env TELEMETRY_WORKFLOW
  require_env TELEMETRY_JOB
  require_env TELEMETRY_EVENT_NAME
  require_env TELEMETRY_RUNNER_ENVIRONMENT
  require_env TELEMETRY_RUN_ID
  require_env TELEMETRY_RUN_ATTEMPT

  local matrix_axis="${TELEMETRY_MATRIX_AXIS:-none}"
  local matrix_value="${TELEMETRY_MATRIX_VALUE:-none}"
  require_value TELEMETRY_MATRIX_AXIS "${matrix_axis}"
  require_value TELEMETRY_MATRIX_VALUE "${matrix_value}"
  if [[ "${matrix_axis}" == "none" && "${matrix_value}" != "none" ]]; then
    fail "a non-matrix lane must use none for its matrix value"
  fi
  if [[ "${matrix_axis}" != "none" && "${matrix_value}" == "none" ]]; then
    fail "a matrix lane must name its matrix value"
  fi

  if [[ ! "${TELEMETRY_RUN_ID}" =~ ^[0-9]+$ || ! "${TELEMETRY_RUN_ATTEMPT}" =~ ^[0-9]+$ ]]; then
    fail "the run identity is not numeric"
  fi

  local arm
  arm="$(derive_arm "${TELEMETRY_EVENT_NAME}" "${TELEMETRY_PR_FORK:-}" "${TELEMETRY_PR_AUTHOR:-}")" ||
    fail "the event is not one of the closed set"
  local class
  class="$(derive_class "${TELEMETRY_RUNNER_ENVIRONMENT}")" ||
    fail "the runner environment is not one of the closed set"

  local cache_kind="${TELEMETRY_CACHE_KIND:-none}"
  case "${cache_kind}" in
    none | sccache | archive) ;;
    *) fail "the cache kind is not one of the closed set" ;;
  esac

  local restore reset sccache_status
  restore="$(classify_restore "${cache_kind}" \
    "${TELEMETRY_CACHE_RESTORE_OUTCOME:-}" \
    "${TELEMETRY_CACHE_HIT:-}" \
    "${TELEMETRY_CACHE_MATCHED_KEY:-}" \
    "${TELEMETRY_CACHE_PRIMARY_KEY:-}")"
  reset="$(classify_reset "${cache_kind}" "${TELEMETRY_CACHE_RESET_OUTCOME:-}")"
  sccache_status="$(read_sccache_status "${cache_kind}" "${directory}")"

  local lines=(
    "schema_version=${SCHEMA_VERSION}"
    "workflow=${TELEMETRY_WORKFLOW}"
    "job=${TELEMETRY_JOB}"
    "matrix_axis=${matrix_axis}"
    "matrix_value=${matrix_value}"
    "event=${TELEMETRY_EVENT_NAME}"
    "event_arm=${arm}"
    "runner_class=${class}"
    "runner_environment=${TELEMETRY_RUNNER_ENVIRONMENT}"
    "run_id=${TELEMETRY_RUN_ID}"
    "run_attempt=${TELEMETRY_RUN_ATTEMPT}"
    "cache_kind=${cache_kind}"
    "cache_restore=${restore}"
    "cache_reset=${reset}"
    "sccache_status=${sccache_status}"
  )

  local disk_content
  disk_content="$(disk_lines "${directory}")"
  if [[ -n "${disk_content}" ]]; then
    while IFS= read -r line; do
      lines+=("${line}")
    done <<< "${disk_content}"
  fi

  local record
  record="$(printf '%s\n' "${lines[@]}" | LC_ALL=C sort)"
  if (( $(printf '%s\n' "${record}" | wc -l) > MAX_RECORD_LINES )); then
    fail "the record exceeds its line bound"
  fi
  if (( $(printf '%s\n' "${record}" | wc -c) > MAX_RECORD_BYTES )); then
    fail "the record exceeds its byte bound"
  fi
  write_file "${directory}/record.kv" "${record}"
}

main() {
  local command="${1:-}"
  case "${command}" in
    disk)
      shift
      command_disk "$@"
      ;;
    sccache-stats)
      shift
      [[ "$#" -eq 0 ]] || fail "sccache-stats takes no arguments"
      command_sccache_stats
      ;;
    finalize)
      shift
      command_finalize "$@"
      ;;
    *)
      usage
      exit 2
      ;;
  esac
}

main "$@"