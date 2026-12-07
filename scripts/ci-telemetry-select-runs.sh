#!/usr/bin/env bash
# Select the run attempts the collector will read.
#
# Inputs: SOURCE_RUN and SOURCE_ATTEMPT for a workflow_run event, INPUT_RUN
# for a dispatch, or WINDOW_HOURS and ENFORCE_SINCE for a reconciliation.
# Outputs: $RUNNER_TEMP/ci-telemetry-source/run-targets (one run id per line,
# with an optional tab-separated attempt) and count in $GITHUB_OUTPUT.
set -euo pipefail
out="$RUNNER_TEMP/ci-telemetry-source"
mkdir -p "$out"
: > "$out/run-targets"
if [[ -n "$SOURCE_RUN" ]]; then
  [[ "$SOURCE_RUN" =~ ^[0-9]+$ ]] || { echo 'bad source run id' >&2; exit 1; }
  [[ "$SOURCE_ATTEMPT" =~ ^[0-9]+$ ]] || { echo 'bad source attempt' >&2; exit 1; }
  printf '%s\t%s\n' "$SOURCE_RUN" "$SOURCE_ATTEMPT" > "$out/run-targets"
elif [[ -n "$INPUT_RUN" ]]; then
  [[ "$INPUT_RUN" =~ ^[0-9]+$ ]] || { echo 'bad dispatch run id' >&2; exit 1; }
  printf '%s\t\n' "$INPUT_RUN" > "$out/run-targets"
else
  [[ "$WINDOW_HOURS" =~ ^[0-9]+$ ]] || { echo 'bad window' >&2; exit 1; }
  if ! (( WINDOW_HOURS >= 1 && WINDOW_HOURS <= 168 )); then
    echo 'window out of range' >&2
    exit 1
  fi
  since="$(date -u -d "-${WINDOW_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)"
  if [[ "$since" < "$ENFORCE_SINCE" ]]; then
    since="$ENFORCE_SINCE"
  fi
  workflows=(
    ci.yml
    benchmark-regressions.yml
    coverage-main.yml
    kani-pr.yml
    property-tests.yml
  )
  for workflow in "${workflows[@]}"; do
    ids="$out/run-ids-$workflow"
    # The runs endpoint caps a search at 1,000 results. A saturated
    # page set is a hard failure: silently omitting runs would leave
    # reconciliation blind for the rest of the window.
    gh api --paginate \
      "repos/$REPOSITORY/actions/workflows/$workflow/runs?status=completed&per_page=100&created=%3E%3D${since}" \
      --jq '.workflow_runs[].id' > "$ids"
    count_for="$(wc -l < "$ids" | tr -d ' ')"
    if (( count_for >= 1000 )); then
      echo "ci-telemetry: the reconciliation window saturates the run search for $workflow; shorten the window" >&2
      exit 1
    fi
    while IFS= read -r run_id; do
      [[ -n "$run_id" ]] || continue
      printf '%s\t\n' "$run_id"
    done < "$ids" >> "$out/run-targets"
  done
fi
count="$(wc -l < "$out/run-targets" | tr -d ' ')"
echo "count=$count" >> "$GITHUB_OUTPUT"
