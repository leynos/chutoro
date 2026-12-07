#!/usr/bin/env bash
# Collect, extract, normalize, and reconcile one or more run attempts.
#
# Inputs: the selector's run-targets, the REST and artefact endpoints through
# gh, the size and count bounds in the environment, ENFORCE_SINCE, and the
# built collector binary at target/debug/ci_telemetry.
# Outputs: $RUNNER_TEMP/ci-telemetry-collected/{runs,health,missing.txt,
# reconciliation.txt} and collected, failed, and prune in $GITHUB_OUTPUT.
set -euo pipefail
bin="$GITHUB_WORKSPACE/target/debug/ci_telemetry"
source_dir="$RUNNER_TEMP/ci-telemetry-source"
out="$RUNNER_TEMP/ci-telemetry-collected"
mkdir -p "$out/runs" "$out/health"
: > "$out/missing.txt"
: > "$out/reconciliation.txt"
collected=0
failed=0
while IFS=$'\t' read -r run_id selected_attempt; do
  [[ -n "$run_id" ]] || continue
  input="$RUNNER_TEMP/ci-telemetry-input/$run_id"
  mkdir -p "$input"
  if [[ -n "$selected_attempt" ]]; then
    attempts="$selected_attempt"
  else
    latest_attempt="$(gh api "repos/$REPOSITORY/actions/runs/$run_id" --jq '.run_attempt')"
    [[ "$latest_attempt" =~ ^[0-9]+$ ]] || {
      echo "bad attempt for $run_id" >&2
      exit 1
    }
    attempts="$(seq 1 "$latest_attempt")"
  fi
  for attempt in $attempts; do
    attempt_input="$input/attempt-$attempt"
    mkdir -p "$attempt_input/artifacts"
    artefact_count=0
    extracted_bytes=0
    gh api "repos/$REPOSITORY/actions/runs/$run_id/attempts/$attempt" \
      > "$attempt_input/run.json"
    status="$(sed -n 's/.*"status":"\([^"]*\)".*/\1/p' \
      "$attempt_input/run.json" | head -n 1)"
    if [[ "$status" != "completed" ]]; then
      echo "ci-telemetry: attempt $attempt of run $run_id is not complete; deferring" >&2
      rm -rf "$attempt_input"
      continue
    fi
    created="$(sed -n 's/.*"created_at":"\([^"]*\)".*/\1/p' \
      "$attempt_input/run.json" | head -n 1)"
    if [[ -n "$created" && "$created" < "$ENFORCE_SINCE" ]]; then
      enforce=false
    else
      enforce=true
    fi
    gh api --paginate \
      "repos/$REPOSITORY/actions/runs/$run_id/attempts/$attempt/jobs?per_page=100" \
      > "$attempt_input/jobs.jsonl"
    : > "$attempt_input/artefacts.tsv"
    gh api --paginate \
      "repos/$REPOSITORY/actions/runs/$run_id/artifacts?per_page=100" \
      --jq ".artifacts[] \
        | select(.name | startswith(\"ci-telemetry-\") and endswith(\"-$attempt\")) \
        | \"\(.id)\t\(.name)\"" > "$attempt_input/artefacts.tsv"
    while IFS=$'\t' read -r artifact_id artifact_name; do
      [[ -n "$artifact_id" ]] || continue
      if (( artefact_count >= MAX_ARTEFACTS_PER_ATTEMPT )); then
        echo "ci-telemetry: attempt $attempt of run $run_id has more artefacts than the bound; skipping the rest" >&2
        break
      fi
      artefact_count=$((artefact_count + 1))
      archive="$attempt_input/$artifact_name.zip"
      target="$attempt_input/artifacts/$artifact_name"
      rm -rf "$target"
      downloaded=0
      if gh api "repos/$REPOSITORY/actions/artifacts/$artifact_id/zip" |
        head -c "$((MAX_ARCHIVE_BYTES + 1))" > "$archive"; then
        downloaded=1
      fi
      archive_size="$(stat -c %s "$archive" 2>/dev/null || printf '0')"
      if (( archive_size > MAX_ARCHIVE_BYTES )); then
        echo "ci-telemetry: artefact $artifact_name exceeds the archive bound; skipping" >&2
        rm -f "$archive"
        continue
      fi
      if (( downloaded == 0 )); then
        echo "ci-telemetry: artefact $artifact_name could not be downloaded; skipping" >&2
        rm -f "$archive"
        continue
      fi
      if ! python3 scripts/ci-telemetry-extract.py "$archive" "$target"; then
        echo "ci-telemetry: artefact $artifact_name was rejected; skipping" >&2
        rm -rf "$target" "$archive"
        continue
      fi
      extracted="$(du -sb "$target" | cut -f1)"
      if (( extracted_bytes + extracted > MAX_EXTRACTED_BYTES )); then
        echo "ci-telemetry: extracted artefacts exceed the aggregate bound; skipping $artifact_name" >&2
        rm -rf "$target" "$archive"
        break
      fi
      extracted_bytes=$((extracted_bytes + extracted))
      rm -f "$archive"
    done < "$attempt_input/artefacts.tsv"

    mkdir -p "$out/runs/$run_id"
    if ! "$bin" normalize \
      --lanes tools/ci-telemetry/lanes.toml \
      --run "$attempt_input/run.json" \
      --jobs "$attempt_input/jobs.jsonl" \
      --artifacts "$attempt_input/artifacts" \
      --output "$out/runs/$run_id/$attempt.jsonl" \
      --health "$out/health/$run_id-$attempt.json" \
      | tee -a "$GITHUB_STEP_SUMMARY"; then
      echo "ci-telemetry: attempt $attempt of run $run_id could not be normalized" >&2
      # A failing normalizer may have written one output before it reported
      # the failure; neither file may be published.
      rm -f "$out/runs/$run_id/$attempt.jsonl" "$out/health/$run_id-$attempt.json"
      printf '%s\t%s\terror\n' "$run_id" "$attempt" \
        >> "$out/reconciliation.txt"
      failed=$((failed + 1))
      rm -rf "$attempt_input"
      continue
    fi
    if [[ "$enforce" == "true" ]]; then
      "$bin" missing --records "$out/runs/$run_id/$attempt.jsonl" \
        >> "$out/missing.txt" || true
      if "$bin" health --fail-on-missing \
        --records "$out/runs/$run_id/$attempt.jsonl" >/dev/null; then
        ok=true
      else
        ok=false
      fi
    else
      ok=true
    fi
    printf '%s\t%s\t%s\n' "$run_id" "$attempt" "$ok" \
      >> "$out/reconciliation.txt"
    collected=$((collected + 1))
    # Release the extracted input before the next attempt; the
    # collected record and health summary are all that remain.
    rm -rf "$attempt_input"
  done
done < "$source_dir/run-targets"
echo "collected=$collected" >> "$GITHUB_OUTPUT"
echo "failed=$failed" >> "$GITHUB_OUTPUT"
if [[ "$EVENT_NAME" == "workflow_run" ]]; then
  echo 'prune=false' >> "$GITHUB_OUTPUT"
else
  echo 'prune=true' >> "$GITHUB_OUTPUT"
fi
