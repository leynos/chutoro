# Architectural decision record (ADR) 0016: Durable CI runner-placement telemetry

## Status

Accepted. Each paid lane emits a bounded key/value record, a collector joins it
with GitHub's authoritative job data, and one JSON Lines file per run attempt
is published to the orphan `ci-telemetry` branch.

## Date

2026-12-03.

## Context and problem statement

Runner placement is decided from measurement.
[PR #263](https://github.com/leynos/chutoro/pull/263) moved seven jobs to paid
Ubicloud runners and argued each move from wall time, disk headroom, and queue
wait. Every figure came from a named run log read by hand. The argument decays
as soon as the next change lands: a shape change, a queue-wait regression, or a
compiler-cache key that quietly stops being read has to be rediscovered the
same way. Issue #265 is the standing capability request that followed.

The repository already writes human job summaries for compiler-cache statistics
and Kani's disk headroom, and both are useful while a run is in front of a
reader. Neither is queryable across runs, neither carries the runner arm that
was actually taken, and neither survives the run's log retention in a form a
tool can read.

## Decision drivers

- A future placement argument should read a series, not a log line found by
  hand.
- Telemetry must never fail the lane it measures.
- A lane that stops reporting must become visible rather than silently
  contributing nothing.
- The record must not leak compiler-cache keys into a long-lived branch.
- Pull-request artefacts are untrusted; the collector must not execute them.
- The collector must not become a paid lane or acquire more permission than
  one job needs.
- The repository prefers no new runtime service and no new external account.

## Requirements

### Functional requirements

- Every paid job definition emits a record with its workflow, job, matrix
  value, event arm, runner class, queue wait, duration, cache evidence, and
  disk headroom where the shape argument depends on it.
- A collector publishes the joined data per run attempt and reconciles a
  bounded window of completed runs.
- A started lane without a valid record is reported and fails reconciliation.
- The published series is readable without a service, through a Make target.

### Technical requirements

- The lane record is a bounded, closed schema; the collector treats it as
  hostile input and rejects rather than repairs.
- Queue wait and duration come from GitHub's REST job timestamps, which are
  authoritative.
- The collector checks out the default branch only.
- Top-level workflow permissions are empty; the collect job reads actions and
  contents, and only the publish job writes contents.

## Options considered

Table: Publication and storage options for the placement series.

| Option                                                                      | Consequence                                                                                                                                                                | Disposition |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| Keep reading named run logs                                                 | No new surface, but every question repeats the manual search and the evidence decays with log retention                                                                    | Rejected    |
| Emit metrics to an external time-series service                             | Queryable series, but adds an account, a credential, and a retention policy the repository does not otherwise need                                                         | Rejected    |
| Publish from each lane directly                                             | No collector, but a pull-request lane would need `contents: write`, which a fork's pull request cannot obtain, and a parsing bug would sit inside the measured job         | Rejected    |
| Lane records plus a `workflow_run` collector, published to an orphan branch | One bounded parser, least privilege, an auditable history in Git, and a series readable with `git` and `make`; relies on artefact retention and a scheduled reconciliation | Adopted     |

## Decision outcome

The lanes emit a key/value record from `always()` steps, upload it as an
artefact named by job, matrix value, and attempt, and never fail their lane. A
collector triggered by `workflow_run: completed`, a daily off-the-hour
schedule, and dispatch joins those records with the REST job payload and
publishes `runs/<run_id>/<attempt>.jsonl` plus `health/latest.json` to the
orphan `ci-telemetry` branch.

The inventory follows the paid allowlist. After main moved `benchmark-smoke`,
`kani`, and `property-tests-pr` to GitHub-hosted runners on 2026-12-07, it
covers the four lanes that remain paid.

The event arm is a function of the event, the pull-request fork flag, and the
pull-request author, never `github.actor`: the placement contract already
treats the author as the stable identity, and the actor changes when somebody
pushes to the branch. Cache-restore classification uses the matched and primary
keys only to choose `exact-hit`, `prefix-hit`, `miss`, or `failed`; the key
values are never written.

The collector treats artefacts as hostile data. It reads only regular files,
bounds every payload and collection, and never executes downloaded content. It
checks out the default branch and never the event head. The collect job holds
`actions: read` and `contents: read`; the publish job holds `contents: write`
alone. Both run on GitHub-hosted runners.

Reconciliation covers a bounded window shorter than the artefact retention and
fails after publishing when a started lane has no valid record. Cancelled lanes
map to `skipped`, because cancellation deliberately abandons evidence and would
otherwise turn ordinary superseded pull-request pushes into false alarms.
`ENFORCE_SINCE` is the rollout date, so runs created before any lane could
report are not treated as loss.

## Known risks and limitations

- The series is per run attempt. The branch keeps 180 days of attempts;
  scheduled reconciliation prunes older files during publication. Compaction
  beyond that retention remains an administrative action.
- Only one matrix axis per lane is supported. A second axis needs a schema
  change and a new artefact-name dimension.
- The REST label cross-check is sound only when the label array names a pool;
  an empty or estate-specific label list is not a mismatch.
- The collector depends on `actions: read` to download another run's
  artefacts. If the repository token policy removes that scope, collection
  fails visibly rather than publishing partial data.
- A completion event lost for a rerun whose original run was created outside
  the reconciliation window leaves that attempt unpublished without an alarm.
  The scheduler seeds its window from creation time because the runs API has no
  updated-time filter. Recover the attempt with `workflow_dispatch` and the run
  id while its artefacts remain within retention; runs created before
  `ENFORCE_SINCE` are collected but not enforced.
- The lane record describes the runner the job observed; REST requested
  labels remain authoritative for the request. Both are published so a
  disagreement is visible.

## Architectural rationale

The decision keeps the domain pure and the infrastructure at the edge. The
schema, inventory, record parser, REST reader, sccache reader, join, health,
and series projection live in `chutoro-test-support/src/ci/ci_telemetry/` and
take strings as input. The binary `chutoro-test-support/src/bin/ci_telemetry/`
owns the filesystem and environment boundary and separates dispatch from
output-path identity, rendering, and the clock seam, so a query path holds no
direct clock read and each format has one owner. The read-only `health` query
is distinct from `health-write`, which makes the one writing subcommand
explicit. `scripts/ci-telemetry.sh` owns the lane environment. The collector's
orchestration shell lives in `scripts/ci-telemetry-select-runs.sh`,
`scripts/ci-telemetry-collect.sh`, and `scripts/ci-telemetry-publish.sh`, which
keeps the workflow a reviewable orchestration file within the repository's size
limit. That separation is what makes the whole pipeline testable offline and
what keeps a hostile artefact from reaching anything that can act on it.

Publishing to Git rather than a service keeps the evidence versioned beside the
code that produced it, needs no credential beyond the workflow token, and lets
a placement argument cite a path that a reviewer can fetch and diff.
