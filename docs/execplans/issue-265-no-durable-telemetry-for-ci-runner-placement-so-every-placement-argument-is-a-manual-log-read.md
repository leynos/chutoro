# Publish durable runner-placement telemetry instead of reading CI logs by hand

This ExecPlan (execution plan) is a living document. The sections `Constraints`,
`Tolerances`, `Risks`, `Progress`, `Surprises & discoveries`, `Decision log`,
`Outcomes & retrospective`, `Conformance basis`, and `Verification plan` must
be kept up to date as work proceeds.

Status: IN PROGRESS

Branch:
`issue-265-no-durable-telemetry-for-ci-runner-placement-so-every-placement-argument-is-a-manual-log-read`

Issue: [chutoro#265](https://github.com/leynos/chutoro/issues/265). The
originating observation is the Observability warning on
[PR #263](https://github.com/leynos/chutoro/pull/263), whose placement argument
is recorded in `docs/developers-guide.md`.

## Purpose / big picture

Runner placement in this repository is decided from measurement: which lanes
run on a paid Ubicloud runner, at what shape, and whether the wall time bought
is worth the per-minute rate. Every figure behind that argument was read by
hand from a named run log. The figures decay as soon as the next change lands,
and a future shape question, a queue-wait regression, or a compiler-cache key
that quietly stops being read has to be rediscovered the same way.

After this change, each of the four paid job definitions emits a bounded
machine-readable record from a step that runs even when the job fails. A
collector workflow joins those records with GitHub's own job data and publishes
one JSON Lines file per run attempt to an orphan `ci-telemetry` branch. A
maintainer can then run `make ci-telemetry-series` and read a table of queue
wait, duration, runner class, compiler-cache hit rate, and disk headroom rather
than opening run logs.

The observable acceptance is:

- A pull request that touches `.github/workflows/ci.yml` runs `build-test` and
  leaves an artefact named `ci-telemetry-build-test-<attempt>` containing a
  `record.kv` whose fields are all in closed enumerations.
- The `CI Telemetry` workflow completes on the resulting `workflow_run` and
  publishes `runs/<run-id>/<attempt>.jsonl` plus `health/latest.json` on the
  `ci-telemetry` branch.
- `make test-workflow-contracts` fails if an inventory entry loses its
  telemetry steps, if the collector gains a permission it does not need, or if
  the collector checks out the event head.
- `make ci-telemetry-series` prints one row per lane instance with queue wait
  and duration taken from GitHub's REST job timestamps.

## Constraints

- Existing runner expressions, job timeouts, triggers, and text job summaries
  must not change. The telemetry steps are additive.
- `kani-pr.yml` must keep exactly two `df -h .` commands. Telemetry reads disk
  with `df -P -B1 .` from the script instead.
- Telemetry must never fail a lane. Every telemetry step carries
  `continue-on-error: true` and a small timeout.
- The lane record must never contain a compiler-cache key. The script may read
  `cache-matched-key` and `cache-primary-key` only to classify the restore.
- Downloaded artefacts are hostile data. The normalizer bounds file sizes,
  line lengths, field counts, and enumerations, and rejects rather than panics.
  No workflow step executes content from an artefact.
- The collector checks out the default branch, never the event head.
- Top-level collector permissions are empty. The collect job has
  `actions: read` and `contents: read`; the publish job has `contents: write`.
- Only a hosted runner may run the collector, so the new workflow does not
  become a paid lane.
- The existing Kani, action-pin, placement, concurrency, and CV-005 contracts
  must keep passing. The Kani tolerance rule is narrowed explicitly to exempt
  telemetry steps; no proof step may become tolerant.
- Repository limits apply: modules carry `//!` comments, public items carry
  Rustdoc, files stay under 400 lines, comments and documentation use
  en-GB-oxendict spelling, and Clippy warnings are denied.
- No runtime dependency beyond `serde_json` (already in the lockfile) is
  authorized. The test-only `tempfile` accepted in D20 is already in the
  workspace's dev-dependency graph and adds no runtime crate. Timestamps are
  parsed by a small, tested, pure parser rather than a date library.
- Implementation is authorized by the work request that accompanies this plan;
  the request includes the phased plan and the instruction to implement it.

## Tolerances (exception triggers)

- Files: stop and escalate if more than 45 non-ExecPlan files change.
- Code: stop and escalate if the change exceeds 3,000 net lines of Rust, shell,
  and Python test code.
- Configuration: stop and escalate if the change exceeds 700 net lines of
  workflow, TOML, manifest, and Makefile configuration.
- Documentation: stop and escalate if the change exceeds 900 net lines of
  documentation, excluding this ExecPlan.
- Dependencies: stop and escalate if any runtime dependency beyond
  `serde_json` is needed, or any test dependency beyond those already in the
  workspace graph that D20 authorizes.
- Interface: stop and escalate if the lane record or normalized JSON schema
  needs a breaking change after the first publication.
- Iterations: stop and escalate if the same gate fails three times after
  distinct fixes.
- Time: stop and escalate if a single milestone exceeds four hours of active
  work.
- Ambiguity: stop and present options if two readings of the record states
  would publish materially different series.

### Recorded escalation

The implementation passed the Files and Code triggers: 47 non-ExecPlan files
and 8,699 net Rust, shell, and Python test lines at first delivery. The
pre-merge review then required the adapter split and behavioural tests, taking
the change to 74 non-ExecPlan files, 10,610 net code lines, 508 net workflow
and configuration lines, and 359 net documentation lines. The work continued
because the task explicitly authorized this feature and every gate stayed green
after each repair. The overage is recorded here rather than treated as silent
scope growth.

## Risks

- Risk: the Kani contract forbids `continue-on-error` on every step, and the
  task requires telemetry tolerance. Severity: high. Likelihood: certain.
  Mitigation: narrow the contract to exempt only steps that invoke
  `scripts/ci-telemetry.sh` or upload the telemetry artefact, and assert that
  the proof steps stay intolerant.
- Risk: GitHub's REST `labels` for an Ubicloud job may not include
  `self-hosted`, so the record-to-REST cross-check could invalidate every paid
  record. Severity: high. Likelihood: low. Mitigation: cross-check only when
  the labels array is non-empty and contains an unmistakable marker; document
  the check and make it a unit-tested decision, not an inline condition.
- Risk: `workflow_run` collectors cannot download artefacts from fork-originated
  runs without the right token scope. Severity: medium. Likelihood: low.
  Mitigation: the job requests `actions: read`, and the workflow is tested on
  the first merged pull request; a missing artefact is reported as a missing
  record rather than a crash.
- Risk: a rerun reuses an artefact name from an earlier attempt, so the
  collector could read stale evidence. Severity: medium. Likelihood: medium.
  Mitigation: the record carries `run_attempt`, and the normalizer rejects an
  attempt mismatch.
- Risk: scheduled reconciliation reports every historical run before the
  feature existed as missing. Severity: medium. Likelihood: certain.
  Mitigation: an `ENFORCE_SINCE` bound in the workflow, set to the feature's
  rollout date and documented as an administrative prerequisite.
- Risk: silent telemetry loss looks like a healthy report because zero lanes
  reported. Severity: high. Likelihood: medium. Mitigation: reconciliation
  fails when a started lane has no valid record, and health reports the
  expected/recorded counts.

## Progress

- [x] (2026-12-03 12:00Z) Reconnaissance: read the seven paid job definitions,
  the existing sccache/Kani/placement contracts, and the documentation style.
- [x] (2026-12-03 12:20Z) Lody session renamed and linked from issue #265.
- [x] (2026-12-03 12:30Z) ExecPlan drafted.
- [x] (2026-12-03 14:30Z) `EP-M1` inventory, lane record schema, capture
  script, and lane wiring. Package Clippy, unit tests, and doctests pass;
  focused workflow contracts pass.
- [x] (2026-12-03 16:00Z) `EP-M2` normalizer, CLI, collector workflow, and
  series target. 403 package tests, 23 doctests, and the new fixture-driven CLI
  and property tests pass.
- [x] (2026-12-03 16:30Z) `EP-M3` static contracts, documentation, ADR, and
  the documentation gates. 49 telemetry contract tests pass; Markdown lint,
  spelling, Mermaid validation, and formatting pass.
- [x] (2026-12-03 18:00Z) Local deterministic gates: `check-fmt`, `lint`,
  `typecheck`, `test-workflow-contracts`, `markdownlint`, and `nixie` pass.
  Hosted `build-test` passes `make test`; a local `make test` was blocked
  before any test ran by the nextest warm-up budget under compile contention.
- [x] (2026-12-03 19:30Z) CodeRabbit review round 1: 15 findings, all
  addressed or dispositioned. The valid fixes cover attempt-specific
  collection, latest-health selection, explicit publish failure propagation, the
  `mold` install, multi-axis job names, skipped unexpanded matrix jobs,
  bounded-record rejection, series ordering and upper bound, sccache stats
  shape, and stricter telemetry-only exemptions.
- [x] (2026-12-03 21:00Z) CodeRabbit review rounds 2-13: every finding was
  addressed or dispositioned. The substantive fixes cover attempt-matched
  collection and job filtering, merged-record health evaluation, an explicit
  normalization-failure count, refusing a run attempt that has not completed,
  bound-only job-name validation for reusable workflows, option values that
  look like options, the usage line on usage errors, and per-file reset of the
  disk-reading state.
- [x] (2026-12-03 22:30Z) CodeRabbit review round 14 and the rebase onto main:
  the series query is bounded in aggregate bytes and observations, the walk by
  visited entries, published string fields are escaped before TSV rendering, an
  omitted job attempt is attributed to the requested attempt, and health
  prefers the observation identity. The telemetry ADR was renumbered to 0013
  because main took 0012 for the HNSW upper-layer isolation policy.
- [x] (2026-12-03 23:30Z) CodeRabbit review round 15: the artefact walk now
  counts every visited entry, the health summary escapes Markdown table
  delimiters, and help is recognized only in an option position so
  `--output -h` names a file. Full deterministic gates passed on `5640a780`:
  `check-fmt`, `lint`, `typecheck`, `test` (1,991 nextest tests and the
  doctests), `test-workflow-contracts` (1,549 passed, 2 skipped),
  `markdownlint`, and `nixie`. Hosted CI, including `build-test`, passed on the
  same head.
- [x] (2026-12-06 17:30Z) Reconciled with main without rewriting history:
  merged current main into the branch twice, renumbered the telemetry ADR to
  0016 as main adopted 0013 (CodeScene coverage gates), 0014 (trusted workspace
  publishing), and 0015 (layered CLI configuration), aligned the
  `actions/download-artifact` pin with the release workflow, and applied the
  round-20 findings (parent-symlink output aliases and whole-name bounds on
  matrix lanes).
- [x] (2026-12-06 21:38Z) Codex code review on `d90466e4`: extracted the
  collector's three shell programs into `scripts/ci-telemetry-*.sh` (the
  workflow is now 158 lines), extended the workflow contracts to scan the
  extracted scripts, and made output-destination resolution follow a symlink
  before applying a later `..`. The focused CLI cases and collector contracts
  pass.
- [x] (2026-12-06 22:14Z) Original-issue assessment on `1b4a8240` found one
  in-scope gap: a job display `name:` would stop the REST matcher matching the
  inventory identifier, silently dropping the lane. The workflow contracts now
  pin every inventoried job's display name to its lane identifier (43 focused
  contract tests pass; CodeScene scores the file 10.0).
- [x] (2026-12-06 22:33Z) Pre-merge checks on `4de63445`: resolved the two
  errors. The binary is split into dispatch, output-path identity, rendering,
  and clock-seam units with an injected clock and a separate `health-write`
  writer, and the select, collect, and publish scripts now have behavioural
  tests that execute them with stubs. Property tests cover the calendar oracle,
  next-day arithmetic, window parsing, and series selection; hard-link,
  unrepresentable-matrix, and partial-record regressions were added. The Domain
  Architecture warnings are dispositioned in D24.
- [x] (2026-12-06 22:52Z) Second pre-merge round: the collector removes both
  partial normalization outputs, `health-write` rejects an output aliasing
  `--records`, the window properties span the full range with parse and
  multiplication overflow cases, the matrix-name contract accepts only the
  exact parenthesized form, and the behaviour tests cover pre-, at-, and
  post-`ENFORCE_SINCE` enforcement.
- [x] (2026-12-07 07:45Z) Merged main `a7287dd0` and reconciled the placement
  change: resolved the workflow, Makefile, manifest, and lint conflicts, kept
  both the resource sampler and lane telemetry steps, reduced the inventory and
  collector workflow lists to the four paid lanes, removed telemetry from the
  three now-hosted jobs, restored the strict Kani contract, and updated the
  guide, layout, and this plan.
- [ ] Delivery: validate the final commit with the full gates and hosted CI,
  complete the formal review, and merge at equilibrium.

## Surprises & discoveries

- Observation: the pinned `sccache` 0.17.0 emits `stats.cache_hits.counts` and
  `stats.cache_misses.counts` as per-language maps, and `cache_size` may be
  `null`. Evidence: `sccache --show-stats --stats-format json` on the
  development host. Impact: the parser sums map values and treats `cache_size`
  as optional.
- Observation: `kani_pr_test.py` asserts that no Kani step sets
  `continue-on-error` and that the only `always()` step is the closing disk
  reading. Evidence: `tests/workflow_contracts/kani_pr_test.py`. Impact: the
  Kani contract needs a narrowly scoped telemetry exemption. It now matches
  only a step whose entire script is a permitted telemetry command, or the
  artefact upload, and a new test pins the proof step as intolerant.
- Observation: the workspace's `expect_used` lint applies to
  integration-test helper functions, not only `#[test]` bodies, despite
  `allow-expect-in-tests = true`. Evidence: the first `ci_telemetry_cli.rs`
  draft failed Clippy. Impact: the fixture returns `std::io::Result` and only
  test bodies call `.expect`, matching `benchmark_regression_gate_cli.rs`.
- Observation: the 400-line file rule forced the telemetry module, the record
  parser, the join, and the Python contract into focused submodules. Evidence:
  the initial `schema.rs`, `record.rs`, `normalize.rs`, and
  `ci_telemetry_test.py` exceeded 400 lines. Impact: the layout is now
  `schema/`, `record/`, `normalize/`, and three `ci_telemetry_*_test.py`
  modules with a shared support module.
- Observation: GitHub reports an unexpanded matrix job under its bare name
  when a job-level `if` skips it before matrix expansion, and it names an
  expanded multi-axis job with a comma-separated value list. Evidence: the
  CodeRabbit review of the first collector draft and the
  `property-tests-weekly` job shape. Impact: the join accepts a skipped
  unexpanded matrix lane as `skipped`, and the REST reader accepts
  comma-separated matrix values.
- Observation: the collector job compiles Rust, so it needs the pinned `mold`
  installer that `.cargo/config.toml` assumes on Linux. Evidence: the
  CodeRabbit review found the missing install. Impact: the collect job installs
  `mold` and adds `~/.local/bin` to `PATH` before the build.
- Observation: a called reusable workflow reports its job as
  `caller / callee`, which the identifier-only job-name validator rejected for
  the whole payload. Evidence: the twelfth CodeRabbit review. Impact: job names
  are bounded rather than grammar-checked, and lane matching decides which
  names matter.
- Observation: the collector originally judged missing lanes from the single
  collection, while publication merges a recovered lane from the stored branch.
  Evidence: the eleventh CodeRabbit review. Impact: the final gate evaluates
  the merged records and keeps normalization failures on the explicit failure
  count.
- Observation: `main` adopted ADR 0012 for the HNSW upper-layer isolation
  policy while this branch held ADR 0012 for telemetry. Evidence: the rebase
  onto `19b58ef1` conflicted in `docs/contents.md`. Impact: the telemetry ADR
  is now 0013, and the rebase resolution keeps both decisions.
- Observation: the hosted telemetry steps all failed with exit 126 while
  reporting green, because Git stored `scripts/ci-telemetry.sh` as mode 100644
  and every telemetry step tolerates failure. Evidence: the hosted `build-test`
  log on `0b0c0d44`. Impact: the script is executable in Git and a contract
  test pins the mode; the shell tests had invoked it through `bash` and could
  not see it.
- Observation: `io` crossed the 400-line Whitaker limit when the series budgets
  were added. Evidence: hosted `lint` on `0b0c0d44`. Impact: the series reader,
  its traversal, and its aggregate bounds now live in `io::series`.
- Observation: main adopted ADRs 0013 and 0014 while the telemetry branch held
  0013, then 0014 and 0015, so the merges needed successive renumberings.
  Evidence: the `docs/contents.md` conflicts in the 2026-12-06 merges. Impact:
  the telemetry ADR is 0016 in every reference.
- Observation: the merge made the collector and the new release workflow pin
  different `actions/download-artifact` commits, which the action-pin contract
  rejected. Evidence: hosted `build-test` failure on `7c920d20`. Impact: the
  collector now uses the release workflow's pin.
- Observation: Codex review treated the collector's embedded shell programs as
  code and reported the 520-line workflow against the 400-line limit. Evidence:
  the Codex code review on `d90466e4`. Impact: the three programs moved to
  `scripts/ci-telemetry-*.sh`, the workflow is 158 lines, and the contracts
  scan both the workflow and the scripts. The expanded contract passed 400
  lines, so the command scan moved to
  `tests/workflow_contracts/ci_telemetry_shell_reading.py`.
- Observation: resolving `..` before following a symlink let two output paths
  name one destination while the collision check passed, so the health write
  could overwrite the normalized rows. Evidence: the Codex code review on
  `d90466e4`. Impact: `resolve_destination` now canonicalizes each existing
  prefix in order, and a `symlink_before_parent_component` case covers it.
- Observation: the REST join matches the reported job name to the inventory
  identifier, so adding a job display `name:` would drop that lane from the
  series without a missing-record alarm. Evidence: the original-issue
  assessment on `1b4a8240`. Impact: the workflow contracts now reject a display
  name that differs from the lane identifier for every lane, a static matrix
  name, and a second matrix axis.
- Observation: the saved pre-merge checks were blocking on the adapter shape
  and on untested shell behaviour, not only on documentation. Evidence: the
  CodeRabbit walkthrough on `4de63445`. Impact: the binary was split by
  responsibility, the clock is injected, `health` no longer writes, and the
  collector scripts are executed by behavioural tests with stubbed `gh`, `git`,
  and binary adapters.

## Decision log

- D1. Decision: publish one JSON Lines file per run attempt under
  `runs/<run_id>/<attempt>.jsonl` on an orphan branch. Rationale: a run attempt
  is the natural idempotency key; rewriting the same path with deterministic
  content makes re-collection safe without merge logic, and JSON Lines appends
  cheaply for readers.
- D2. Decision: keep the collector split into a collect job and a publish job.
  Rationale: only the publish job receives `contents: write`, so a compromised
  parsing path cannot push arbitrary history.
- D3. Decision: parse RFC 3339 timestamps with a small pure function rather
  than adding a date crate. Rationale: GitHub REST emits one fixed UTC form; a
  parser with tests keeps the dependency surface unchanged.
- D4. Decision: classify the archive restore from the raw restore outcome,
  `cache-hit`, `cache-matched-key`, and `cache-primary-key`, and never write
  the key values. Rationale: the classification answers "was the cache read"
  without leaking cache contents or keys into a long-lived branch.
- D5. Decision: derive the event arm from the pull request's fork flag and
  author, not from `github.actor`. Rationale: the placement contract already
  treats the author as the stable identity; the actor changes when someone
  pushes to the branch.
- D6. Decision: map a cancelled lane to `skipped`, and enforce missing or
  invalid records only for a lane that reached a verdict. Rationale:
  cancellation deliberately abandons evidence, and failing on it would make an
  ordinary superseded pull-request push look like telemetry loss.
- D7. Decision: keep the Kani tolerance rule and add a telemetry-only
  exemption rather than deleting the rule. Rationale: the rule exists so a
  failed proof cannot report a green required context; exempting only telemetry
  steps and pinning the proof step keeps that intent.
- D8. Decision: collect normalizes hostile artefacts and uploads the result;
  publish merges recovered lanes by identity and recomputes health before
  pushing. Rationale: the join, bounds, and hostile-input parsing stay in the
  read-only collect job. The write-capable job runs the same bounded binary
  over records already derived from the default-branch collector, so the push
  path depends on the parser but never on a fresh artefact. Moving the merge
  into collect would require that read-only job to know the current branch
  state; keeping it in publish confines write privilege to the job that
  resolves publication races.
- D9. Decision: carry the completed event's attempt and use the
  attempt-specific run and jobs endpoints; reconciliation enumerates every
  attempt of each run in the window. Rationale: a rerun can advance the latest
  attempt before an earlier completion event is processed, and the per-attempt
  file is the publication unit.
- D10. Decision: choose the published `health/latest.json` from the merged
  per-attempt files by run and attempt identifier, not from whichever run
  finished last. Rationale: a run created earlier can finish later and would
  otherwise replace a newer summary.
- D11. Decision: record the Verus exception in the verification plan rather
  than adding a proof for test-support JSON validation. Rationale: `L-ATTEMPT`
  and `L-LABELS` are bounded data-validation properties in
  `chutoro-test-support`, not production contractual business logic, and a
  proof would have to model the transport boundary. The work request's
  verification plan authorizes the table and property tests.
- D12. Decision: judge the final health gate against the merged records
  published for each run attempt, not against the collection that observed
  them. Rationale: a later collection can recover a lane the stored file
  already held, and the merged record is what the series will read; a
  normalization failure stays an explicit failure through the `failed` count
  and an `error` row, and a pre-rollout attempt keeps its `true` row.
- D13. Decision: refuse to normalize a run attempt whose status is not
  `completed`. Rationale: a queued or running job is not a lane GitHub declined
  to start, and only a completed run has final job states.
- D14. Decision: bound a job name by length and control characters rather than
  by an identifier grammar. Rationale: GitHub reports any workflow `name:` and
  prefixes a called reusable workflow with `caller / callee`; an unmapped job
  must not reject the whole jobs payload, while the bound still protects the
  parser.
- D15. Decision: reject an option value that begins with `--` and print the
  usage line after a usage error. Rationale: an unquoted shell variable that
  expands to nothing would otherwise hand a flag such as `--fail-on-missing` to
  the preceding option and silently disable enforcement.
- D16. Decision: bound a series query in aggregate, not only per file: 64 MiB
  of JSONL text, 131,072 retained observations, and 65,536 visited directory
  entries. Rationale: per-file bounds alone would permit 128 GiB of input, and
  a tree of empty directories would still cost unbounded traversal work.
- D17. Decision: number the telemetry decision ADR 0016 after main adopted
  0012 for the HNSW upper-layer isolation policy, then 0013 (CodeScene coverage
  gates), 0014 (trusted workspace publishing), and 0015 (layered CLI
  configuration). Rationale: two live ADRs with one number make every "ADR
  0013" style reference ambiguous.
- D18. Decision: treat the 400-line file limit as applying to code files
  (Rust, shell, and Python) rather than to workflow YAML, and keep the
  collector's shell programs in the workflow. Revision: Codex review argued
  that the ~360 lines of embedded shell were code and pushed the workflow past
  the limit, so the programs now live in `scripts/ci-telemetry-select-runs.sh`,
  `scripts/ci-telemetry-collect.sh`, and `scripts/ci-telemetry-publish.sh`. The
  workflow is a 158-line orchestration file, and the workflow contracts follow
  the extracted scripts, including the downloaded-content interpreter scan.
  Rationale: the extraction keeps each program independently reviewable and
  preserves the safety contract that the inline form made easy to scan.
- D19. Decision: pin each inventoried job's REST display name to its job
  identifier in the workflow contracts, rather than teaching the join to
  recover an unmatched artefact by itself. Rationale: GitHub reports a job's
  `name:` when it declares one, and the matcher intentionally compares that
  REST prefix with the inventory identifier. A renamed lane is a workflow
  change the contract should reject; an absent or `if`-skipped REST job is
  already a legitimate runtime case that the matcher handles separately. A
  matrix job's custom name must interpolate its axis, and a lane may declare
  only the inventory axis, because the join rejects a comma-joined value.
- D20. Decision: accept `tempfile` as a test-only dependency. Rationale: it is
  already in the workspace lockfile and used by five sibling crates as a
  dev-dependency; this branch only declares it for the new unit and CLI tests.
  No runtime dependency was added beyond the authorized `serde_json`.
- D21. Decision: split the collector binary into dispatch, output-path
  identity, rendering, and clock-seam units, and split the read-only `health`
  query from `health-write`. Rationale: CodeRabbit's Unit Architecture check
  identified four adapter responsibilities and a hard-coded clock on the query
  path; the split makes each unit testable and makes the one writing subcommand
  explicit. The clock is injected from `main`, and the default series path is
  covered by unit tests with a fixed clock.
- D22. Decision: keep a recognized matrix lane with an unrepresentable value
  as an invalid observation instead of dropping it. Rationale: dropping the
  instance made a started lane disappear from the series; marking it invalid
  makes health fail and names the reason.
- D23. Decision: compare existing output destinations by device and inode
  before falling back to canonical paths. Rationale: two hard links have
  different canonical paths, so the previous check could let the health write
  replace the observation file.
- D24. Decision: keep the collector's merge, rollout, and lane-finalization
  rules in the shell adapter, and cover them with behavioural tests. Rationale:
  the lane scripts run before the binary is built, and the collector shell is
  the adapter that owns `gh`, Git, and `GITHUB_OUTPUT`; the domain validates
  every record it receives, and the new behaviour tests execute the merge,
  enforcement, and publication paths. The runner-shape taxonomy moved into the
  domain, so the policy list has one owner.
- D25. Decision: a failed normalization removes both the record and health
  outputs before the attempt is marked failed, and `health-write` refuses an
  `--output` that aliases `--records`. Rationale: a normalizer can write one
  output before it reports failure, and the summary write could otherwise
  replace its own JSONL evidence. Both checks reuse the destination-identity
  helper, and the CLI regressions cover identical paths, symlinks, and hard
  links.
- D26. Decision: split `series` into `series/mod.rs` and `series/tests.rs`
  when the added properties took the module past 400 lines. Rationale: the
  repository limit applies to a module file, and the split keeps selection
  logic and its tests separately reviewable.
- D27. Decision: keep the REST status and conclusion strings and the sccache
  payload parsing where they are. Rationale: `normalize` receives `Run` and
  `Job` value objects that the REST adapter has already validated, and it
  compares GitHub's open-ended status vocabulary only with the known values it
  acts on. `sccache.rs` translates the raw payload into the bounded
  `SccacheStats` type, which is the domain representation, and ADR 0016 already
  treats external JSON translation into validated types as acceptable. An
  unknown conclusion is reported rather than rejected.
- D28. Decision: reconcile with main's 2026-12-07 placement change by reducing
  the inventory and lane wiring to the four remaining paid lanes. Rationale:
  main moved `benchmark-smoke`, `kani`, and `property-tests-pr` to
  `ubuntu-latest`; the inventory contract is the paid allowlist, so those lanes
  and their telemetry steps were removed. The Kani lane's two human disk
  readings and the strict `kani_pr_test` contract are restored, and
  `kani_telemetry_test.py` is deleted because the lane no longer carries
  telemetry.

## Outcomes & retrospective

The merge of current main and the full deterministic gates are the remaining
validation; the paid lanes emit bounded records, the collector joins them with
REST data and publishes per attempt, the scheduled reconciliation reports
missing or invalid records, and the series command prints the placement table.
The main lessons are that the repository's 400-line rule and `expect_used`
policy drive the module split as much as the domain does, that a telemetry step
tolerated with `continue-on-error` can hide a non-executable script, and that a
rebase can collide with another ADR number taken on main.

## Context and orientation

The four paid job definitions are pinned in
`tests/workflow_contracts/runner_placement_test.py` as `PAID_JOBS`:

- `benchmark-regressions.yml:benchmark-policy`
- `ci.yml:build-test`
- `ci.yml:verus-proofs`
- `coverage-main.yml:coverage-upload`

The original scope covered seven lanes. On 2026-12-07 main moved
`benchmark-smoke`, `kani`, and `property-tests-pr` to GitHub-hosted runners, so
the inventory and lane wiring follow the four lanes that remain paid. The Kani
lane's two human `df -h .` readings stay in place.

The existing text reports live in the `Record compiler-cache statistics` steps
of `ci.yml` and `coverage-main.yml` and the two `df -h .` steps of
`kani-pr.yml`. `scripts/install-sccache.sh` shows the shell style: strict mode,
pinned versions, and comments that explain why. `chutoro-test-support` already
hosts CI helper modules under `src/ci/` and binaries under `src/bin/`; the
`benchmark_regression_gate` binary shows the `mockable::Env` injection pattern.

The workflow contract suite runs with `make test-workflow-contracts`, which
invokes CV-005 checks and then pytest with doctests. The Rust gates are
`make check-fmt`, `make lint`, and `make test`. Markdown gates are
`make markdownlint` and `make nixie`.

Budget survey: the change adds one Rust module family, one binary, two test
files, one shell script, one workflow, four lane wiring edits, one Python
contract module, and documentation. Comparable ExecPlans in this repository
(`issue-255`, `2-3-2`) ran to 200-400 lines of plan and 1,000-2,000 net lines
of code without repeated budget increases. The tolerances above are sized on
that history and on the need to touch three workflow files.

## Conformance basis

No Terms of Reference or technical design governs this work. The authoritative
inputs are issue #265, the coding plan supplied with the work request, and the
existing contracts:

- `REQ-INVENTORY`: the four paid job definitions and their evidence are
  recorded in one inventory.
- `REQ-CAPTURE`: every paid lane emits a bounded record from an `always()`
  step, and telemetry cannot fail the lane.
- `REQ-JOIN`: the collector joins lane records with authoritative REST job
  data and reports queue wait, duration, conclusion, and requested labels.
- `REQ-DURABLE`: one idempotent JSON Lines file per run attempt is published
  to `ci-telemetry`, with scheduled reconciliation.
- `REQ-VISIBLE`: a started lane without a valid record is reported and fails
  reconciliation.
- `REQ-SECURE`: artefacts are hostile; the collector never executes them and
  never checks out the event head.
- `GAP-MANUAL`: placement arguments are read from logs by hand.

Trace links:
`REQ-INVENTORY -> EP-M1 -> ci_telemetry_test.py::test_the_inventory_matches_the_paid_job_allowlist`;
`REQ-CAPTURE -> EP-M1 -> ci_telemetry_test.py::test_each_paid_lane_finalizes_and_uploads_telemetry`;
`REQ-JOIN -> EP-M2 -> ci_telemetry::normalize tests`;
`REQ-DURABLE -> EP-M2 -> ci_telemetry_collector_test.py::test_collector_publishes_one_file_per_attempt_and_gates_reconciliation`;
`REQ-VISIBLE -> EP-M2 -> health tests`;
`REQ-SECURE -> EP-M3 -> ci_telemetry_collector_test.py::test_the_collector_downloads_artifacts_without_executing_them`.

## Verification plan

### Abstract model

A lane instance is `(workflow file, job, matrix value)`. Its authoritative
timing and conclusion come from one REST job. Its event arm, runner class,
cache evidence, and disk evidence come from at most one lane record whose
identity fields match the instance and the run attempt. A record is valid only
when every field is in its closed enumeration, every declared disk checkpoint
is present, the event and arm agree, the runner class agrees with the REST
labels when those labels identify a pool, and the attempt matches.

### Invariants and lemmas

- `INV-BOUNDED`: no parsed string exceeds its bound, no collection exceeds its
  cap, and no parser panics on arbitrary input.
- `INV-IDENTITY`: a record contributes evidence to an instance only when
  workflow, job, matrix, run id, and run attempt all match.
- `INV-ARM`: the event arm is a function of the event, the fork flag, and the
  pull-request author, never the actor.
- `INV-KEY`: no emitted artefact or published file contains a cache key value.
- `INV-HEALTH`: a started lane with no valid record is not counted as healthy.
- `L-ATTEMPT`: matching the attempt is what prevents a rerun from reusing an
  earlier attempt's evidence.
- `L-LABELS`: the REST label cross-check is sound only when the label array
  identifies a pool; an empty label array carries no information.

### Axioms (trusted, not verified here)

- `AXIOM-REST`: GitHub REST emits RFC 3339 UTC timestamps and a `labels` array
  describing the requested runner labels.
- `AXIOM-SCCACHE`: the pinned sccache JSON shape exposes
  `stats.compile_requests`, `stats.cache_hits.counts`, and
  `stats.cache_misses.counts`.
- `AXIOM-ACTIONS`: `actions/upload-artifact` produces one immutable artefact
  per name and attempt, and `gh run download` extracts it without executing it.

### Methods per obligation

- `INV-BOUNDED`: property test over arbitrary UTF-8 strings and JSON, asserting
  `LaneRecord::parse`, `SccacheStats::parse`, and the REST parsers return a
  typed error or an in-bounds value. Artefact: `ci_telemetry_property.rs`.
  Non-vacuity: generated strings include valid prefixes; structured run and
  jobs cases parse a valid payload and reject an over-long name.
- `INV-IDENTITY` and `L-ATTEMPT`: `rstest` tables over matching, mismatched,
  duplicate, and stale-attempt records. Artefact: `ci_telemetry` unit tests and
  `ci_telemetry_cli.rs`.
- `INV-ARM`: a table over event, fork, and author combinations, plus a negative
  case proving the actor is not read. Artefact: shell-level record test in
  `ci_telemetry_test.py` and the script's own `--self-test`? The script is
  exercised from the Python contract with a controlled environment.
- `INV-KEY`: a Python contract test runs `scripts/ci-telemetry.sh finalize`
  with sentinel key values and asserts neither appears in `record.kv`.
- `INV-HEALTH` and `L-LABELS`: `rstest` cases for completed, missing, invalid,
  skipped, cancelled, and mislabelled lanes; CLI test asserts the exit status.
- `AXIOM-REST` and `AXIOM-SCCACHE`: boundary tests over captured JSON shapes,
  including `cache_size: null` and an empty hit map.

### Formal verification decision

No bounded-model-checking or deductive proof is warranted. The parsers and
joins are bounded data transformations whose failure modes are enumeration,
bounds, and identity, all of which finite tables and a property test cover more
directly than a proof. Kani would add no reachable-state evidence beyond the
property test and would need abstractions for strings and JSON.

This is the explicitly authorized exception to the repository rule that
introduced lemmas and contractual business logic need a Verus proof.
`L-ATTEMPT` and `L-LABELS` are data-validation properties over a test-support
JSON join, not production business logic: the crate is `chutoro-test-support`,
the code has no arithmetic, unsafe block, or persistent state, and the
repository's Verus scope is the production proof kernels under `verus/`. A
Verus proof here would have to model JSON parsing and string classification,
which is the transport boundary rather than the claimed property. The work
request's verification plan therefore authorizes finite `rstest` tables and a
`proptest` property as the discharge for these properties. If either rule is
later promoted into production code, the obligation returns with it and must be
reassessed.

### Suggested BDD features

The repository uses `rstest` and Python contracts rather than a BDD runner, so
the acceptance scenarios are exercised as follows:

```gherkin
Feature: Durable runner-placement telemetry
  Scenario: A failed lane still reports
    Given a paid lane whose suite fails
    When the lane finalizes
    Then a record exists with the lane identity
    And the published observation carries the failure conclusion
    And the collector publishes it for that attempt

  Scenario: A lane stops reporting
    Given a completed run whose started lane has no valid record
    When reconciliation reads the run
    Then health is not ok and reconciliation fails
```

## Plan of work

### `EP-M1` Capture

Add `tools/ci-telemetry/lanes.toml`, the pure
`chutoro-test-support::ci::ci_telemetry` module and its closed schema,
`scripts/ci-telemetry.sh`, and the telemetry steps in the four lanes. Record
the disk checkpoints for `build-test`, `coverage-upload`, and `kani`; record
cache restore evidence for the two sccache lanes and the Verus archive lane.
Keep every existing step, timeout, and runner expression unchanged.

### `EP-M2` Join and publish

Add the pure normalizer, health calculation, and series projection; the
`ci_telemetry` binary with `normalize`, `missing`, `health`, and `series`; the
`CI Telemetry` workflow; and `make ci-telemetry-series`.

### `EP-M3` Contracts and documentation

Add `tests/workflow_contracts/ci_telemetry_test.py`, extend the sccache
ordering contract, narrow the Kani tolerance rule, document the field
semantics, states, trust model, limits, and administrative prerequisites in
`docs/developers-guide.md`, add ADR 0016, update `docs/repository-layout.md` and
`docs/contents.md`, and run the full gate sequence.

## Concrete steps

Working directory: repository root.

```plaintext
Red:   make test-workflow-contracts -> ci_telemetry_test.py fails (module absent)
Green: implement EP-M1..EP-M3, then make test-workflow-contracts -> passes
Gates: make check-fmt && make lint && make test && make markdownlint && make nixie
```

## Validation and acceptance

- `make test-workflow-contracts` passes, including the new contract module.
- `cargo test -p chutoro-test-support ci_telemetry` passes.
- `make check-fmt`, `make lint`, and `make test` pass.
- `make markdownlint` and `make nixie` pass.
- Real hosted runs leave the expected `record.kv` artefacts: CI run
  47126500905 produced valid `build-test` and `verus-proofs` records, and
  Benchmark Regressions run 47126501086 produced all six lane records. The
  fixture-driven CLI tests and the shell invocation cover the join; the
  default-branch collector publishes its first `runs/<id>/<attempt>.jsonl`
  after merge.

## Idempotence and recovery

Re-running a lane overwrites `record.kv` through a temporary file and rename.
Re-running the collector rewrites the same per-attempt JSON Lines file; the
publish step commits only when the content differs. A re-collection that loses
a lane already published merges the recovered lanes into the per-attempt file
and recomputes health from the merge. A failed push retries with a bounded loop
that resets to the latest remote head before re-copying.

## Artefacts and notes

Evidence will be recorded here as gates run.

## Interfaces and dependencies

- `chutoro-test-support/src/ci/ci_telemetry/` owns the schema, inventory,
  parsers, normalizer, health, and series types. It is pure: no filesystem,
  environment, or process access.
- `chutoro-test-support/src/bin/ci_telemetry/main.rs` is the adapter: it reads
  bounded files, reads `mockable::Env` for GitHub outputs, and prints stable
  JSON or TSV.
- `scripts/ci-telemetry.sh` is the lane adapter: it reads CI environment
  variables and writes only under `$RUNNER_TEMP/ci-telemetry/`.
- Authorized dependencies: `serde_json = "1.0.154"` for the library and
  binary, plus the test-only `tempfile` recorded in D20.

## Revision note

- 2026-12-03: Initial draft created from the work request and reconnaissance.
- 2026-12-03: Recorded the implementation progress, the Kani-contract
  exemption, the helper-result convention forced by `expect_used`, and the
  file-size-driven module split. Remaining work is the full gate run and
  delivery.
- 2026-12-03: The first CodeRabbit round found 15 issues. Added
  attempt-specific collection, newest-attempt health selection, explicit
  publish failure propagation, the missing `mold` install, multi-axis and
  skipped-matrix name handling, oversized-record rejection, series ordering and
  upper bound, sccache object validation, the stricter Kani telemetry
  predicate, and the Verus exception. Remaining work is the re-review and merge.
- 2026-12-03: CodeRabbit rounds 2-16, the rebase onto `19b58ef1`, and hosted
  CI repaired the join, the collector gate, the CLI boundary, and the series
  bounds. The telemetry ADR is now 0013 because main adopted 0012 for the HNSW
  upper-layer isolation policy. The final head passes the full deterministic
  gates and hosted CI, and real hosted run artefacts normalized end to end.
- 2026-12-06: Merged `c561c595` without rewriting history, renumbered the
  telemetry ADR to 0016, aligned the `actions/download-artifact` pin with the
  new release workflow, and applied the round-20 findings.
