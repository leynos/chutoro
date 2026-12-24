# 11.2.4 Add `refresh_full` with automatic full-refresh triggers and gating

This ExecPlan (execution plan) is a living document. The sections `Constraints`,
`Tolerances (exception triggers)`, `Risks`, `Progress`,
`Surprises & discoveries`, `Decision log`, `Outcomes & retrospective`,
`Conformance basis`, and `Verification plan` must be kept up to date as work
proceeds.

Status: DRAFT (design review applied; awaiting user approval). No
implementation has started.

Branch: `11-2-4-full-refresh-triggers-and-gating`

Roadmap item: `11.2.4` in `docs/roadmap.md`.

## Purpose / big picture

Chutoro is a Rust clustering library implementing FISHDBC, a hierarchical,
density-based clustering algorithm built on an approximate nearest-neighbour
graph called HNSW (hierarchical navigable small world). Its `ClusteringSession`
type maintains a clustering that grows over time. The caller appends source
indices with `session.append(&[...])`, calls `session.refresh()` to recompute
the clustering, and reads flat labels (one cluster number per point) with
`session.labels()`.

A refresh needs each point's _core distance_: the distance to its
`min_cluster_size`-th nearest neighbour. To stay cheap, `refresh()` recomputes
core distances only for newly appended points and for existing points that
appear in those new points' neighbour lists. That shortcut can miss an existing
point whose true neighbourhood improved, so stored core distances _drift_ away
from the values a from-scratch computation would give, and the labels drift
with them. Today the only remedy is to call the low-level
`recompute_core_distances_full()` and then `refresh()` by hand, and nothing
tells the caller when that is needed.

After this change a caller can do four new things.

1. Call `session.refresh_full()`. It recomputes the core distance of every
   inserted point and then runs the standard refresh path, publishing one new
   snapshot.
2. Rely on `session.refresh()` to escalate itself to a full refresh when the
   points appended since the last full refresh exceed a fraction of the dataset
   (default 25%).
3. Opt in to a second trigger: supply a _baseline_ (a reference labelling
   produced by a from-scratch batch run) with `session.set_baseline(...)`, and
   have `refresh()` escalate when the session's labels have degraded against
   it. Degradation is measured by the Adjusted Rand Index (ARI) and Normalized
   Mutual Information (NMI), two standard scores of agreement between two
   labellings where 1.0 means identical partitions.
4. Ask the session what the last refresh did and why, through
   `session.last_refresh_decision()`, and whether the next one will be
   expensive, through `session.full_refresh_due()`.

```rust
let mut session = ChutoroBuilder::new()
    .with_min_cluster_size(5)
    .with_session_refresh_policy(
        SessionRefreshPolicy::manual().with_full_refresh_policy(
            FullRefreshPolicy::default().with_ari_nmi_trigger(true),
        ),
    )
    .build_session(source)?;

session.append(&first_batch)?;
session.refresh()?;        // first refresh: every point is new, so it is full
session.append(&small_batch)?;
session.refresh()?;        // incremental unless a trigger fires
session.refresh_full()?;   // explicit full refresh, always available
```

Preserved behaviour: every successful `refresh()` or `refresh_full()` call
publishes exactly one snapshot and advances `snapshot_version()` by one (apart
from the already documented saturation at `u64::MAX`); a failed call publishes
nothing; readers are never blocked by refresh computation; the scalar and SIMD
(single instruction, multiple data) distance kernels, the core-distance
selection rule, and the batch pipeline are untouched.

Deliberately changed behaviour: with the default policy, `refresh()` now
performs a full core-distance recomputation whenever more than 25% of the
session's current points were appended since the last full refresh (that is,
once the session has grown by more than a third). This costs more time on those
calls and can change labels relative to the purely incremental path. Setting
the fraction to 1 restores the previous never-escalate behaviour.

This plan closes roadmap item 11.2.4 and the deferral recorded in
`docs/chutoro-design.md` §12.4 ("`refresh_full()` and its automatic triggers
are roadmap item `11.2.4`").

## Constraints

- Implementation begins only after the user approves this plan. The planning
  change contains this file only.
- `ClusteringSession::refresh_full` must be exactly "full core-distance
  recomputation for all inserted points, then the standard refresh path". It
  must reuse `ClusteringSession::recompute_core_distances_full`
  (`chutoro-core/src/session/core_distance.rs`) and the existing
  `rebuild_mst_labels` path. It must not run the batch pipeline, re-insert
  points, or rebuild the HNSW index.
- Numerical parity is a hard invariant. No scalar or SIMD distance kernel, no
  `core_distance_from_neighbours` rule, no `effective_ef` rule, no
  mutual-reachability weighting, and no minimum spanning tree (MST) or label
  extraction code may change. Any need to touch them stops the work.
- Every publication goes through `ClusteringSession::publish_refresh`
  (ADR-0017, `docs/adrs/adr-0017-session-snapshot-publication.md`). A refresh
  call publishes at most once, whichever trigger fires.
- The pure/impure boundary of ADR-0010
  (`docs/adrs/adr-0010-incremental-refresh-domain-boundary.md`) holds. The
  trigger and gating logic is a pure domain kernel over integers and booleans:
  no floating-point arithmetic, no `tracing`, no `metrics`, no clock, no HNSW,
  no data-source access. Logging, metric emission, and score computation live
  in the session's impure shell.
- No code file may exceed 400 lines (`AGENTS.md`). At base `682f4444` the
  nearest files are `session/core_distance.rs` (357), `session/mod.rs` (313),
  `session/refresh/mod.rs` (311) and `session/refresh_impl.rs` (268), so new
  behaviour, including the escalation orchestration, goes into new modules.
- Errors are semantic `thiserror` enums; no `.expect()` or `.unwrap()` in
  production code or shared fixtures; comments and documentation use
  en-GB-oxendict spelling; every module starts with a `//!` comment; public
  items carry Rustdoc with examples.
- Lints: the workspace denies `clippy::float_arithmetic`
  (`Cargo.toml`). The only new suppressions authorized are tightly scoped
  `#[expect(clippy::float_arithmetic, reason = "...")]` attributes, with any
  cast lint they need, on the three functions that convert between `f64` and
  parts per million (see `Interfaces and dependencies`), following the
  precedent in `chutoro-core/src/clustering_quality.rs`, and the
  `clippy::panic_in_result_fn` expectation that every Criterion benchmark entry
  point in `chutoro-benches` already carries. Any other suppression is an
  Interface tolerance breach.
- No floating-point value, quality score, or `RefreshDecision` may appear in
  a `ChutoroError` payload, because `ChutoroError` derives `Eq`.
- Authorized dependencies: none new. `rstest` 0.28, `rstest-bdd` 0.6.0-beta1,
  `proptest` 1.8.0, `insta` 1.49.0, `googletest` 0.14.4 and `pretty_assertions`
  1.4.1 are already dev-dependencies of `chutoro-core`; `criterion` 0.5.1 is
  already a dependency of `chutoro-benches`.
- Authorized public API changes (pre-1.0, no compatibility layer; all callers
  change together): the additions listed in `Interfaces and dependencies`, a new
  `ChutoroError` variant with its `ChutoroErrorCode` entry, and a `mode` label
  on the existing `chutoro.session.refresh.seconds` histogram. Existing
  signatures, including `refresh(&mut self) -> Result<()>`, do not change.
- The published crates' minimum supported Rust version (MSRV) stays 1.89.0.
- Roadmap item 11.2.3 (count-triggered refresh from `append`) and 11.2.5
  (bounded `historical_edges`) are separate, unchecked items. This plan must
  not implement them. Roadmap item 11.2.6 owns the Verus proofs of the gates;
  see decision D7.
- Completed ExecPlans under `docs/execplans/` are historical and must not be
  edited. The roadmap checkbox for 11.2.4 stays unchecked until the accepted
  deliverable and its evidence are complete.
- Do not install, upgrade, or downgrade Whitaker, Kani, or Verus tooling
  outside the repository's own `make install-*` targets, and never bypass the
  host's compile-admission wrapper.

## Tolerances (exception triggers)

The comparison base is `origin/main` at `682f4444`. Counting uses
`git diff --numstat 682f4444...HEAD -- . ':(exclude)docs/execplans/'`. All line
limits are net lines (additions minus deletions). This ExecPlan file, and any
other file under `docs/execplans/`, is excluded from every count.

Classification is by path. Code: `*.rs`, `*.feature`, `*.snap`, `*.py`,
`Makefile`, `*.mk`, and files under `proptest-regressions/`. Configuration:
`Cargo.toml`, `Cargo.lock`, other `*.toml`, `*.yml`, `*.yaml`. Documentation:
`*.md` outside `docs/execplans/`. Generated `typos.toml` changes are excluded
and, if unrelated, go in a separate base pull request.

The budgets rest on the survey in `Context and orientation`. The two nearest
plans both overran through missed scope (tests, lint-driven splits,
compile-contract fixtures), not approved growth: 11.2.1 budgeted 14 files and
+1,000 lines and delivered between 32 and 43 files depending on the counting
base; 11.2.2 budgeted 28 files, +1,300 code lines and +600 documentation lines
and delivered 41 files, +2,814 code and +393 documentation. This item has more
logic than 11.2.2. A file-by-file estimate gives about 12 production files, 20
test, feature, and snapshot files, 2 benchmark files, 4 compile-contract files
and 8 documents: 46 files before any forced split. The limits below add roughly
30% contingency. To keep the file count honest, each diagnostic enum gets one
consolidated `insta` snapshot, not one per variant.

- Files: more than 60 non-ExecPlan files changed.
- Code: more than +4,500 net lines.
- Configuration: more than +40 net lines.
- Documentation: more than +800 net lines.
- Interface: any public API change beyond `Interfaces and dependencies`,
  including any change to an existing public signature, and any lint
  suppression beyond those authorized in `Constraints`.
- Dependencies: any new dependency, or any version change.
- Architecture: any change to the HNSW index, the batch pipeline, distance
  kernels, `rebuild_mst_labels` semantics, or `SnapshotPublisher`; any second
  publication path; any `tracing`, `metrics`, floating-point arithmetic, or I/O
  in the decision kernel.
- Acceptance: the acceptance evidence is the pair of tests chosen under owner
  decision O7. If either cannot be made to pass as described, stop. Do not
  lower the 0.98 bar, swap fixtures to hide a failure, or change what
  `refresh_full` does without approval.
- Performance: if the matched benchmark shows the untriggered `refresh()` path
  slower than baseline by more than 5%, stop and apply the retain-the-baseline
  rule in `Validation and acceptance`.
- Test time: any new test taking more than 20 seconds locally (nextest
  terminates a test at 60 seconds).
- Iterations: a focused test still failing after 4 attempts at a fix.
- Time: any single milestone exceeding 8 hours of active work, excluding time
  spent queued behind the compile-admission pool.
- Ambiguity: any roadmap or design reading not settled in `Decision log` whose
  choice changes observable behaviour.

Each category is enforced independently; spare capacity in one does not offset
another.

## Risks

- Risk (materialized during planning): the roadmap's acceptance bar cannot
  be met in a way that shows `refresh_full` repairing anything. Two probes
  (`Artefacts and notes`) found that on fixtures where the incremental path has
  no core-distance drift, agreement with batch is already 1.0 and the full step
  changes nothing; on fixtures engineered to have drift, the full step moved
  ARI by less than 0.02, left it between 0.0 and 0.67, and on two fixtures
  lowered agreement with the true clusters. `refresh_full` repairs
  core-distance drift only. It cannot recover candidate edges that earlier
  refreshes discarded (`historical_edges` stays empty until 11.2.5), and the
  incrementally built HNSW index differs from the batch-built one; the probes
  suggest those differences dominate. Severity: high. Likelihood: certain on
  the fixtures tried. Mitigation: owner decision O7 chooses how acceptance is
  met; the recommended option meets the roadmap's literal bar on a batch-stable
  fixture and verifies the repair by construction on a drift fixture, and
  documents plainly that neither test shows a quality gain.
- Risk: the batch reference itself is unstable on some synthetic data. It
  split evenly spaced one-dimensional points into 10 to 28 clusters where 2 to
  4 exist. Severity: medium. Likelihood: high on tie-heavy lattices.
  Mitigation: acceptance fixtures use small deterministic jitter, and the
  characterization test asserts that the batch run recovers the generating
  clusters before using it as a reference.
- Risk: the default 25% trigger changes `refresh()` behaviour for existing
  callers and tests. Severity: medium. Likelihood: high. Mitigation: `EP-M2`
  runs the whole session suite to enumerate affected tests; each is either
  unaffected by construction, updated with a stated reason, or pinned to the
  never-escalate policy when it deliberately tests incremental behaviour. The
  users' guide documents the change and the opt-out. Owner decision O3 confirms
  it.
- Risk: a caller cannot tell which `refresh()` will be expensive.
  Severity: medium. Likelihood: high. Mitigation: `full_refresh_due()` predicts
  trigger (a) exactly; the `mode` label separates the two latency populations;
  escalations are logged at `info`. Cost is bounded: full passes happen at
  geometrically growing sizes (ratio 4/3), so over any append stream reaching
  `N` points trigger (a) performs at most about `4N` full-pass searches in
  total.
- Risk: a full-refresh storm, where a trigger fires on every refresh.
  Severity: high. Likelihood: low. Mitigation: by construction. A full refresh
  resets the appended counter, and each supplied baseline can cause at most one
  drift escalation (`INV-drift-budget`), so trigger (b) cannot fire repeatedly
  however the clusters evolve.
- Risk: after the 25% trigger arms, a data source that fails on one old row
  makes every `refresh()` fail, where before only refreshes touching that row
  failed. Severity: high. Likelihood: low. Mitigation: D11. A failed automatic
  escalation falls back to the incremental result, records the abandoned
  escalation in the decision, logs at `warn`, and increments a counter. Only an
  explicit `refresh_full()` returns the error.
- Risk: trigger (b) fires on legitimate cluster evolution rather than drift,
  or never fires on real drift. A prefix comparison against a batch baseline
  cannot fully separate the two, and a single cluster losing one point to noise
  can move both scores sharply. Severity: medium. Likelihood: medium.
  Mitigation: the trigger is off by default; each baseline fires at most once;
  the planning probes show session labels far below 0.92 against batch on drift
  fixtures, where a full refresh does not close the gap, which is the case the
  fire-once rule exists for; `EP-M0` adds a benign-growth measurement, and the
  users' guide reports the measurements instead of claiming precision.
- Risk: trigger (b) disables itself once the baseline is older than 50
  refreshes or covers less than half the points, exactly when drift is largest.
  Severity: medium. Likelihood: medium. Mitigation: this is the specified
  design (§12.4); trigger (a) remains as a backstop; the transition to stale is
  logged once at `warn` and counted; the users' guide gives an alert recipe.
  Raised with the owner as O6.
- Risk: benchmark evidence is inconclusive on a shared host, and the pull
  request itself starts the benchmark-regression workflow because its path
  filter includes `chutoro-benches/**`. The repository's history records
  5%-threshold failures rotating between benchmarks with unchanged code.
  Severity: medium. Likelihood: high. Mitigation: matched A/B runs on one host
  in one sitting; the retain-the-baseline rule; and a triage rule for the
  workflow: a red result on a benchmark this change does not touch is compared
  with the same benchmark on `main`'s latest run before any action.
- Risk: a real Criterion baseline under `target/criterion` makes the
  repository's `benchmark_smoke` test panic. Severity: low. Likelihood: high.
  Mitigation: benchmark runs set `CRITERION_HOME` to a directory under `/tmp`,
  never `make bench` in the working tree.
- Risk: file-size, complexity (`bumpy_road_function`, cognitive complexity),
  and CodeScene duplication or argument-count gates force splits late.
  Severity: low. Likelihood: high. Mitigation: modules are split up front; the
  kernel is small predicates; tests use `rstest` tables with at most four
  parameters per signature.
- Risk: ADR number 0019 is taken by another branch before this work merges.
  Severity: low. Likelihood: medium. Mitigation: check `docs/adrs/` on
  `origin/main` and open pull requests at `EP-M4`; take the next free number.
- Risk: `mdtablefix` (run by `make fmt`) merges wrapped footnote definitions.
  Severity: low. Likelihood: medium. Mitigation: recount `[^n]:` definitions
  after `make fmt` on any edited document.

## Progress

- [x] (2026-12-24 03:20Z) Branch renamed to
  `11-2-4-full-refresh-triggers-and-gating`; base confirmed as `origin/main`
  `682f4444`.
- [x] (2026-12-24 03:50Z) Reconnaissance (three Wyvern agents, CodeGraph,
  issue #430, prior ExecPlans) and tooling research completed.
- [x] (2026-12-24 04:40Z) Community-of-experts design review (three
  reviewers, six lenses) returned "revise"; findings applied in this revision.
- [x] (2026-12-24 05:30Z) Two planning-time feasibility probes run; results
  recorded in `Artefacts and notes`; acceptance approach revised (O7).
- [ ] Plan approved by the user, including owner decisions O1 to O7.
- [ ] `EP-M0` acceptance fixture characterized and benchmark target added.
- [ ] `EP-M1` explicit `refresh_full()` delivered and accepted.
- [ ] `EP-M2` appended-fraction policy and trigger delivered.
- [ ] `EP-M3` baseline, gates, and the ARI/NMI trigger delivered.
- [ ] `EP-M4` hardening evidence, documentation, ADR, and delivery closure.

## Surprises & discoveries

- Observation: the roadmap sentence about issue #430 is already satisfied.
  Evidence: issue #430 closed on 2026-12-07; both `recompute_core_distances` and
  `recompute_core_distances_full` use `par_iter` with
  `collect_ordered_outcomes`. Impact: this plan contains no parallelization
  work; the completed 11.2.1 plan's "serial until #430" note is historical.
- Observation: the design document contradicts itself on what `refresh_full`
  does. §12.4's baseline paragraph says it "performs a full batch run", while
  the same section's implemented-behaviour paragraph, the roadmap, and the
  11.1.4 plan say it is a full core-distance recomputation followed by the
  standard refresh. Evidence: `docs/chutoro-design.md` §12.4. Impact: decisions
  D1 and D2; the design text is corrected in `EP-M4`.
- Observation: roadmap gate (e) names "dtype/encoding" and "label domain"
  checks, but session labels are always `usize`. Evidence:
  `ClusteringSnapshot::labels` returns `Arc<Vec<usize>>`. Impact: gate (e) only
  has reachable failures for a caller-supplied baseline; decisions D3 and D5.
- Observation: the noise label is not a fixed sentinel. Clusters are numbered
  from 0 and noise takes the next number. Evidence:
  `chutoro-core/src/hierarchy/single_linkage/labels.rs`. Impact: every label
  Chutoro produces is below the vector length, which gives gate (e) a concrete
  domain rule (D5).
- Observation: `Chutoro::run` returns `ClusterId(u64)` assignments, not a
  `usize` label vector. Evidence: `chutoro-core/src/result.rs`. Impact: a
  caller converts batch output before `set_baseline`; the users' guide shows
  how.
- Observation: every `ChutoroError` variant must also appear in the
  `define_error_codes!` table, the users' guide error-code table, and
  `chutoro-core/tests/errors.rs`. Evidence: `chutoro-core/src/error.rs`,
  `chutoro-core/tests/users_guide_error_codes.rs`. Impact: `EP-M3` scope.
- Observation: no contract ties `[[bench]]` targets to the regression
  workflow matrix, and `benchmark_smoke.rs` names its benchmarks explicitly.
  Evidence: `tests/workflow_contracts/`,
  `.github/workflows/benchmark-regressions.yml`. Impact: adding a benchmark
  target breaks no gate.
- Observation: `refresh_full` removes core-distance drift but does not move
  agreement with a batch run on any fixture tried, and the batch run fragments
  tie-heavy lattices. Evidence: the two probes in `Artefacts and notes`.
  Impact: the roadmap acceptance criterion cannot show repair; owner decision
  O7; the users' guide must not present a full refresh as a quality guarantee.
- Observation: `refresh_every_n` (11.2.3) is stored but never read, and
  `last_refresh_len` is written but never read. Evidence:
  `chutoro-core/src/session/config.rs`,
  `chutoro-core/src/session/refresh_impl.rs`. Impact: no dependency. The
  triggers here are evaluated inside `refresh()`, so they will apply when
  11.2.3 calls `refresh()` from `append`; that item will need
  `full_refresh_due()` to keep `append` latency predictable.

## Decision log

- D1. Decision: `refresh_full()` is a full core-distance recomputation
  followed by the standard refresh. It is not a batch run. Rationale: the
  roadmap item, §12.4's implemented-behaviour paragraph, and the 11.1.4 plan
  agree; a batch run inside the session would build a second index and belongs
  to 11.3.1 (`from_source`). The rejected reading is §12.4's `manual_only`
  sentence, corrected in `EP-M4`. Date/Author: 2026-12-24, planning agent.
- D2. Decision (owner decision O1, recommended): the only baseline is one the
  caller supplies with `set_baseline`. A full refresh does not record its own
  labels as a baseline. Each supplied baseline can cause at most one drift
  escalation; after that it is marked spent until replaced. Rationale: §12.4
  and the roadmap speak of a "batch baseline", and under D1 the session never
  produces batch labels, so its own labels are not one. The first draft of this
  plan had every full refresh self-capture a baseline; the design review showed
  that comparing new labels with the session's own older labels measures
  ordinary label churn, not drift, can fire on every refresh during legitimate
  cluster evolution, and silently overwrites a caller's batch baseline. The
  strongest alternative is an origin-tagged baseline (self-captured baselines
  replaced by each full refresh, supplied ones kept); it restores §12.4's
  `manual_only` mode at the cost of a larger state model and the churn problem
  for self-captured baselines. A third option, self-capture only with no
  `set_baseline`, is smallest but leaves gate (e) unreachable and the signal
  weakest. Date/Author: 2026-12-24, planning agent after design review;
  awaiting owner.
- D3. Decision: `set_baseline(labels, snapshot_version)` takes the caller's
  `usize` labels and the `snapshot_version()` the caller observed when it took
  the data for its batch run. Rationale: a batch run takes time, so stamping
  the baseline with the version at the moment of the call would understate its
  age. A version above the session's current one is rejected at the boundary,
  so the age subtraction cannot underflow. Accepting a `ClusteringSnapshot` was
  rejected because batch output is not one. Date/Author: 2026-12-24, planning
  agent.
- D4. Decision: the design's `baseline_mode` enum, `periodic_sampled` mode,
  `baseline_refresh_every_n`, and the 5% holdout are out of scope. Rationale:
  they appear only in the design, not in roadmap item 11.2.4, and the sampled
  mode needs a batch pipeline over a subset. `EP-M4` marks them deferred in the
  design text. Whether they get a roadmap item is owner decision O5.
  Date/Author: 2026-12-24, planning agent.
- D5. Decision: gate (e) is checked once, when a baseline is supplied, by a
  validating constructor: the label vector is non-empty, and every label is
  below the vector length. "dtype/encoding" is discharged by the type system
  (`usize` labels). "Dimensionality" at comparison time is the rule that the
  baseline length must not exceed the session's point count, which is gate
  (d)'s incompatibility check. A rejected baseline leaves the previous one in
  place. Rationale: parsing once at the boundary means the kernel never sees a
  malformed baseline, so there is no dead "malformed" state to scan for on
  every refresh. The domain rule holds for every labelling Chutoro produces and
  rejects the realistic foreign-encoding fault, a `-1` noise marker cast to
  `usize::MAX`. It does refuse sparse foreign labellings, which the caller must
  renumber; this is accepted as the meaning of the roadmap's "compatible
  domain" and documented. A density rule (labels form `0..=max`) was rejected
  as stricter with no added protection. Date/Author: 2026-12-24, planning agent
  after design review.
- D6. Decision: the new fields live in a `FullRefreshPolicy` value inside
  `SessionRefreshPolicy`, and `SessionConfig` exposes a read accessor for each
  roadmap-named field. Rationale: the roadmap says "`SessionConfig` fields";
  design §12.3 and the 11.1.2 plan say the refresh policy is extended.
  `SessionConfig::new` is crate-private and built from `ChutoroBuilder`, so the
  policy is the only caller-facing way in. Accessors on `SessionConfig` satisfy
  the roadmap's default-value tests. Date/Author: 2026-12-24, planning agent.
- D7. Decision (owner decision O2, recommended): this plan builds the trigger
  logic as pure helpers returning `BaselineCompatibility` and `RefreshDecision`
  from the start, and states the proof sketch; the Verus proofs themselves stay
  in roadmap item 11.2.6. Rationale: writing the logic imperatively only to
  extract it in 11.2.6 would be waste, and §12.4 asks for pure helpers. Proving
  them here would repeat a separate, unchecked roadmap item and add a proof
  milestone to a plan whose two predecessors each doubled their budget. Because
  of D8 the kernel is integer-only, so 11.2.6 proves the real predicates, not
  abstract placeholders. Verification here is by exhaustive case tables and
  property tests against an independent oracle. Kani was considered and
  rejected: the kernel has no `unsafe`, no loops, and no bounded structure that
  bounded model checking would cover better than a case table plus an unbounded
  proof. If the owner prefers, optional `EP-M5` folds the 11.2.6 proofs in.
  Date/Author: 2026-12-24, planning agent; awaiting owner.
- D8. Decision: fractions and thresholds are a `UnitFraction` newtype holding
  an integer number of parts per million between 0 and 1,000,000. Count gates
  are exact integer comparisons by cross-multiplication in `u128`. Quality
  scores are rounded to the nearest part per million before comparison with a
  threshold. Rationale: the first draft used `f64` fractions with
  floating-point division in the gates. The design review showed three
  problems: the workspace denies `clippy::float_arithmetic`; a rational test
  oracle disagrees with `f64` division at boundaries such as 1/10; and Verus
  has weak `f64` support (see `Artefacts and notes`), so 11.2.6 could only have
  proved the gates over abstract booleans. Integers remove an axiom, give a
  derived `Eq`, and make a threshold of exactly 1 safe, because a score that is
  one rounding error below 1 rounds to 1,000,000. The cost is a stated
  resolution of one part per million, far finer than the meaningful precision
  of the thresholds. Date/Author: 2026-12-24, planning agent after design
  review.
- D9. Decision: trigger (b) compares the candidate labels of the current
  refresh (computed, not yet published) against the baseline. Rationale: this
  keeps one publication per call and reacts in the refresh where degradation
  appears. Comparing the previously published labels would be cheaper but lags
  by one refresh. The cost is one extra MST rebuild when the trigger fires.
  Date/Author: 2026-12-24, planning agent.
- D10. Decision: the last refresh's outcome is exposed by the query
  `last_refresh_decision()`, not by changing `refresh()`'s return type. Its
  shape is `Incremental { drift_check, abandoned_escalation }` or
  `Full { reason }`. It describes the last successful refresh and is unchanged
  by a failed one. Rationale: command/query separation (`AGENTS.md`) and no
  change to an existing signature. The design sketches three variants named
  `SkipMetrics`, `RefreshIncremental`, and `RefreshFull`; that shape would
  report every ordinary default refresh as "skip metrics", which misleads.
  `EP-M4` updates the design text. Date/Author: 2026-12-24, planning agent
  after design review.
- D11. Decision: when an automatic escalation's full recomputation fails, the
  refresh falls back to the incremental result and publishes it. When an
  explicit `refresh_full()` fails, the call fails and publishes nothing.
  Rationale: without the fallback, one unreadable old row would make every later
  `refresh()` fail once trigger (a) arms, a regression in availability. Core
  distances written before the failure are valid fresher values. The appended
  counter is not reset, so the next refresh tries again; the cost of repeated
  attempts is visible through a counter and a `warn` log. Date/Author:
  2026-12-24, planning agent after design review.
- D12. Decision: the session benchmark added here is run locally for matched
  evidence and is not added to the regression workflow matrix (owner decision
  O4, recommended). Rationale: roadmap item 11.4.3 owns regression benchmarks
  for incremental refresh and requires 11.3.1. Date/Author: 2026-12-24,
  planning agent; awaiting owner.

## Outcomes & retrospective

Nothing has been implemented. This section is completed at each milestone and
at the end, including reconciliation of discoveries with
`docs/chutoro-design.md`, the new ADR, and the roadmap.

## Context and orientation

The inspected base revision is `682f4444` on `origin/main`. Line counts below
are for that revision; relocate symbols with the CodeGraph tools
(`codegraph_symbol_search`) or `rg -n '<symbol>' chutoro-core/src`.

### Where the session lives

All session code is in `chutoro-core/src/session/` and is compiled under the
`cpu` feature.

- `mod.rs` (313 lines) defines
  `ClusteringSession<D: DataSource + Send + Sync>` and its fields: `config`,
  `index` (the HNSW index), `core_distances: Vec<f32>`,
  `dirty_core_distances: Vec<bool>`, `mst_backbone`, `historical_edges` (always
  empty until 11.2.5), `pending_edges`, `published` (a `SnapshotPublisher`),
  `source: Arc<D>`, `last_refresh_len`, a test-only `refresh_pause`, and, under
  the `metrics` feature, `clock`. It also defines `point_count()` (the number
  of inserted points) and `snapshot_version()`.
- `config.rs` (136 lines) defines `SessionRefreshPolicy`, whose only field is
  `refresh_every_n: Option<NonZeroUsize>` and which derives `Clone`, `Copy`,
  `Debug`, `Default`, `Eq`, `PartialEq`; and `SessionConfig` (`Clone`, `Debug`,
  `PartialEq`), built by the crate-private
  `SessionConfig::new(execution_config, refresh_policy)`.
- `session_impl.rs` (287 lines) owns construction and
  `append(&mut self, indices: &[usize]) -> Result<()>`. `append` inserts each
  index into HNSW, extends `pending_edges`, and marks the point's core distance
  dirty. It is fail-fast: earlier inserts in the same call remain.
- `core_distance.rs` (357 lines) owns `recompute_core_distances`
  (incremental) and `recompute_core_distances_full` (every inserted point).
  Both run their searches on the caller's Rayon thread pool. The full pass
  applies its successful prefix before the lowest failing index; the
  incremental pass writes nothing unless both of its stages succeed.
- `refresh_impl.rs` (268 lines) owns `refresh(&mut self) -> Result<()>`. It
  calls the private `recompute_and_rebuild`, which runs
  `recompute_core_distances`, then a test-only pause hook (`RefreshPause`, used
  by the reader non-blocking regression tests), then the pure
  `refresh::rebuild_mst_labels`; on success it calls `publish_refresh`, the
  single publication point.
- `refresh/mod.rs` (311 lines) is the pure refresh domain: it reweights the
  retained edges by mutual reachability, rebuilds the MST with Kruskal's
  algorithm from scratch, and extracts labels.
- `snapshot.rs`, `snapshot_impl.rs`, `snapshot_reader.rs` own publication and
  the reader handle.

Session methods return the crate-wide `ChutoroError`
(`chutoro-core/src/error.rs`), a `#[non_exhaustive]` enum deriving `Clone`,
`Debug`, `Eq`, `Error`, `PartialEq`. Each variant has a stable code string in
the `define_error_codes!` table in the same file, mirrored in the users' guide
error-code table and tested by `chutoro-core/tests/errors.rs` and
`chutoro-core/tests/users_guide_error_codes.rs`.

`ChutoroBuilder` (`chutoro-core/src/builder.rs`) carries
`session_refresh_policy` and builds sessions with
`build_session(self, source: Arc<D>) -> Result<ClusteringSession<D>>`.

### Clustering-quality helpers

`chutoro-core/src/clustering_quality.rs` exports, with no feature gate,
`adjusted_rand_index`, `normalized_mutual_information`, and
`clustering_quality_score(ground_truth: &[usize], predicted: &[usize]) ->
Result<ClusteringQualityScore, ClusteringQualityError>`,
which builds one contingency table with hash maps (linear in the number of
labels) and returns both scores. NMI is normalized by the geometric mean of the
two entropies; scikit-learn's default is the arithmetic mean, which matters
only when comparing numbers with external tools. Labels are plain `usize`;
noise is treated as one more cluster. Fewer than two items scores ARI 1.0. Sums
run in hash-map iteration order, so two identical partitions can score one
rounding error away from 1.0. These helpers have no production caller today;
this plan adds the first.

### Existing tests and tools

- Unit and property tests: `chutoro-core/src/session/tests/` (fixtures in
  `common.rs`: `session_builder()`, `session_test_source_with_len(len)`,
  `make_session(builder, source_len)`), with `refresh.rs`,
  `refresh_properties.rs`, `refresh_errors.rs`, `refresh_metrics.rs`,
  `core_distance*.rs`, and a failable source in
  `tests/support/failable_source.rs`. Property tests take their case count from
  `crate::test_utils::suite_proptest_config(default_cases)`.
- Behavioural tests (`rstest-bdd`): feature files in
  `chutoro-core/tests/features/` (`session_append.feature`,
  `session_snapshot.feature`), harnesses in `chutoro-core/tests/*_bdd.rs`,
  registered in `chutoro-core/Cargo.toml` as `[[test]]` entries with
  `required-features = ["cpu"]`.
- Snapshot tests (`insta`): `chutoro-core/src/session/tests/snapshots/`.
- Public-surface contracts:
  `chutoro-compile-contracts/tests/session_api_surface.rs`, with
  `tests/trybuild/session_api_cpu_enabled.rs` and the
  `fixtures/session_api_without_cpu` crate, which asserts specific "cannot
  find" messages when the `cpu` feature is off.
- The users' guide session example is extracted by `chutoro-core/build.rs`
  from `chutoro-core/docs/session-refresh-example.md` and compiled by
  `chutoro-core/tests/users_guide_session_refresh.rs`.
- Proofs: `verus/session_core_distance.rs` and `verus/session_refresh.rs`
  (run by `make verus`); no Kani harness covers the session
  (`tools/kani/harnesses.toml`).
- Benchmarks: `chutoro-benches/` with Criterion targets `hnsw`,
  `hnsw_ef_sweep`, `edge_harvest`, `mst`, `pipeline`, `extraction`,
  `neighbour_scoring`, `dense_distance`. None touches the session. Each follows
  one pattern (see `chutoro-benches/benches/mst.rs`): a fallible
  `*_impl(c) -> Result<(), BenchSetupError>` function, discovery and nextest
  no-op probes, and `configure_short_measurement_group`. Bench targets are
  compiled by `make lint` and `make test` (`--all-targets`).
- Test time: `.config/nextest.toml` terminates a test after 60 seconds in the
  default profile.
- Gates (all Makefile targets, verified at the base): `make check-fmt`,
  `make lint` (interrogate, rustdoc, Clippy, Whitaker, yamllint, actionlint),
  `make test` (nextest plus doctests), `make test-msrv` (published crates only,
  so it does not cover `chutoro-benches`), `make markdownlint` (which runs
  `make spelling`), `make nixie`, `make fmt`, `make verus`, `make kani`.

### Documentation and skills to consult

`docs/chutoro-design.md` §12.3 to §12.7; `docs/users-guide.md` ("Use
incremental sessions", "Refresh labels", Table 11, the error-code table);
`docs/developers-guide.md` ("Session public APIs", "Snapshot publication",
"Refresh domain boundary", "Session internal architecture", "Core-distance
stages", "Benchmarks", "Whitaker lint suite", "Verus proofs");
`docs/property-testing-design.md`; `docs/rust-testing-with-rstest-fixtures.md`;
`docs/rust-doctest-dry-guide.md`;
`docs/complexity-antipatterns-and-refactoring-strategies.md`;
`docs/benchmark-dataset-retrieval.md` (relevant only if a real dataset were
used; this plan uses synthetic fixtures, so no dataset recipe is needed);
`docs/documentation-style-guide.md` (ADR format).

Skills: `rust-router`, then `rust-types-and-apis` (newtype and policy surface),
`rust-errors` (the new variant), `rust-unit-testing` (`rstest`, `googletest`,
`insta`), `proptest`, `nextest`, `rust-performance-and-layout` (benchmark
discipline), `hexagonal-architecture` (kernel and shell boundary),
`arch-decision-records` (ADR), `verus` and `kani` (only for `EP-M5` or 11.2.6),
`execplans`, `commit-message`, `pr-creation`.

### Budget survey

The 11.2.1 plan
(`docs/execplans/11-2-1-implement-clustering-session-refresh.md`) set 14 files
and +1,000 lines and records one user-approved increase after delivering 32
files; the 11.2.2 plan reports 43 files and +6,710 insertions for the same item
on a different counting base. The causes were dead-code gating, lint caps, a
file passing 400 lines, and proof and documentation milestones. The 11.2.2 plan
(`docs/execplans/11-2-2-clustering-session-labels.md`) set 28 files, +1,300
code, +8 configuration and +600 documentation, and delivered 41 files, +2,814
code, +6 configuration and +393 documentation after one approved increase. Both
are missed scope. The lessons applied here: budget tests at roughly twice the
production code, split modules before the size gate forces it, count
compile-contract fixtures and feature files from the start, and never commit a
helper before its first caller.

## Conformance basis

Upstream artefacts, all inspected at `682f4444`:

- `docs/roadmap.md` item 11.2.4 (and neighbours 11.2.3, 11.2.5, 11.2.6,
  11.4.5).
- `docs/chutoro-design.md` §12.4 (core-distance drift, triggers, baseline
  contract, staleness, overlap, pure helpers) and §12.6.
- ADR-0010 (refresh domain boundary) and ADR-0017 (snapshot publication).
- `AGENTS.md` (code, test, and documentation rules).
- There is no Terms of Reference document for this work.

Requirements derived from them:

- `REQ-full`: `refresh_full()` recomputes every inserted point's core
  distance, then runs the standard refresh, publishing once.
- `REQ-accept`: after `refresh_full()`, ARI and NMI against a batch run are at
  least 0.98 on a dataset that went through at least 50 incremental refresh
  cycles.
- `REQ-trigger-a`: a refresh escalates to full when points appended since the
  last full refresh, divided by the current point count, exceed a configurable
  fraction (default 0.25).
- `REQ-trigger-b`: when `enable_ari_nmi_trigger` is true (default false), the
  refresh decision path scores current labels against the baseline and
  escalates when ARI is below `ari_threshold` or NMI is below `nmi_threshold`
  (defaults 0.92).
- `REQ-gate-d`: trigger (b) is skipped when the baseline is older than
  `baseline_max_age_refreshes` (default 50) refreshes or was produced on more
  points than the session holds.
- `REQ-gate-e`: label-space mismatches are rejected with a diagnostic naming
  the failed check.
- `REQ-gate-f`: trigger (b) is skipped, and the baseline treated as stale,
  when the shared point-id prefix divided by the current point count is below
  `minimum_overlap_fraction` (default 0.50).
- `REQ-defaults`: the five named fields default as stated and are readable
  from `SessionConfig`.
- `REQ-publish`: one publication per successful call, through
  `publish_refresh`.
- `REQ-parity`: algorithmic, scalar/SIMD numerical, and downstream clustering
  parity are preserved.

Gaps at the base: `GAP-no-full` (no `refresh_full`), `GAP-no-policy` (no policy
fields), `GAP-no-baseline` (no baseline state), `GAP-no-counter` (no
appended-since-full count), `GAP-no-observability` (no way to see why a refresh
escalated or predict that it will), `GAP-design-contradiction` (D1, D2, D10),
`GAP-no-session-bench`.

Trace links:

```plaintext
REQ-full, REQ-accept, GAP-no-full -> EP-M0, EP-M1
  -> session::tests::full_refresh::refresh_full_matches_batch_after_fifty_cycles,
     session::tests::full_refresh::refresh_full_repairs_core_distance_drift
REQ-trigger-a, GAP-no-policy, GAP-no-counter -> EP-M2
  -> session::tests::full_refresh_policy::*, session::refresh::decision::tests
REQ-trigger-b, REQ-gate-d, REQ-gate-e, REQ-gate-f, REQ-defaults,
  GAP-no-baseline -> EP-M3
  -> the four roadmap-named tests, session::refresh::decision::tests,
     tests/features/session_full_refresh.feature
REQ-publish, INV-single-publication -> EP-M1, EP-M2, EP-M3
  -> session::tests::full_refresh_properties::*
REQ-parity, GAP-no-session-bench -> EP-M0, EP-M4
  -> chutoro-benches/benches/session_refresh.rs, make test, make test-msrv
GAP-design-contradiction, GAP-no-observability -> EP-M1, EP-M3, EP-M4
  -> docs/chutoro-design.md §12.4, the new ADR, docs/users-guide.md
```

## Verification plan

Verification was designed before the implementation structure. The trigger
logic is contractual business logic with integer and ordering invariants, so it
is specified first as an abstract model, and the executable design (a pure
integer kernel inside a thin shell) follows from what must be shown.

### Abstract model

Session state relevant to triggers:

- `n`: the point count, a natural number.
- `v`: the snapshot version, a natural number.
- `a`: points successfully appended since the last successful full refresh.
- `B`: the baseline, either absent or `(bv, bn, labels, spent)`: the version
  it was stamped with, its size `bn = len(labels)`, its labels, and whether it
  has already caused an escalation. A baseline exists only if it passed the
  boundary checks: `bn >= 1`, every label below `bn`, and `bv <= v` at the
  moment it was accepted.

Policy, all integers: `fa` and `fo` (appended and overlap fractions) and `ta`
and `tn` (ARI and NMI thresholds) in parts per million, 0 to 1,000,000; `on`
(trigger (b) enabled); `A` (maximum baseline age in refreshes).

Transitions:

- `append` inserting `k` points: `n' = n + k`, `a' = a + k`. A call that
  fails part-way adds only the points actually inserted.
- A successful incremental refresh: `v' = v + 1`; `a` and `B` unchanged.
- A successful full refresh: `v' = v + 1`, `a' = 0`. If it was a drift
  escalation, `B'.spent = true`; otherwise `B` is unchanged.
- `set_baseline(labels, bv)`, when accepted:
  `B' = (bv, len(labels), labels, false)`. When rejected: no change.
- A failed refresh: `v`, `a`, `B` and the published labels are unchanged.

The decision for one `refresh()` call has two phases. `v` below is the version
before the call publishes.

Phase 1, before any work: `due(a, n, fa)` holds when `a * 1,000,000 > fa * n`.
If it holds, the refresh attempts a full recomputation with reason
`AppendedFraction`. (When `n = 0`, `a = 0`, so it does not hold.)

Phase 2, after the incremental candidate labels `L` of length `n` exist.
Baseline compatibility is the first matching case:

1. trigger (b) disabled: `Disabled`;
2. no baseline: `Missing`;
3. `B.spent`: `Spent`;
4. `bn > n`: `Incompatible` (gate (d));
5. `v - bv > A`: `Stale { Age }` (gate (d));
6. `bn * 1,000,000 < fo * n`: `Stale { Overlap }` (gate (f));
7. otherwise `Fresh { overlap: bn }`.

Only for `Fresh` are ARI and NMI computed, over `L[..bn]` against `labels`. If
the helper errors or a score is not finite, the drift check is `Unavailable`.
Otherwise each score is rounded to the nearest part per million, `sa` and `sn`.
If `sa < ta` or `sn < tn` the refresh attempts a full recomputation with reason
`Drift`; else the drift check is `Passed`.

If an attempted automatic full recomputation fails, the refresh publishes the
incremental result instead and records the abandoned reason (D11); for phase 1
that means running the incremental path after the failure. `refresh_full()`
always decides `Full { Explicit }` and has no fallback.

### Invariants and lemmas

- `INV-counter`: `a <= n` in every reachable state. With `fa` at most
  1,000,000 this shows `fa = 1,000,000` disables trigger (a).
- `INV-single-publication`: every successful `refresh()` or `refresh_full()`
  advances `v` by exactly one (except at the documented `u64::MAX` saturation),
  whatever the decision; a failed call leaves `v` and the published labels
  unchanged. Establishes `REQ-publish`.
- `INV-full-idempotent`: after a successful full refresh, every inserted
  point's stored core distance equals the value a further full recomputation
  writes, and a second `refresh_full()` with no appends publishes labels equal
  to the first. Establishes `REQ-full` and `REQ-parity`.
- `INV-quiescence`: a `refresh()` directly after a successful full refresh,
  with no `append` and no `set_baseline` in between, is not full.
- `INV-drift-budget`: the number of successful drift escalations never
  exceeds the number of accepted `set_baseline` calls. This is the storm bound
  for trigger (b).
- `INV-baseline-wellformed`: every stored baseline satisfies `bn >= 1`,
  all labels below `bn`, and `bv <= v`. Establishes `REQ-gate-e` and makes the
  age subtraction safe.
- `L-totality`: for every input the kernel returns exactly one compatibility
  class and one decision, and equal inputs give equal outputs.
- `L-gate-soundness`: if scores are computed, then the trigger is enabled, a
  baseline exists and is not spent, `bn <= n`, `v - bv <= A`, and
  `bn * 1,000,000 >= fo * n`. Establishes `REQ-gate-d` and `REQ-gate-f`.
- `L-drift-soundness`: a `Drift` escalation implies the conclusion of
  `L-gate-soundness` and (`sa < ta` or `sn < tn`).
- `L-drift-completeness`: if phase 1 does not hold, compatibility is `Fresh`,
  both scores are finite, and (`sa < ta` or `sn < tn`), then a `Drift`
  escalation is attempted. Establishes `REQ-trigger-b`.
- `L-precedence`: when several gates fail at once, the reported class is the
  first in the order above. Makes diagnostics deterministic.
- `L-overlap-prefix`: in class `Fresh`, `1 <= bn <= n`, so `L[..bn]` is in
  bounds and both label slices have length `bn`.
- `L-stale-absorbing`: with the baseline and policy fixed, and `n` and `v`
  only growing, a baseline classified `Stale` is never later classified `Fresh`.
  (`Incompatible` is not absorbing: it can become compatible as `n` grows.)
  Shows the stale diagnostic fires once per baseline.
- `L-no-overflow`: every product in the kernel is computed in `u128` from
  factors below `2^64` and `2^20`, so none overflows.

### Axioms (trusted, not verified here)

- `AXIOM-quality-helpers`: `clustering_quality_score` computes ARI and NMI as
  documented, to within a few rounding errors of the exact values. Source: its
  own tests in `chutoro-core/src/clustering_quality.rs`. The repository
  boundary that depends on it is the score rounding; `EP-M3` tests that
  identical and label-permuted partitions round to exactly 1,000,000 on session
  fixtures.
- `AXIOM-core-distance-full`: `recompute_core_distances_full` writes the
  batch-rule core distance for every inserted point. Source: its tests in
  `chutoro-core/src/session/tests/core_distance.rs` and
  `verus/session_core_distance.rs`.
- `AXIOM-rebuild-deterministic`: `rebuild_mst_labels` is a deterministic pure
  function of its inputs. Source: the existing property
  `refresh_is_deterministic_for_identical_inputs`.
- `AXIOM-batch-reference`: `Chutoro::run` is the reference labelling for
  `REQ-accept`. It is itself approximate, so agreement is measured, not proved.

### Methods per obligation

- Obligation: `L-totality`, `L-gate-soundness`, `L-drift-soundness`,
  `L-drift-completeness`, `L-precedence`, `L-overlap-prefix`,
  `L-stale-absorbing`, `L-no-overflow`. Method: an `rstest` case table covering
  every compatibility class and each boundary on both sides, plus a `proptest`
  property comparing the kernel with an independent oracle. Rationale: the
  kernel is a finite decision procedure over a few integers and booleans; a
  table gives named, reviewable boundaries and the property covers their
  combinations. A proof over all inputs is assigned to 11.2.6 (D7). Domain: `n`,
  `bn` in 0 to 64 and also near `usize::MAX`; `v`, `bv` in 0 to 128 and near
  `u64::MAX`; `A` in 0 to 100; fractions, thresholds and scores from a grid
  including 0, 1,000,000, each exact boundary, and its two neighbours; baseline
  absent, spent, or present. Artefact:
  `chutoro-core/src/session/refresh/decision/tests.rs` and
  `chutoro-core/src/session/tests/full_refresh_decision_properties.rs`.
  Evidence: red while the kernel functions are stubs returning a fixed class,
  so cases fail on assertions; green afterwards. Non-vacuity: the oracle is a
  flat list of guard clauses over exact rationals (each a pair of `u128` values
  compared by cross-multiplication, written independently in the test module
  with no new dependency), structurally unlike the kernel's staged enum. A
  separate fixed-case test, not dependent on the configured proptest case
  count, asserts that a hand-built input list reaches each of the seven
  compatibility classes and both drift outcomes. Negative controls, each
  applied temporarily and reverted: change `>` to `>=` in the age gate; delete
  the overlap gate; swap gates 5 and 6; change `<` to `<=` in the threshold
  comparison. Each must fail a named table case.
- Obligation: `INV-counter`, `INV-single-publication`, `INV-quiescence`,
  `INV-drift-budget`, `INV-baseline-wellformed`. Method: a stateful `proptest`
  property over generated sequences of `append`, `refresh`, `refresh_full`, and
  `set_baseline`, checked after every step against the abstract model above.
  Rationale: these are properties of transition sequences, which case tables
  cannot enumerate. Domain: sequences of up to 24 operations on sources of up
  to 96 points, policies from a small grid (appended fraction 0.25 or 1;
  trigger (b) on or off; maximum age 2 or 50), baselines both valid and
  invalid. Case count from `suite_proptest_config(64)`. Artefact:
  `chutoro-core/src/session/tests/full_refresh_properties.rs`. Evidence: red
  before the `EP-M2` wiring (the counter is absent); green after `EP-M3`.
  Target run time under 20 seconds. Non-vacuity: a fixed-seed companion test
  asserts that one scripted sequence produces an appended-fraction escalation,
  a drift escalation, a spent baseline, and a stale baseline. Negative
  controls: remove the counter reset (`INV-quiescence` fails); never mark the
  baseline spent (`INV-drift-budget` fails). This suite is deliberately
  narrower than roadmap item 11.4.5, which owns the full stateful suite
  including `refresh_every_n` and batch bounds.
- Obligation: `INV-full-idempotent`, `REQ-full`, the D11 fallback.
  Method: parameterized unit tests, with the failable source for failures.
  Artefact: `chutoro-core/src/session/tests/full_refresh.rs` and
  `full_refresh_errors.rs`. Evidence: red (method missing) then green.
  Non-vacuity: see the repair test below.
- Obligation: `REQ-accept`, in two tests (owner decision O7, option A).
  Method: two deterministic tests on `EP-M0` fixtures. Rationale: the bar is an
  empirical agreement threshold against an approximate reference and cannot be
  proved; and the planning probes show that agreement with batch does not
  measure what `refresh_full` repairs, so the repair is verified directly.
  Artefact and evidence:
  `full_refresh.rs::refresh_full_matches_batch_after_fifty_cycles` runs at
  least 50 append-and-refresh cycles on the purely incremental path over a
  batch-stable fixture, calls `refresh_full()`, and requires ARI and NMI of at
  least 0.98 against the batch run. It also asserts that the cycle count is at
  least 50 and that the batch run recovers the generating clusters, so the
  reference is sound. It shows that a full refresh preserves agreement; it does
  not show repair, and its Rustdoc says so.
  `full_refresh.rs::refresh_full_repairs_core_distance_drift` runs the same
  cycles over a drift fixture with a narrow HNSW search width, and requires: a
  positive count of points whose stored core distance differs from a fresh full
  recomputation before the call; zero such points after it; and published
  labels equal to those of a twin session driven through
  `recompute_core_distances_full()` then `refresh()`. Non-vacuity: the positive
  drift count fails if the fixture stops producing drift, and a no-op
  `refresh_full` fails the zero-after assertion. Negative control: make
  `refresh_full` skip the full recomputation and observe the repair test fail.
- Obligation: `REQ-defaults`, `UnitFraction` validation, baseline rejection,
  diagnostic text. Method: `rstest` tables with `googletest` matchers and
  `pretty_assertions` for structural equality; one consolidated `insta`
  snapshot per diagnostic enum listing the `Display` text of every variant.
  Rationale: finite partitions; the diagnostic text is a multivariant output
  format whose consistency is part of `REQ-gate-e`. Artefact:
  `chutoro-core/src/session/tests/full_refresh_policy.rs`, `baseline.rs`, and
  `.../snapshots/`.
- Obligation: `REQ-parity` and performance.
  Method: no kernel code changes (constraint), the existing parity suites in
  `make test`, `make test-msrv`, and the matched benchmark in
  `Validation and acceptance`.

### Formal verification decision

No Verus or Kani artefact is produced by `EP-M0` to `EP-M4` (D7). The proof
sketch for roadmap item 11.2.6 is the lemma list above, stated over the
abstract model; `EP-M4` records it in `docs/chutoro-design.md` §12.4 and the
ADR so the proof structure does not live only in a proof file. The sketch has
already shaped the design: the kernel is integer-only with exact
cross-multiplied gates (D8, `L-no-overflow`); compatibility is a staged enum
with one total order of checks (`L-precedence`); malformed baselines are
excluded at the boundary so the kernel's domain is well formed
(`INV-baseline-wellformed`); overlap is the baseline size, not a recomputed
intersection (`L-overlap-prefix`); and a spent flag bounds escalations
(`INV-drift-budget`). The lemmas are hypotheses about the eventual proof
structure; 11.2.6 may refine or split them. No `assume`, `admit`, or trusted
body is introduced anywhere by this plan.

A proof would add a guarantee over all integer inputs rather than the tested
ranges. It would still leave the score rounding, the quality helpers, and the
session wiring covered by tests only.

### Suggested BDD features

Proposed file: `chutoro-core/tests/features/session_full_refresh.feature`, with
harness `chutoro-core/tests/session_full_refresh_bdd.rs` (steps under
`chutoro-core/tests/session_full_refresh_bdd/`), registered in
`chutoro-core/Cargo.toml` with `required-features = ["cpu"]`. Run with
`cargo nextest run -p chutoro-core --all-features --test
session_full_refresh_bdd`.

```gherkin
Feature: Full refresh of an incremental clustering session

  Scenario: An explicit full refresh publishes one snapshot
    Given a session with 40 appended points and one completed refresh
    When the caller requests a full refresh
    Then the snapshot version advances by exactly 1
    And the last refresh was full by explicit request

  Scenario: Appending more than a quarter of the dataset escalates a refresh
    Given a session whose last full refresh covered 40 points
    When the caller appends 14 more points
    Then a full refresh is due
    When the caller refreshes
    Then the last refresh was full by appended fraction

  Scenario: A small append stays incremental
    Given a session whose last full refresh covered 40 points
    When the caller appends 10 more points and refreshes
    Then the last refresh was incremental

  Scenario: Degraded labels against a fresh baseline escalate a refresh
    Given a session with the ARI and NMI trigger enabled
    And a supplied baseline that disagrees with the current labels
    When the caller refreshes
    Then the last refresh was full by drift

  Scenario: A baseline escalates at most once
    Given a session whose supplied baseline has already caused a full refresh
    When the caller refreshes again
    Then the last refresh was incremental
    And its drift check was skipped because the baseline is spent

  Scenario Outline: An unusable baseline prevents the drift trigger
    Given a session with the ARI and NMI trigger enabled
    And a supplied baseline that disagrees with the current labels
    And the baseline is made <condition>
    When the caller refreshes
    Then the last refresh was incremental
    And its drift check was skipped because <reason>

    Examples:
      | condition                         | reason                |
      | older than the allowed age        | the baseline is stale |
      | smaller than the required overlap | overlap is too small  |
      | larger than the session           | it is incompatible    |

  Scenario: A malformed baseline is rejected with the failed check
    Given a session with 40 appended points and one completed refresh
    When the caller supplies a baseline containing a label outside its domain
    Then the baseline is rejected naming the label-domain check
    And the drift check of the next refresh reports no baseline

  Scenario: A failed automatic escalation still publishes
    Given a session whose next refresh is due to be full
    And a data source that fails on one previously inserted point
    When the caller refreshes
    Then the snapshot version advances by exactly 1
    And the last refresh was incremental with an abandoned escalation
```

The first scenario belongs to `EP-M1`, the next two and the last to `EP-M2`,
the rest to `EP-M3`. Scenarios are added with their milestone, red first.

## Plan of work

Work proceeds test-first. Each milestone adds failing tests, the smallest
production change, then a refactor pass, and ends with the gates in
`Concrete steps`.

### `EP-M0` characterize the acceptance fixture and add the benchmark (no library change)

This milestone changes no library code, and commits nothing without a caller,
so it passes `make lint`.

Question 1: which two deterministic fixtures serve the two acceptance tests?
The planning-time probes in `Artefacts and notes` give the starting points:
well-separated clusters for the batch-stable fixture, and a densifying,
jittered fixture with `HnswParams::new(4, 8)` for the drift fixture. Add the
generators to `chutoro-core/src/session/tests/full_refresh_support.rs` and two
green characterization tests in
`chutoro-core/src/session/tests/full_refresh.rs` that use today's public calls,
`recompute_core_distances_full()` followed by `refresh()`, with the assertions
described under `REQ-accept` in `Verification plan`. Add small deterministic
jitter to the batch-stable fixture and confirm the batch run still recovers its
generating clusters. Record elapsed times; each test must be under 20 seconds.
Go: both tests pass. No-go: stop under the Acceptance tolerance and present the
measured numbers with options.

Question 2 (measurement only, recorded in `Artefacts and notes`, not gated):
with the batch labels as a baseline, do prefix ARI and NMI of the incremental
labels fall below 0.92 on a benign-growth fixture, where points are appended to
well-separated clusters? The probes already show they do on drift fixtures.
This says how trigger (b) will behave and feeds the users' guide.

Question 3: what does the existing path cost? Add the Criterion target
`chutoro-benches/benches/session_refresh.rs`, registered in
`chutoro-benches/Cargo.toml` with `harness = false`, following the harness
pattern of `chutoro-benches/benches/mst.rs`. It uses only calls that exist at
the base, so the same file compiles before and after the change. Sessions are
not `Clone`, so each measurement uses `iter_batched` with a setup closure that
builds a session over a seeded synthetic source, appends `N` points, and runs
`recompute_core_distances_full()` then `refresh()`. Groups, each at `N` of
2,000 and 8,000, sample size 10, with `RAYON_NUM_THREADS=4`:

- `incremental_refresh`: append a further 1% of `N`, then `refresh()`.
- `full_recompute_then_refresh`: `recompute_core_distances_full()` then
  `refresh()`.
- `quality_score`: `clustering_quality_score` on two label vectors of `N`
  labels.

The benchmark is not added to the regression workflow matrix (D12).

### `EP-M1` explicit `refresh_full()` (trigger (c))

Assigned: `REQ-full`, `REQ-accept`, `REQ-publish`, `GAP-no-full`; D1, D10.

Red: in `full_refresh.rs`, switch the two characterization tests to call
`refresh_full()` and add `refresh_full_publishes_exactly_one_snapshot`,
`refresh_full_is_idempotent_without_appends`, and, in `full_refresh_errors.rs`,
`refresh_full_failure_publishes_nothing`; add the first BDD scenario. They fail
to compile because the method does not exist.

Green: add `chutoro-core/src/session/full_refresh_impl.rs` holding
`refresh_full`, `last_refresh_decision`, and the orchestration. Refactor
`refresh_impl.rs` minimally: the body of `refresh` that times, measures, logs,
and publishes becomes a private `run_refresh(&mut self, plan: RefreshPlan)`,
where the crate-private `RefreshPlan` says whether to run the full
recomputation first. The test-only `RefreshPause` hook stays where it is, once
per call, after the first core-distance step and before the first rebuild, so
the reader non-blocking regressions keep their meaning. Add the public
`RefreshDecision` with variants `Incremental` and `Full { reason }` and
`FullRefreshReason::Explicit`, the crate-private field `last_decision`, and
record a decision at each successful publication. Add the `mode` label
(`incremental` or `full`) to `chutoro.session.refresh.seconds`, the counter
`chutoro.session.refresh.full_total` with label `reason`, and an `info` event
for a full refresh. Extend `session_api_cpu_enabled.rs` and the
`session_api_without_cpu` fixture for the new surface.

Refactor: keep every function single-purpose; confirm no file exceeds 400 lines.

### `EP-M2` appended-fraction policy and trigger (trigger (a))

Assigned: `REQ-trigger-a`, `GAP-no-policy`, `GAP-no-counter`; D6, D8, D11.

Before writing code, sweep for an existing equivalent of a unit-interval
newtype and of a refresh-decision helper (`codegraph_symbol_search` for
`Fraction`, `Ratio`, `Probability`, `Threshold`, `PartsPer`, `Decision`), as
`AGENTS.md` requires, and record the result in `Surprises & discoveries`.

Red: `full_refresh_policy.rs` (the appended-fraction default read through
`session.config()`; `UnitFraction::from_f64` accepting 0, 1 and interior
values, rounding to parts per million, and rejecting negative, above 1, NaN and
infinite input); phase 1 cases in
`chutoro-core/src/session/refresh/decision/tests.rs`;
`full_refresh_due_predicts_the_next_refresh`; the fallback test
`failed_automatic_escalation_publishes_incremental_result`; three BDD
scenarios; the first half of the stateful property (`INV-counter`,
`INV-single-publication`, `INV-quiescence` for trigger (a)).

Green: add `chutoro-core/src/session/full_refresh_policy.rs` with
`UnitFraction` and a `FullRefreshPolicy` that, in this milestone, has only the
appended fraction; extend `SessionRefreshPolicy` with the policy field,
`with_full_refresh_policy` and `full_refresh_policy`; add the
`appended_fraction` accessor to `SessionConfig`. Add
`chutoro-core/src/session/refresh/decision/mod.rs`, the pure kernel, with
`full_refresh_is_due`. Add the session field `appended_since_full: usize`,
incremented in `append` once per successful insert and reset only when a full
refresh publishes. Add `full_refresh_due()`. Wire phase 1 into `refresh()` with
the D11 fallback, the `abandoned_escalation` field on
`RefreshDecision::Incremental`, the counter
`chutoro.session.refresh.escalation_failures_total`, and a `warn` event.

Then run the whole session suite and list tests whose behaviour changes because
the default now escalates. For each, record in `Surprises & discoveries`
whether it is unaffected, updated, or pinned to `UnitFraction::ONE` because it
tests incremental behaviour on purpose. The acceptance tests' incremental
cycles are pinned.

### `EP-M3` baseline, gates (d) to (f), and the ARI/NMI trigger (trigger (b))

Assigned: `REQ-trigger-b`, `REQ-gate-d`, `REQ-gate-e`, `REQ-gate-f`,
`REQ-defaults`, `GAP-no-baseline`, `GAP-no-observability`; D2, D3, D5, D9.

Red: the defaults test for all five roadmap-named fields; the full kernel case
table, class-coverage test, and oracle property; the `Baseline` constructor and
`set_baseline` tests; the consolidated `insta` snapshots; the remaining BDD
scenarios; the rest of the stateful property and its scripted companion; the
test that identical and permuted partitions round to exactly 1,000,000. The
roadmap's four named unit tests appear by these names:
`stale_baseline_prevents_drift_refresh`,
`shape_mismatch_prevents_drift_refresh` (a rejected baseline leaves the trigger
with no baseline, and an oversized baseline is incompatible),
`insufficient_overlap_prevents_drift_refresh`, and
`fresh_compatible_baseline_allows_drift_refresh`.

Green: add the remaining `FullRefreshPolicy` fields, builders, and
`SessionConfig` accessors, so that fields arrive together with the behaviour
they control. Add `chutoro-core/src/session/baseline.rs` with the crate-private
`Baseline` and its validating constructor. Add `BaselineCompatibility`,
`assess_baseline`, `judge_drift`, and the `DriftCheck` type to the kernel. Add
`set_baseline`, the `ChutoroError::BaselineRejected` variant, its
`ChutoroErrorCode` entry with string `CHUTORO_BASELINE_REJECTED`, the users'
guide error-code row, and the `chutoro-core/tests/errors.rs` case. Wire phase 2
into the orchestration after the incremental rebuild: scoring borrows
`&candidate[..bn]` and the baseline's labels (no copy); a `Drift` decision runs
the full recomputation and a second rebuild before the single publication, then
marks the baseline spent. Emit the histograms
`chutoro.session.refresh.baseline_ari` and
`chutoro.session.refresh.baseline_nmi` when scores are computed, and the counter
`chutoro.session.refresh.drift_check_skipped_total` with a `reason` label from
a fixed set. Log a skipped check at `debug`, except that the first refresh on
which a baseline becomes stale, compared with the previous decision, logs once
at `warn`.

### `EP-M4` hardening evidence, documentation, and delivery closure

Run every negative control in `Verification plan` and record each transcript.
Run the matched benchmark and apply the performance rule. Run `make test-msrv`.

Documentation, each following `docs/documentation-style-guide.md`:

- New ADR
  `docs/adrs/adr-0019-full-refresh-triggers-and-baseline-contract.md` (number
  checked first): decisions D1, D2, D5, D8, D9, D10, D11, the alternatives, and
  how the proof sketch shaped the kernel. Add it to `docs/contents.md`.
- `docs/chutoro-design.md` §12.4: correct the `manual_only` sentence (D1);
  state that baselines are caller-supplied and spent after one escalation (D2);
  mark `baseline_mode`, `periodic_sampled` and `baseline_refresh_every_n`
  deferred (D4); state gate (e)'s concrete checks (D5); replace the
  three-variant `RefreshDecision` sketch (D10); add an implemented-behaviour
  paragraph for 11.2.4 with the abstract model and lemma list; reference the
  ADR.
- `docs/users-guide.md`: `refresh_full`; the policy and its defaults; the
  default behaviour change, what "25%" means, and the opt-out;
  `full_refresh_due`; `set_baseline`, including converting `ClusterId` output
  of a batch run to `usize` labels and the label-domain rule; that a baseline
  fires once and goes stale; an alert recipe on the skip counter; the `EP-M0`
  measurements of trigger (b); the geometric-mean NMI note; the limitation that
  `refresh_full` does not recover discarded edges; the new metrics and the
  `mode` label in Table 11; the error-code row. Update
  `chutoro-core/docs/session-refresh-example.md` only if the example should
  show the new call, keeping `chutoro-core/build.rs` extraction working.
- `docs/developers-guide.md`: "Session public APIs"; "Session internal
  architecture" (kernel and shell split, the single publication rule under
  escalation, the fallback); and reuse policies. `UnitFraction` is owned by the
  session policy module; another module may adopt it only by moving it to a
  shared location in a separate change. The decision kernel is the only place
  trigger and gate conditions are evaluated; callers must not restate them.
- `docs/repository-layout.md`: the new session modules and benchmark.
- `docs/roadmap.md`: tick 11.2.4 only when all evidence is recorded. Propose,
  for owner approval, rewording 11.2.6 to "add Verus proofs for the
  refresh-trigger helpers delivered by 11.2.4".

Search for stale claims with
`rg -n 'refresh_full|baseline_mode|set_baseline|SkipMetrics' docs --glob
'!docs/execplans/**'`
and reconcile each hit.

### `EP-M5` Verus proofs of the gates (optional; only if the owner selects it in O2)

Add `verus/session_refresh_decision.rs` modelling the kernel over `nat`, `int`
and `bool`, and prove `L-totality`, `L-gate-soundness`, `L-drift-soundness`,
`L-drift-completeness`, `L-precedence`, `L-overlap-prefix`, `L-stale-absorbing`
and `L-no-overflow`. Add the file to `VERUS_PROOF_FILES` in the `Makefile`, to
`docs/formal-verification-ledger.md`, and to the developers' guide. Acceptance:
`make verus` exits 0 with the new file listed; the file contains no `assume`,
`admit`, or `external_body`; each lemma with a precondition has a witness lemma
showing the precondition is satisfiable; a deliberately wrong gate order in the
model makes the proof fail; and a bridge test drives the Rust kernel and an
executable copy of the model over the case table.

## Milestones and plateaus

- `EP-M0`. Outcome: a characterized fixture, a passing characterization test,
  and a benchmark target; library behaviour unchanged. Evidence: both
  characterization tests pass; the benchmark runs. Conformance: no public API
  change; no dependency change; kernels untouched; trace links current.
  Recovery: revert the milestone commits. Remaining: everything else.
  Compatibility: none.
- `EP-M1`. Outcome: callers can run an explicit full refresh and query the
  last decision. Requirements: `REQ-full`, `REQ-accept`, `REQ-publish`.
  Evidence: the `full_refresh` tests and the first scenario pass; gates green.
  Conformance: publication only through `publish_refresh`; `refresh()` results
  unchanged; pause hook position unchanged. Recovery: revert the milestone
  commits; no persisted state exists. Remaining: automatic triggers.
  Compatibility: none.
- `EP-M2`. Outcome: `refresh()` escalates on appended fraction, predictably
  and with a safe fallback. Requirements: `REQ-trigger-a`. Evidence: policy and
  kernel tests, three scenarios, the first-half property, and the recorded list
  of behaviour-changed tests. Conformance: the kernel is pure and integer-only;
  no public field exists without behaviour. Recovery: change the default
  fraction to 1 to neutralize, or revert. Remaining: baseline and trigger (b).
  Compatibility: none.
- `EP-M3`. Outcome: the complete roadmap behaviour. Requirements:
  `REQ-trigger-b`, `REQ-gate-d`, `REQ-gate-e`, `REQ-gate-f`, `REQ-defaults`.
  Evidence: the four roadmap-named tests, the defaults test, the full table and
  properties, all scenarios, snapshots, the error-code tests. Conformance: no
  second publication; D2 and D11 hold; no unapproved interface. Recovery:
  trigger (b) defaults off, so reverting the wiring commit alone restores
  `EP-M2` behaviour. Remaining: evidence and documentation. Compatibility: none.
- `EP-M4`. Outcome: evidence recorded, documents and ADR reconciled, roadmap
  ticked. Evidence: all gates, `make test-msrv`, benchmark comparison,
  negative-control transcripts, `make markdownlint`, `make nixie`. Conformance:
  every discovery reconciled with the design and ADR. Recovery: documentation
  commits are independently revertible. Compatibility: none.

The work is delivered as one pull request; milestones are review checkpoints
within it, each a state from which work can safely continue.

## Concrete steps

All commands run from the repository root. Each gate is run sequentially, with
`pipefail`, and its output kept in a log:

```bash
set -o pipefail
B=$(git branch --show-current)
make check-fmt 2>&1 | tee "/tmp/check-fmt-chutoro-$B.out"
make lint      2>&1 | tee "/tmp/lint-chutoro-$B.out"
make test      2>&1 | tee "/tmp/test-chutoro-$B.out"
```

For documentation changes also run, in this order:

```bash
make fmt          2>&1 | tee "/tmp/fmt-chutoro-$B.out"
make markdownlint 2>&1 | tee "/tmp/markdownlint-chutoro-$B.out"
make nixie        2>&1 | tee "/tmp/nixie-chutoro-$B.out"
```

Focused commands per milestone:

```plaintext
EP-M0 green: cargo nextest run -p chutoro-core --all-features \
               -E 'test(/session::tests::full_refresh::/)'
             -> 1 test passes; elapsed time recorded
EP-M1 red:   same command -> compile error: no method `refresh_full`
EP-M1 green: same command -> all pass
EP-M2 red:   cargo nextest run -p chutoro-core --all-features \
               -E 'test(/full_refresh|refresh::decision/)'
             -> assertion failures on the default and phase 1 cases
EP-M2 green: same command -> all pass
EP-M3 red:   same command
             -> the four roadmap-named tests fail on the decision assertion
EP-M3 green: same command -> all pass
BDD:         cargo nextest run -p chutoro-core --all-features \
               --test session_full_refresh_bdd
Snapshots:   cargo insta test -p chutoro-core --all-features --review
Contracts:   cargo nextest run -p chutoro-compile-contracts
Error codes: cargo nextest run -p chutoro-core --all-features \
               --test errors --test users_guide_error_codes
MSRV:        make test-msrv 2>&1 | tee "/tmp/test-msrv-chutoro-$B.out"
```

Matched benchmark, run at `EP-M4` in one sitting. `A` is the `EP-M0` commit
(benchmark present, library unchanged) checked out in a second worktree; `B` is
the branch head. Remove the second worktree afterwards.

```bash
export RAYON_NUM_THREADS=4 CRITERION_HOME=/tmp/criterion-chutoro-11-2-4
git worktree add ../chutoro-bench-base "$EP_M0_SHA"
for round in 1 2 3; do
  (cd ../chutoro-bench-base && cargo bench -p chutoro-benches \
     --bench session_refresh -- --save-baseline "base-$round" --noplot)
  cargo bench -p chutoro-benches --bench session_refresh -- \
     --save-baseline "head-$round" --noplot
done 2>&1 | tee "/tmp/bench-chutoro-$B.out"
git worktree remove ../chutoro-bench-base
```

A build that prints `[build-limits] ... waiting for a compile slot` is queued,
not hung; wait for it. A `make test` run whose only problem is a global or
per-test timeout under compile contention is checked for `FAIL=0` before being
treated as a failure.

Commit after each green step with a message in the imperative mood. Commits
that do not complete a milestone end their body with the line `[skip ci]`; the
commit that completes a milestone omits it. Push after every commit over SSH as
described in the user's global instructions.

## Validation and acceptance

Done means all of the following are observed.

- Tests: `make test` passes; the new tests named in this plan fail before
  their milestone and pass after; the four roadmap-named tests exist and pass;
  the defaults test asserts `ari_threshold` 0.92, `nmi_threshold` 0.92,
  `enable_ari_nmi_trigger` false, `baseline_max_age_refreshes` 50,
  `minimum_overlap_fraction` 0.50, and appended fraction 0.25.
- Acceptance (as chosen under O7; option A shown):
  `refresh_full_matches_batch_after_fifty_cycles` reports ARI and NMI of at
  least 0.98 after at least 50 cycles, and
  `refresh_full_repairs_core_distance_drift` shows positive drift before, none
  after, and labels equal to the manual two-call sequence.
- Verification: every obligation in `Verification plan` has its evidence and
  negative-control transcript recorded in `Artefacts and notes`.
- Lint and format: `make check-fmt` and `make lint` pass with no suppression
  beyond those authorized in `Constraints`.
- Documentation: `make markdownlint` and `make nixie` pass.
- MSRV: `make test-msrv` passes on Rust 1.89.0 for the published crates. It
  does not cover `chutoro-benches`, which is unpublished.
- Performance, on the native host target (x86-64 Linux, the repository's
  pinned nightly and `.cargo/config.toml` flags), using the matched procedure in
  `Concrete steps`, comparing the median of the three `head` medians with the
  median of the three `base` medians:
  - `incremental_refresh` at both sizes: the head must not be more than 5%
    slower, matching the repository's regression threshold. On the head the
    setup's first refresh is full and resets the counter, so the measured 1%
    append stays incremental without any new policy call.
  - `full_recompute_then_refresh`: within 5% of base, since it runs the same
    code.
  - `quality_score`: reported, not gated. It bounds the per-refresh cost of
    trigger (b), which is off by default.
  - Retain-the-baseline rule: if the three `base` medians alone spread by
    more than 5%, the result is inconclusive. Then no performance claim is
    made; the untriggered path must be shown by code inspection to make the
    same calls as before plus integer comparisons; and if that cannot be
    shown, the restructuring of `refresh()` is reverted to the pre-change
    control flow with triggers evaluated in a wrapper around it. The owner
    may instead rerun the procedure on a quiet host.

Proof checks are separate from the ordinary gates: none is required unless
`EP-M5` is selected, in which case `make verus` is an additional acceptance
criterion for that milestone only. `make kani` is not affected by this plan.

## Idempotence and recovery

Every step is additive and re-runnable. Tests write only under `target/`;
benchmarks write under `/tmp/criterion-chutoro-11-2-4`, which is deleted
afterwards. `cargo insta` pending snapshots (`*.snap.new`) must be reviewed or
deleted before committing. Temporary negative-control edits are reverted with
`git checkout -- <file>` and confirmed with `git status --short`. Any
`proptest-regressions` file created by a seeded fault is deleted with the
fault; one created by a genuine failure is committed with its fix.

Rollback of the feature after merge: trigger (b) is off by default, and
reverting its wiring commit removes it; setting the default appended fraction
to 1 disables trigger (a); `refresh_full()` is additive. No persisted or wire
format is introduced, so no data migration exists in either direction.

## Artefacts and notes

Reconnaissance facts (2026-12-24, base `682f4444`):

```plaintext
gh issue view 430 -> state CLOSED, closedAt 2026-12-07,
  "Parallelize session core-distance recomputation"
session files: mod.rs 313, config.rs 136, core_distance.rs 357,
  refresh_impl.rs 268, session_impl.rs 287, refresh/mod.rs 311 lines
ADRs present: 0001..0018 (next free number 0019 at this revision)
```

Tooling research (Firecrawl, 2026-12-24):

- Verus compares floats by bit pattern in its main encoding and lacks
  specifications for several executable `f64` methods
  (<https://github.com/verus-lang/verus/issues/3180>,
  <https://github.com/verus-lang/verus/discussions/3692>). This motivates D8.
- scikit-learn's `normalized_mutual_info_score` defaults to the arithmetic
  mean and treats a `-1` noise label as an ordinary cluster
  (<https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html>).
  Chutoro uses the geometric mean and `usize` labels, so externally computed
  scores and labels need care; this motivates D5 and a users' guide note.
- FISHDBC (Dell'Amico, 2019, <https://arxiv.org/abs/1910.07283>) updates its
  spanning forest from a candidate-edge set with Kruskal's algorithm and has no
  full-recomputation step; `refresh_full` is a Chutoro addition, as §12.4
  already notes.

Design review (2026-12-24): three reviewers covering structure, alternatives,
contracts, scaling, failure modes, and delivery realism returned "revise".
Applied: D2 (supplied baselines only, spent after one escalation), D5 (parse
once, no malformed state), D8 (integer gates), D10 (decision shape), D11
(fallback), the error-code scope, the authorized lint expectations, the
benchmark protocol, the `EP-M0` characterization tests, `full_refresh_due`, the
`mode` label, and the raised tolerances. Not applied: a drift cooldown setting
(made unnecessary by `INV-drift-budget`).

Planning-time feasibility probes (2026-12-24, base `682f4444`, temporary test
module removed afterwards, tree left clean). Each ran 60 append-and-refresh
cycles on a one-dimensional `NumericTestSource`, compared labels with a batch
run using the same parameters, then called `recompute_core_distances_full()` and
`refresh()` and compared again. "Drifted" counts points whose stored core
distance differed from the full recomputation.

Probe 1, default HNSW parameters, `min_cluster_size` 5:

```plaintext
fixture                         n     drifted  ARI/NMI before  ARI/NMI after
F1 4 equal clusters             300   0        1.000/1.000     1.000/1.000
F2 3 clusters, unequal density  300   0        1.000/1.000     1.000/1.000
F3 4 equal clusters             1200  0        0.715/0.764     0.715/0.764
F3: batch produced 28 labels for 4 true clusters; the session produced 4.
Elapsed: 4.0 s, 3.7 s, 14.2 s.
```

Probe 2, `HnswParams::new(4, 8)` (search width 8, or 11 for `min_cluster_size`
10), fixtures built so new points improve older points' neighbourhoods without
listing them:

```plaintext
fixture                      n    drifted  vs batch before  vs batch after
G1 dense cluster marching    420  20       -0.036/0.080     -0.020/0.048
G2 as G1, min size 10        420  23        0.002/0.132      0.001/0.127
G3 densifying skeletons      450  144       0.654/0.662      0.666/0.661
G4 G3 + jitter, 3 densities  450  240       0.474/0.672      0.477/0.685

against the true clusters:   batch          session before   session after
G1                           -0.036/0.080   1.000/1.000      0.637/0.506
G2                            0.003/0.128   0.920/0.840      0.887/0.736
G3                            0.726/0.763   0.805/0.816      0.786/0.802
G4                            0.974/0.970   0.489/0.692      0.491/0.706
Elapsed: 4.7 s for all four.
```

Reading: with default parameters and a few hundred points there is no
core-distance drift to repair, because every affected older point appears in
some new point's neighbour list. With a narrow search width drift is real (up
to 240 of 450 points), the full step removes it, and agreement with batch
barely moves; on G1 and G2 agreement with the true clusters falls. Batch was a
sound reference only on G4, the jittered fixture. These are four engineered
one-dimensional fixtures, so the reading is evidence, not proof; it is enough
to show that the roadmap bar does not measure repair. Fixture generators: a
round-robin interleave of `(centre, spacing, count)` clusters for F1 to F3; a
linear congruential generator with seed 42 for the G3 and G4 fill order and
jitter of plus or minus 0.02; G3 and G4 insert a 15-point skeleton per cluster
at spacing 4, then 135 fill points per cluster at spacing 0.05 (G4: 0.05, 0.2
and 1.0).

## Interfaces and dependencies

No new dependencies. All additions are in `chutoro-core`, under the `cpu`
feature, re-exported from `chutoro-core/src/lib.rs` beside the existing session
types.

In `chutoro-core/src/session/full_refresh_policy.rs`:

```rust
/// A fraction between 0 and 1, held exactly in parts per million.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct UnitFraction(u32);

impl UnitFraction {
    pub const ZERO: Self;
    pub const ONE: Self;
    pub const fn from_parts_per_million(parts: u32)
        -> Result<Self, UnitFractionError>;
    pub fn from_f64(value: f64) -> Result<Self, UnitFractionError>;
    pub const fn parts_per_million(self) -> u32;
    pub fn get(self) -> f64;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullRefreshPolicy { /* private fields */ }

impl Default for FullRefreshPolicy { /* 0.25, false, 0.92, 0.92, 50, 0.50 */ }

impl FullRefreshPolicy {
    pub const fn with_appended_fraction(self, fraction: UnitFraction) -> Self;
    pub const fn with_ari_nmi_trigger(self, enabled: bool) -> Self;
    pub const fn with_ari_threshold(self, threshold: UnitFraction) -> Self;
    pub const fn with_nmi_threshold(self, threshold: UnitFraction) -> Self;
    pub const fn with_baseline_max_age_refreshes(self, refreshes: u64) -> Self;
    pub const fn with_minimum_overlap_fraction(self, f: UnitFraction) -> Self;
    // plus one getter per field
}
```

`UnitFractionError` is its own small `thiserror` enum; it is not a
`ChutoroError` variant and has no code table, because it is returned only by
the constructors. `from_f64`, `get`, and the score-rounding function are the
three functions authorized to carry a float-arithmetic expectation.
`SessionRefreshPolicy` keeps its derives, including `Default`, and gains
`with_full_refresh_policy` and `full_refresh_policy`. `SessionConfig` gains
`appended_fraction`, `enable_ari_nmi_trigger`, `ari_threshold`, `nmi_threshold`,
`baseline_max_age_refreshes`, and `minimum_overlap_fraction`, each delegating
to the policy.

In `chutoro-core/src/session/refresh/decision/mod.rs` (pure and integer-only):

```rust
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RefreshDecision {
    #[non_exhaustive]
    Incremental {
        drift_check: DriftCheck,
        abandoned_escalation: Option<FullRefreshReason>,
    },
    #[non_exhaustive]
    Full { reason: FullRefreshReason },
}

#[non_exhaustive]
pub enum FullRefreshReason { Explicit, AppendedFraction, Drift }

#[non_exhaustive]
pub enum DriftCheck {
    Disabled,
    Skipped(DriftCheckSkip), // Missing, Spent, Incompatible, StaleAge,
                             // StaleOverlap, Unavailable
    Passed,
}

pub(crate) enum BaselineCompatibility { /* Disabled .. Fresh(FreshBaseline) */ }

pub(crate) fn full_refresh_is_due(
    appended: usize, point_count: usize, fraction: UnitFraction) -> bool;
pub(crate) fn assess_baseline(
    baseline: Option<BaselineFacts>, session: SessionFacts,
    policy: &FullRefreshPolicy) -> BaselineCompatibility;
pub(crate) fn judge_drift(
    fresh: FreshBaseline, score: RoundedScore, policy: &FullRefreshPolicy,
) -> DriftJudgement; // WithinThresholds or Degraded
```

`FreshBaseline` can only be obtained from `assess_baseline`, so scores cannot
be judged against a baseline that failed a gate. `RoundedScore` holds ARI and
NMI in signed parts per million and is built in the shell from a finite
`ClusteringQualityScore`. The raw scores reach the caller through the
histograms and an `info` event, not through `RefreshDecision`, which keeps that
type free of floats. Each public enum implements `Display` with the diagnostic
text snapshotted in `EP-M3`.

On `ClusteringSession<D>`:

```rust
pub fn refresh_full(&mut self) -> Result<()>;
pub fn full_refresh_due(&self) -> bool;
pub fn last_refresh_decision(&self) -> Option<RefreshDecision>;
pub fn set_baseline(&mut self, labels: Arc<Vec<usize>>, snapshot_version: u64)
    -> Result<()>;                       // subject to owner decision O1
```

`set_baseline` rejects with `ChutoroError::BaselineRejected { check }`, where
`BaselineCheck` is an `Eq` enum of `Empty`,
`LabelOutsideDomain { index, label, len }` and
`VersionAhead { baseline, session }`. It leaves the previous baseline in place
on rejection. A baseline longer than the session's point count is accepted and
reported as incompatible by the gate, as §12.4 specifies. The baseline holds
the caller's `Arc`; nothing is copied.

Reuse policy: `UnitFraction` is owned by the session policy module. The
decision kernel is the single owner of trigger and gate conditions; the session
shell calls it and must not restate any condition. `refresh_full` reuses
`recompute_core_distances_full`, `rebuild_mst_labels`, `publish_refresh`, and
`clustering_quality_score` without modification.

## Owner decisions and actions

The owner alone decides the following. Recommendations are stated.

- O1. Baseline source (D2). Recommended: caller-supplied only, through
  `set_baseline`, each baseline firing at most once. Alternatives: an
  origin-tagged baseline that also self-captures at each full refresh; or
  self-capture only, with no `set_baseline`.
- O2. Keep the Verus proofs in roadmap item 11.2.6 (D7), or select optional
  `EP-M5`? Recommended: keep them in 11.2.6.
- O3. Confirm that the 25% trigger is on by default, changing what existing
  `refresh()` calls do. The roadmap states the default; this confirms the
  behaviour change is intended.
- O4. Keep the new benchmark out of the regression workflow matrix until
  11.4.3 (D12)? Recommended: yes.
- O5. Should the deferred `baseline_mode` and `periodic_sampled` design
  elements get a roadmap item (D4)? No recommendation; it is a product question.
- O6. Accept that trigger (b) disables itself once the baseline is older
  than `baseline_max_age_refreshes` or too small, as specified, with trigger
  (a) as the backstop? Recommended: accept as specified.
- O7. How is the roadmap acceptance criterion met, given the probe evidence
  that `refresh_full` removes core-distance drift without moving agreement with
  batch? Option A (recommended): two tests, one meeting the literal 0.98 bar on
  a batch-stable fixture and one verifying the repair by construction on a
  drift fixture, with the users' guide stating that a full refresh is not a
  quality guarantee. Option B: treat the criterion as unmet until bounded
  `historical_edges` (11.2.5) or batch seeding (11.3.1) exists, deliver the
  rest, and leave the roadmap box unticked. Option C: reword the roadmap
  criterion to a construction property. Changing `refresh_full` to rebuild
  edges or the index is not offered: it contradicts the item's definition. The
  same evidence bears on O3: the default trigger buys exact core distances, not
  demonstrated label quality.

Actions only the owner can take:

- Approve this plan: reply with approval and the choices for O1 to O7.
  Expected result: the status changes to `APPROVED` and `EP-M0` starts.
- If benchmark evidence is inconclusive on the shared host, run the matched
  procedure in `Concrete steps` on a quiet machine. Expected result: the
  `incremental_refresh` head median is within 5% of the base median.
- Mark the draft pull request ready and merge it after required checks pass.

## Out of scope

- Count-triggered refresh from `append` (11.2.3); bounded `historical_edges`
  (11.2.5); Verus proofs of the gates (11.2.6, unless O2 selects `EP-M5`);
  `from_source` and `new_empty` (11.3); the differential harness, regression
  benchmarks in continuous integration, and the full stateful suite (11.4).
- The `baseline_mode` and `periodic_sampled` design elements (D4), and any
  self-captured baseline (unless O1 selects it).
- Any change to HNSW, the batch pipeline, distance kernels, MST, or label
  extraction; any persistence or checkpointing of baselines; any command-line
  or provider-crate surface.
- A `SnapshotVersion` newtype (deferred to 12.1.1 by the 11.2.2 plan).

## Revision note

- 2026-12-24: initial draft from reconnaissance at `682f4444`. Reconciled
  the already satisfied #430 sentence, the `refresh_full` contradiction in
  §12.4, and the field-placement difference between roadmap and design.
- 2026-12-24: revised after the community-of-experts design review. Changed
  the baseline contract (D2), gate (e) placement (D5), fraction representation
  (D8), decision shape (D10), and escalation failure handling (D11); added the
  error-code scope, lint authorizations, a compilable benchmark protocol, a
  characterization test in `EP-M0`, and stronger non-vacuity rules; moved
  trigger (b) fields to `EP-M3`; raised tolerances. No implementation has
  started; all milestones remain.
- 2026-12-24: revised after two feasibility probes showed that `refresh_full`
  removes core-distance drift without improving agreement with batch. Split the
  acceptance evidence into a literal-bar test and a repair-by-construction
  test, added owner decision O7 and the batch-reference risk. Milestone order
  is unchanged.
