# 11.2.3 Refresh a session automatically once N points await refresh

This ExecPlan (execution plan) is a living document. The sections `Constraints`,
`Tolerances (exception triggers)`, `Risks`, `Progress`,
`Surprises & discoveries`, `Decision log`, `Outcomes & retrospective`,
`Conformance basis`, and `Verification plan` must be kept up to date as work
proceeds.

Status: IMPLEMENTED (2026-12-28), approved on 2026-12-27. The maintainer
authorized implementation under D16 and ADR 0023.

Branch: `11-2-3-count-triggered-refresh-policy`

Roadmap item: `11.2.3` in `docs/roadmap.md`.

## Purpose / big picture

Chutoro is a Rust clustering library implementing FISHDBC, a hierarchical,
density-based clustering algorithm built on an approximate nearest-neighbour
graph (HNSW). Its `ClusteringSession` type maintains a clustering that grows
over time. The caller appends source indices with `session.append(&[...])`,
calls `session.refresh()` to recompute the clustering, and reads the flat
labels (one cluster number per point) with `session.labels()`. Each successful
refresh _publishes_ a new label snapshot and advances
`session.snapshot_version()` by one.

A caller can already write a refresh policy into the session configuration:

```rust,ignore
let mut session = ChutoroBuilder::new()
    .with_min_cluster_size(2)
    .with_session_refresh_policy(
        SessionRefreshPolicy::manual().with_refresh_every_n(NonZeroUsize::new(4)),
    )
    .build_session(source)?;

session.append(&[0, 1, 2, 3])?;
assert_eq!(session.snapshot_version(), 0); // before 11.2.3
```

Before 11.2.3 the threshold was stored but inert. Only an explicit refresh
published labels and drained the accumulated candidates.

After this change the same program observes an automatic refresh:

```rust,ignore
session.append(&[0, 1, 2])?;
assert_eq!(session.snapshot_version(), 0); // three points await refresh; 3 < 4
session.append(&[3])?;
assert_eq!(session.snapshot_version(), 1); // four points awaited refresh
assert_eq!(session.labels().len(), 4);
```

This plan uses one term throughout. The _backlog_ is the number of appended
points that the published label snapshot does not yet cover:
`session.point_count() - session.labels().len()`. The rule this plan delivers
is: when `append` has inserted every index it was given, and the backlog is at
least the configured threshold `N`, `append` calls `refresh()` once before it
returns.

Preserved behaviour: with the default policy (`SessionRefreshPolicy::manual()`,
no threshold) nothing changes. `append` keeps its signature
`append(&mut self, indices: &[usize]) -> Result<()>`, stays fail-fast, and
keeps every point inserted before a failure. `refresh()` is unchanged, and
every snapshot is still published through the single `publish_refresh` path
that ADR-0017 requires.

Deliberately changed behaviour, for callers who already set a threshold: the
threshold stops being inert. `append` can now publish a snapshot, can take as
long as a refresh, and can return the errors `refresh()` returns. This is the
roadmap contract, but it is a behaviour change and is recorded in the changelog.

The work closes roadmap item 11.2.3 and makes design §12.6 ("Refresh scheduling
… Count-triggered: Refresh after every N appended points") true. It unblocks the
`refresh_every_n` part of roadmap item 11.4.5.

### What this plan does and does not authorize

It authorizes:

- reading `SessionRefreshPolicy::refresh_every_n` inside `append` and calling
  the existing `refresh()` from it;
- one crate-private decision function and one private session helper;
- removing the private, never-read field `last_refresh_len`;
- one metrics counter and one new label value on an existing counter;
- one abstract-model Verus proof file (decision `D8`), if the owner keeps it;
- one new ADR (ADR 0023, written and ratified during planning; see `D16`)
  and the documentation updates listed in `EP-M4`.

It does not authorize:

- any new public type, method or `ChutoroError` variant, or any signature
  change;
- `refresh_full`, fraction-of-dataset or ARI/NMI triggers, or new
  `SessionConfig` fields (roadmap 11.2.4);
- the `RefreshDecision` enum of design §12.5, which roadmap 11.2.4 introduces
  and whose proofs roadmap 11.2.6 owns (`D13`);
- any call to `refresh_full()` from `append`; refresh-mode selection belongs
  to `refresh()` and to roadmap 11.2.4;
- historical-edge retention (11.2.5);
- the full session state-machine suite (11.4.5), which will absorb the small
  model test introduced here;
- time-triggered refresh (design §12.6 marks it out of scope for v1);
- moving the contiguity check ahead of the core-distance recompute inside
  `refresh()` (decision `D7`; a follow-up issue is proposed instead);
- a Criterion benchmark target for session append (decision `D9`).

### Decisions the owner alone must make at approval

Each has a recommendation, and the plan is written to the recommendation. The
maintainer accepted all seven recommendations on 2026-12-26 (`D16`).

1. Trigger reading (`D2`): one refresh at the end of an `append` call, however
   large the batch, rather than one refresh at every N-th point inside a batch.
2. Error contract (`D4`): `append` returns the refresh error unchanged, and
   callers tell the two phases apart with `point_count()`. The alternative is a
   new wrapper error variant.
3. Verus proof (`D8`): keep one small model proof of the amortization bound.
   The alternative is to drop `EP-M3` and rely on the model test.
4. Contiguity hoist (`D7`): leave `refresh()` internals alone and open a
   follow-up issue.
5. Changelog (`D10`): create an `Unreleased` section in `CHANGELOG.md`, which
   has none today.
6. The budgets in `Tolerances`.
7. Landing order relative to roadmap 11.2.4 (`D15`). Both planning agents
   recommend 11.2.3 first. The order decides which item owns the shared
   composition matrix and the model extension.

Three decisions that shape this item's behaviour are owned by the roadmap
11.2.4 plan and are listed there. ADR 0023, which the maintainer ratified,
fixes the first two as recommended (the error is returned; the predictive query
is added by 11.2.4); the third stays open: whether a failed automatic full
refresh returns its error (that plan's current proposal, with which `D4` holds
for both modes) or falls back to publishing the incremental result; whether to
add the predictive query `full_refresh_due_after(additional_points)`; and that
plan's quality-agreement acceptance question, which is not part of the
composition contract. See `Composition with roadmap 11.2.4`.

## Constraints

- Implementation begins only after the user explicitly approves this plan.
- `ClusteringSession::append(&mut self, indices: &[usize]) -> Result<()>` and
  `ClusteringSession::refresh(&mut self) -> Result<()>` keep their exact
  signatures. The compile-pass fixture
  `chutoro-compile-contracts/tests/trybuild/session_api_cpu_enabled.rs` must
  keep compiling unchanged.
- Exactly one code path may publish a snapshot:
  `ClusteringSession::publish_refresh` in
  `chutoro-core/src/session/refresh_impl.rs` (ADR-0017, lines 157–159;
  developers' guide "Snapshot publication"). The automatic path must call
  `self.refresh()`; it must not call `publish_refresh`, `rebuild_mst_labels` or
  the publisher directly.
- The per-point insertion loop in `append` must not gain policy work. The
  trigger is evaluated once per `append` call, after the loop.
- With `refresh_every_n == None`, `append` must perform no additional distance
  evaluation, allocation or lock acquisition compared with the base revision.
- The backlog is derived from `point_count()` and the published snapshot
  length. No second counter of unpublished points may be introduced (a counter
  would be a second source of truth that every refresh path must remember to
  reset). Roadmap 11.2.4's `appended_since_full` measures a different quantity,
  points appended since the last full pass, and is that item's to own (`D13`).
- `append` calls `refresh()` and nothing else to publish. It must never call
  `refresh_full()` or choose a refresh mode.
- No new production or development dependency. `googletest` 0.14.4,
  `pretty_assertions` 1.4.1, `insta` 1.49.0, `proptest` 1.8.0, `rstest` 0.28,
  `rstest-bdd` and `rstest-bdd-macros` 0.6.0-beta1 are already development
  dependencies of `chutoro-core`. `proptest-state-machine` is absent from the
  workspace and must not be added.
- No new `ChutoroError` variant and no new error code.
- No `unsafe`, no `unwrap`/`expect` outside tests, and no lint suppression.
  `#[allow]` is forbidden in `verus/` as well.
- No code file may exceed 400 lines (`AGENTS.md`). At the base revision
  `chutoro-core/src/session/session_impl.rs` is 287 lines, `session/mod.rs` 313,
  `session/config.rs` 136, and `session/tests/snapshot_reader_model/mod.rs`
  376.
- Every module starts with a `//!` comment; every public item keeps Rustdoc
  with an example; comments and documentation use en-GB-oxendict spelling.
- No `assume`, `admit`, `external_body` or other trusted shortcut in the Verus
  proof. Unproved statements stay in this plan until proved.
- Tests must not mutate environment variables.
- Completed ExecPlans under `docs/execplans/` are historical and must not be
  edited. ADR-0010 and ADR-0017 decision text must not be rewritten.
- Do not install, upgrade or downgrade Whitaker; `make lint` uses the installed
  wrapper. If it is missing, ask the user.
- `typos.toml` is generated; never edit it by hand.
- The roadmap checkbox for 11.2.3 is ticked only in `EP-M4`, after the
  acceptance evidence exists.

## Tolerances (exception triggers)

Comparison base: `main` at `dd9f7307`, merged after EP-M4. The older planning
base `682f4444` includes unrelated upstream work in the diff. If the branch is
rebased before delivery, restate the base here and recount. Counting command,
run from the repository root:

```bash
git diff --numstat dd9f7307 -- . ':(exclude)docs/execplans/*'
```

Classification is whole-file:

- Code: `*.rs` anywhere (including `verus/`), `*.feature` files, `*.py` under
  `tests/workflow_contracts/`, and `Makefile`.
- Configuration: `Cargo.toml` files, `Cargo.lock`, and `.config/nextest.toml`.
- Documentation: `*.md` under `docs/` and `chutoro-core/docs/`, and
  `CHANGELOG.md`.
- This ExecPlan, and every file under `docs/execplans/`, is excluded from every
  count.

Limits, each measured as net lines (additions minus deletions) and enforced
independently; spare capacity in one category does not offset another:

- Files: if more than 30 non-ExecPlan files change, stop and escalate.
- Code: if code exceeds +2,200 net lines, stop and escalate. The landing
  order is decided (`D16`): this item lands first, so the shared composition
  matrix and the model extension belong to roadmap 11.2.4 and are not in this
  budget.
- Configuration: if configuration changes by more than +8 net lines, or
  changes anything other than one `[[test]]` block for
  `session_refresh_policy_bdd` with `required-features = ["cpu"]` in
  `chutoro-core/Cargo.toml`, stop and escalate. `Cargo.lock` must not change.
- Documentation: if documentation exceeds +500 net lines, stop and escalate.
- Interface: any new public item, any signature change, or any new
  `ChutoroError` variant requires escalation.
- Dependencies: any new dependency requires escalation.
- Architecture: publishing from any path other than `publish_refresh`, adding
  a backlog counter field, placing policy work inside the per-point loop, or
  changing what `refresh()` does requires escalation.
- Proof: if the Verus proof needs `assume`, `admit`, a trusted body, a raised
  resource limit, or more than three attempts at one verification condition,
  stop and escalate with the failing condition.
- Iterations: if a gate still fails after three fix attempts on the same
  cause, stop and escalate.
- Flakiness: if a new test fails even once on a re-run without a code change,
  stop and escalate. Do not add retries.
- Time: if a milestone takes more than six hours of active work, stop and
  escalate.
- Ambiguity: if a roadmap 11.2.4 or 11.2.6 design question (where the new
  thresholds live, the shape of `RefreshDecision`) has to be settled to finish
  this item, or if the code that has landed contradicts a clause of
  `Composition with roadmap 11.2.4`, stop and escalate.

Budget evidence. Earlier session plans set limits that proved too small. Plan
11.2.1 set 14 files and +1,000 lines and finished at 43 files and +6,710
insertions after one approved increase. Plan 11.2.2 set 28 files, +1,300 code
lines and +600 documentation lines, and finished at 41 files, +2,814 code lines
and +393 documentation lines after one approved increase. Both recorded the
cause as structural rather than added scope: splits forced by the 400-line cap,
mandatory Rustdoc examples, and test volume. Plans 11.1.1 to 11.1.4 stayed
within 8–12 file limits with no recorded increase.

This item adds about 100 lines of production code and is otherwise tests, one
proof file and documentation. The design review's independent estimate was
20–24 files and +1,600–2,000 net lines. The estimate after trimming (see `D9`)
is 22 files and about +1,500 code lines: production 100, kernel and session
unit tests 320, model test 550, behavioural test and feature 330, Verus proof
and its wiring 200. Documentation is estimated at +300. The limits carry about
45% contingency on code and 65% on documentation because both predecessors
overran by a factor of two or more. If the code limit is approached, cut in
this order and record each cut in `Decision log`: the differential example in
`EP-M2`; behavioural scenarios down to three; `EP-M3` entirely, moving the
amortization argument into Rustdoc and keeping the `N × auto ≤ s` assertion in
the model test. Never cut the kernel table, the session unit tests or the model
test.

## Risks

- Risk: a caller cannot tell whether `append` failed while inserting or while
  refreshing, because both phases can return `DataSource` and `CpuHnswFailure`.
  A caller who resends the whole batch gets `DUPLICATE_NODE`. Severity: high.
  Likelihood: medium. Mitigation: `D4` documents `point_count()` as the witness
  and the retry idiom `append(&indices[inserted..])`, and `EP-M1` pins both
  with tests.
- Risk: a skipped index makes every later `append` fail. After
  `append(&[0, 1, 3])`, `refresh()` fails with `INVALID_NODE_ID` until index 2
  is appended, and with a threshold set each later `append` pays for a full
  core-distance recompute before failing, while still inserting points.
  Severity: medium. Likelihood: low. Mitigation: documented in Rustdoc and the
  users' guide with the recovery step; a regression test; a `warn!` event; the
  `auto_refresh` error label makes it alertable. The cheaper-failure fix is
  proposed as a follow-up issue (`D7`).
- Risk: a small threshold with single-point appends makes throughput collapse,
  because each refresh reprocesses the whole edge set. Severity: medium.
  Likelihood: medium. Mitigation: Rustdoc and users' guide state the cost
  model; the amortization bound (`L-AMORTIZED`) is the most the policy can
  promise, and it bounds how often a refresh succeeds, not what the refreshes
  cost.
- Risk: once roadmap 11.2.4 exists, an automatic refresh may be a full
  refresh, so an `append` that crosses the threshold can take much longer than
  an incremental refresh. Severity: medium. Likelihood: medium. Mitigation: the
  documentation defines the cost of a triggering `append` by reference to
  `refresh()`, whatever mode that selects; the composition contract limits one
  `append` to one refresh, one full pass and one publication; the predictive
  query is an explicit requirement on 11.2.4.
- Risk: readers of the roadmap expect a refresh at every N-th point inside a
  batch. Severity: medium. Likelihood: medium. Mitigation: `D2` is an explicit
  owner decision; the contract is stated as a postcondition; callers who want
  per-boundary snapshots append with `indices.chunks(n)`.
- Risk: failure injection cannot target the refresh inside a non-empty
  `append`, because `FailableSource` is one global switch and would fail the
  insertions first. Severity: medium. Likelihood: certain. Mitigation: the
  transient branch is reached through an empty `append` that owes a refresh (see
  `Verification plan`); the non-empty branch is covered by the non-contiguous
  example. The coverage classifier names both.
- Risk: the Verus model drifts from production when 11.2.4 adds triggers.
  Severity: low. Likelihood: medium. Mitigation: the proof header and ledger
  row state the gap; the developers' guide records that whichever of 11.2.3 and
  11.2.4 lands second extends the model test and confirms the proof header
  still describes production (`D15`). The proof itself is mode-independent
  (`LINK-publish`).
- Risk: the model test exceeds nextest's 60-second slow-test limit, because
  every refresh rebuilds the tree. Severity: low. Likelihood: low. Mitigation:
  bound source length and case count; record the measured runtime.
- Risk: `make test` budget expiries under compile contention look like test
  failures. Severity: low. Likelihood: medium. Mitigation: check `FAIL=0` and
  the cause before treating an expiry as a failure.

## Progress

- [x] (2026-12-28) EP-M1 functional checkpoint. After the Clippy repairs, 120
      focused
  tests passed. Formatting, lint, Markdown, Mermaid and spelling passed. The
  80-minute nextest global timeout stopped `dataset_recipe_phase_order` after
  1,228 passes, leaving 1,465 unrun. After escalation the maintainer directed
  continuation. The unchanged local gate passed 2,694 tests with one skipped
  and passed workspace doctests. Pushed `7d67d4f1` with no gate exception.
- [x] (2026-12-28) Extracted `insert_point` after the functional checkpoint.
  All 120 focused tests and 2,694 workspace tests passed with one workspace
  skip. Doctests and the remaining gates passed. Pushed `d5a56913`.
- [x] (2026-12-28) Reviewed all 16 changed files. Completed the threshold
  table, typed the scenario errors and reconciled C3 with ADR 0023. The
  generated partition and manual reset checks belong to the sequence model in
  EP-M2.

- [x] (2026-12-24 03:48Z) Reconnaissance, draft design, expert design review
  and initial draft completed.
- [x] (2026-12-26) Composition contract with roadmap 11.2.4 (PR #559)
  recorded; plan revised. No implementation.
- [x] (2026-12-26) Maintainer accepted owner decisions 1–7 and ratified
  ADR 0023, which this branch now contains. `origin/main` (`9630dfff`) merged
  into the branch so the ADR index does not conflict.
- [x] (2026-12-27) Go-ahead to implement given by the user.
- [x] (2026-12-27) Baseline passed 104 session tests. The kernel test failed
  with E0599. After correcting the range step matcher, three scenarios exposed
  missing automatic refresh. Manual and explicit refresh controls passed.
- [x] (2026-12-27) Wired the post-batch check to the existing refresh path.
  All 119 focused tests passed after narrowing the injected fault. The
  insertion refactor follows the gated functional commit.
- [x] (2026-12-28) `EP-M1` Count-triggered refresh in `append`, with unit and
  behavioural tests. All 125 focused tests and 2,699 workspace tests passed.
  Nextest reported one skip and a leak in the unrelated benchmark overflow test.
- [x] (2026-12-28) EP-M1 final checks passed, including 2,699 workspace tests,
  125 focused tests and doctests. Fresh CLI review covered 16 files with no
  findings. Pushed `5c5a1ac1`.
- [x] (2026-12-28) EP-M2 model test, negative controls and parity evidence.
  The three restored runs passed in 0.652, 0.742 and 0.613 seconds. Both
  distance comparisons and the exact snapshot comparison passed.
- [x] (2026-12-28) EP-M2 passed 2,703 workspace and 129 focused tests.
  Fresh review covered six files with zero findings. Pushed `bfba3f8d`.
- [x] (2026-12-28) EP-M3 Verus model proof of the amortization bound.
  The empty `trace_bound` failed its postcondition. Induction over the prefix
  proved the bound. The new root verified five obligations with no errors,
  including with `--extra-arg=--no-cheating`. Weakening the guard to one point
  failed the `preserve_bound` postcondition. Restored the guard for the final
  gate.
- [x] (2026-12-28) EP-M3 passed all six proof roots, workflow contracts,
  Makefile validation and repository gates. Fresh review found no issues. Pushed
  `beec9176`.
- [x] (2026-12-28) Combined the two reset examples into a parameterized test
  and split transition coverage by outcome. Local CodeScene rated each file
  10.0. All gates and review passed on the repair, pushed as `119cf2c3`.
- [x] (2026-12-28) EP-M4 updated the guides, design, changelog, ADR link,
  contents, layout and roadmap item 11.2.3. Opened
  [issue #597](https://github.com/leynos/chutoro/issues/597) for D7. Final
  validation and delivery evidence belong to PR #558.

- [x] (2026-12-28) Published EP-M4 at `3bf82612` after the local gates
  passed and the CLI review returned no findings. Merged main under D16,
  retaining the unreleased entry above the new alpha2 release.

- [x] (2026-12-28) The post-merge CLI review identified stale delivery
  status in ADR 0023. Added a dated implementation update while preserving the
  original decision and its context.

- [x] (2026-12-28) Reconciled the hosted assessment. The original EP-M1
  prediction that every test would fail was incorrect. Before wiring, 18 of 28
  focused cases failed. The five pure predicate cases, below-threshold and
  manual controls and three existing metrics cases passed. Three of five
  behavioural scenarios failed. The other two exercised existing behaviour. No
  test was weakened. Clarified when a structural error requires rebuilding.

- [x] (2026-12-28) Formal review clarified the limits of the length witness.
  Added alpha3 migration guidance for existing threshold users and linked it
  from the changelog and users' guide.

## Surprises & discoveries

- (2026-12-27) Failing every distance query prevented even the first
  insertion in the retry test (118 of 119 focused tests passed). Inject the
  failure only for the pair (0, 1) to exercise a partially inserted batch.

- Observation: the configuration half of the roadmap item already exists.
  Evidence: `chutoro-core/src/session/config.rs` defines
  `SessionRefreshPolicy { refresh_every_n: Option<NonZeroUsize> }` with
  `with_refresh_every_n` and `refresh_every_n`; plan 11.1.2 added it. Impact:
  this plan adds behaviour, not configuration surface.
- Observation: `last_refresh_len` is written by `publish_refresh` and never
  read, and always equals the published label length. Evidence:
  `chutoro-core/src/session/refresh_impl.rs` line 172 is the only write; plan
  11.2.2 decision `D9` left it for this item. Impact: `D1` removes it.
- Observation: design §12.5 already specifies a three-variant
  `RefreshDecision` enum; roadmap 11.2.6 owns its proofs, and the roadmap
  11.2.4 plan introduces the type. Evidence: `docs/chutoro-design.md` lines
  3794–3800; `docs/roadmap.md` lines 1052–1055; PR #559. Impact: `D3` keeps the
  kernel a boolean predicate.
- Observation: design §12.6 describes count-triggered refresh in the present
  tense, although nothing implements it. Evidence: lines 3932–3934. Impact: the
  text becomes true and gains the precise contract in `EP-M4`.
- Observation: `chutoro-core/src/session/mod.rs` lines 59–61 cite roadmap item
  11.1.4 for `refresh()`; refresh is 11.2.1. The Makefile comment above
  `VERUS_PROOF_FILES` says "both edge harvest proofs run" although three roots
  are listed. The developers' guide lists the policy methods as `pub fn`
  although they are `pub const fn`. Impact: corrected in passing where this
  plan already edits the same paragraph.
- Observation (2026-12-26): `main` has moved from `682f4444` to `9630dfff`
  and now contains ADR-0019, ADR-0020 and ADR-0021, so the number this plan
  first reserved is taken. The session changes on `main` (`hierarchy_config`,
  `allow_single_cluster`) do not touch `append` or the refresh policy. Evidence:
  `git log 682f4444..origin/main`; `docs/adrs/`. Impact: `D14`; re-run the
  base check in `Concrete steps` before implementing.
- Observation (2026-12-26): the roadmap 11.2.4 plan (PR #559) adds a second
  refresh mode chosen inside `refresh()`, so the automatic refresh this item
  adds may become a full refresh. Impact: `D13`, `D15` and the section
  `Composition with roadmap 11.2.4`.

## Decision log

- (2026-12-27) Pass the private policy receiver by value. Clippy rejected
  borrowing this eight-byte Copy type. Public signatures stay unchanged.

- D1. Decision: derive the backlog as
  `point_count().saturating_sub(self.published.latest().label_slice().len())`
  and delete the `last_refresh_len` field. Rationale: the snapshot length is
  already the source of truth; plan 11.2.2 `D9` anticipated this. A derived
  value needs no initialization when later items seed or restore a session
  through `SnapshotPublisher::with_initial`, and design §13.2's checkpoint
  contents do not list the field. Rejected: keeping and reading the field (two
  values that must agree). Saturating subtraction cannot trigger today, because
  sessions are append-only, but it keeps a future delete path from
  underflowing. Date/Author: 2026-12-24, planning agent; all three reviewers
  concurred.
- D2. Decision: the trigger is level-triggered and evaluated once per `append`
  call, after every insertion in the call has succeeded. A batch of `3N` points
  causes one refresh. Rationale: a refresh rebuilds the tree over the whole
  edge set, so intermediate refreshes inside one call produce snapshots that
  are superseded before `append` returns. A caller obtains exact per-boundary
  behaviour with `for chunk in indices.chunks(n) { session.append(chunk)?; }`,
  but could not obtain a single refresh from a chunking implementation. A
  mid-batch refresh failure would also have to choose between abandoning the
  remaining indices and continuing, which worsens the error contract.
  _Level-triggered_ means the condition is tested against state (the backlog),
  not against the event of crossing the threshold, so a trigger cannot be lost
  after a failure. Rejected: refreshing at every N-th point; refreshing once at
  the first boundary and continuing (publishes a snapshot that is stale on
  return and breaks `INV-BOUND`). What the policy therefore does not bound:
  reader staleness and `pending_edges` growth within a single large call.
  Date/Author: 2026-12-24, planning agent; owner decision 1.
- D3. Decision: the decision kernel is a boolean predicate on the policy value,
  `SessionRefreshPolicy::is_refresh_due(self, backlog: usize) -> bool`, with
  `pub(super)` visibility in `session/config.rs`. No decision enum is added.
  Rationale: `RefreshDecision` is specified in design §12.5, is introduced by
  roadmap 11.2.4 and is proved by roadmap 11.2.6; an enum here would occupy
  that name with the wrong shape. Whether to refresh (this kernel) and which
  mode to run (11.2.4) are separate questions and stay separate. The
  repository's abstraction policy was applied: the sweep found no existing
  equivalent (the only readers of `refresh_policy()` are tests and
  compile-contract fixtures). Scope and re-use: the kernel is the only place
  the count trigger is decided; only `ClusteringSession::refresh_if_due` may
  call it; roadmap 11.2.6 may co-locate it with the mode-selection helpers, but
  it stays a boolean. This is recorded in the developers' guide in `EP-M4`.
  Date/Author: 2026-12-24, planning agent, after review.
- D4. Decision: when the automatic refresh fails, `append` returns the refresh
  error unchanged, whichever refresh mode ran (`D13`). Every index of that call
  stays inserted, the published snapshot, version, backbone and pending edges
  are unchanged, and the backlog stays at or above `N`, so the next `append`
  whose insertions succeed (including `append(&[])`) or an explicit `refresh()`
  retries. The documented witness for which phase failed is `point_count()`: if
  it grew by `indices.len()`, every index was inserted and the refresh failed.
  The documented retry idiom for a still-usable session is
  `let inserted = after - before; session.append(&indices[inserted..])`.
  Rationale: `CpuHnsw` increments its length only after a fully successful
  insertion, so the phase witness is exact. It cannot prove rollback after
  partial graph mutation. Rebuild in that case. After a recoverable insertion
  failure it resumes at the failing index, and after a refresh failure the
  suffix is empty and the call retries the owed refresh. This mirrors
  `std::io::BufWriter`, whose `write` surfaces an implicit flush failure
  without losing buffered data. Rejected: a `ChutoroError::AutoRefreshFailed`
  wrapper (new public variant and stable error code for a condition already
  observable); returning an outcome struct (breaks the signature and the
  compile contract). `ChutoroError` is `#[non_exhaustive]`, so a wrapper can
  still be added later without a source break. Precision: core distances
  recomputed before a later refresh step failed are kept, as for a manual
  `refresh()`; "unchanged" covers publication, backbone and pending edges.
  Date/Author: 2026-12-24, planning agent; owner decision 2.
- D5. Decision: when an insertion fails, `append` returns that error at once
  and does not attempt a refresh, even if the backlog is at or above `N`.
  Rationale: one error per call; the level trigger means the refresh is owed,
  not lost. A backlog at or above `N` on entry to `append` can therefore arise
  only after an earlier `Err`. Date/Author: 2026-12-24, planning agent.
- D6. Decision: no back-off after a failed automatic refresh.
  Rationale: back-off needs extra state, weakens "no lost trigger", and the
  persistent case (a skipped index) is a caller error with a documented
  recovery. The cost is stated in the documentation. Date/Author: 2026-12-24,
  planning agent, after review.
- D7. Decision: do not move the contiguity check ahead of the core-distance
  recompute inside `refresh()` in this item. Propose a follow-up issue.
  Rationale: the hoist would make a doomed refresh cheap, but it changes which
  error a manual `refresh()` reports when two faults coexist, which is outside
  this item. Date/Author: 2026-12-24, planning agent; owner decision 4.
- D8. Decision: use Verus for one lemma only, the amortization bound
  `L-AMORTIZED`, as an abstract-model proof in
  `verus/session_refresh_policy.rs`. Do not use Kani. See
  `Formal verification decision`. Rationale: the review found that two of the
  three lemmas first proposed (`INV-MANUAL-INERT` and `INV-BOUND`) follow from
  one step of the transition definition and would be restatements. Only the
  bound over all traces needs an inductive invariant. Date/Author: 2026-12-24,
  planning agent, after review; owner decision 3.
- D9. Decision: no Criterion benchmark and no generative differential suite.
  Performance evidence is a deterministic work-count test; parity evidence is
  one differential example. See `Performance and parity evidence`. Rationale:
  the change adds one comparison per `append` call outside the per-point loop;
  no benchmark covers session append today, and adding one touches the
  benchmark continuous-integration contracts. The review judged a generative
  differential suite near-tautological, because both sessions run the same
  `refresh()`. Date/Author: 2026-12-24, planning agent, after review.
- D10. Decision: add an `## [Unreleased]` section to `CHANGELOG.md` with a
  `### Changed` entry. Rationale: the behaviour change affects callers who
  already set a threshold; the file has no such section today. Date/Author:
  2026-12-24, planning agent; owner decision 5.
- D11. Decision: put `refresh_if_due` in
  `chutoro-core/src/session/session_impl.rs`, not in a new file. Rationale: the
  trigger is append orchestration; the file has 113 lines of headroom; a file
  named `refresh_policy.rs` would collide in meaning with
  `SessionRefreshPolicy` in `config.rs`. Date/Author: 2026-12-24, after review.
- D12. Decision: write a new model test rather than extend
  `session/tests/snapshot_reader_model`. Rationale: that module is 376 lines
  against the 400-line cap, and its coverage classifier treats an append as
  never publishing. Date/Author: 2026-12-24, after review.
- D13. Decision: adopt the composition contract with roadmap 11.2.4 set out
  in `Composition with roadmap 11.2.4`. Counterpart: PR #559,
  <https://github.com/leynos/chutoro/pull/559>, plan
  `docs/execplans/11-2-4-full-refresh-triggers-and-gating.md` on branch
  `11-2-4-full-refresh-triggers-and-gating`, planning session
  <https://lody.ai/leynos/sessions/1f1a9cb8-ed65-4e5e-b7b1-3aaa5643f32c>, which
  leads the coordination and records the reciprocal entry. Status: that session
  proposed clauses C1–C6 on 2026-12-26 and this plan accepts all six; its
  revision `1c044993` was reviewed against this section and states the same
  contract, including the twelve-row matrix. Its revision `7bda9f6d` records
  the agreement in its own `D13`, citing this entry. The contract is an
  agreement between two planning agents; it approves neither plan and settles
  no decision reserved for the maintainer. Rationale: the two items change the
  same call path (`append` → `refresh()` → publication), and each plan's
  guarantees are only true if the other honours them. Amends: `D3` (ownership of
  `RefreshDecision`) and `D4` (precision on what a failed refresh keeps).
  Date/Author: 2026-12-26, planning agents for 11.2.3 and 11.2.4.
- D14. Decision (superseded by `D16`): do not reserve an ADR number. The ADR
  for this item takes the next free number when `EP-M4` runs, and cites the
  11.2.4 ADR if that exists. Rationale: ADR-0019 to ADR-0021 were taken on
  `main` after this plan was drafted. Provisional numbers, for orientation
  only: 0022 for this item and 0023 for 11.2.4. Date/Author: 2026-12-26, both
  planning agents.
- D16. Decision: on 2026-12-26 the maintainer accepted the recommendations
  (owner decisions 1–7, including 11.2.3 landing first), directed that this
  pull request take the lead on ADRs, and ratified them. The ADR is therefore
  written now, as `docs/adrs/adr-0023-count-triggered-session-refresh.md` with
  status Accepted, and it records both this item's decisions (`D1`–`D6`) and
  the composition contract (`D13`), so that the 11.2.4 ADR builds on it and
  need not restate it. Number: 0022 is claimed by open pull request #574, so
  this ADR is 0023 and the 11.2.4 ADR takes the next free number after it. Pull
  request #559 is stacked on this one (GitHub stack #589), so this branch takes
  new commits on top only and is not rebased or force-pushed. Consequence for
  `EP-M4`: it no longer creates the ADR; it checks the delivered behaviour
  against ADR 0023 and amends the record only through the amendment procedure
  of the documentation style guide. Scope of the ratification as read here: it
  covers ADR 0023's content, which includes the single failure rule and the
  predictive-query requirement; recording those in the 11.2.4 plan is that
  plan's task, and its quality-agreement question stays open. Date/Author:
  2026-12-26, maintainer; recorded by the planning agent.
- D15. Decision (order accepted by the maintainer on 2026-12-26; see `D16`):
  either landing order is implementable and neither item requires the other, so
  no `Requires` edge is added between them in the roadmap. The recommendation
  to the maintainer is 11.2.3 first: it is smaller, removes the dead field and
  fixes the failure contract that 11.2.4 then inherits. Whichever lands second
  owns the shared matrix
  `chutoro-core/src/session/tests/refresh_trigger_composition.rs`, the
  extension of `count_refresh_model`, and re-checking that the first item's
  proof header and ledger row still describe production. The order itself is
  owner decision 7. Date/Author: 2026-12-26, both planning agents.

## Outcomes & retrospective

A configured threshold now triggers at most one refresh at the end of each
successfully inserted batch. Manual sessions retain their insertion cost.
Failure tests demonstrate how to resume without duplicating points, and
generated histories connect the implementation to the abstract publication
bound. The proof covers successful publications, leaving actual refresh cost
and failure frequency unbounded. Mode selection remains with 11.2.4.

Against `dd9f7307`, excluding ExecPlans, the delivery changes 28 files, +1,392
net code lines, +4 configuration lines and +305 documentation lines. The only
configuration change registers the CPU behavioural suite. There is no
dependency or public signature change. The first local timeout required no gate
exception. The original command completed under lighter contention.

## Context and orientation

Inspected base revision: `main` at `682f4444`. Line numbers below are for that
revision; relocate symbols with the CodeGraph tools (`codegraph_symbol_search`)
or by name if the branch has moved.

### How the session worked at the planning base

All session code is in `chutoro-core/src/session/`.

- `mod.rs` defines `pub struct ClusteringSession<D: DataSource + Send + Sync>`
  (lines 99–143). Relevant private fields: `config: SessionConfig`,
  `index: CpuHnsw`, `pending_edges: Vec<CandidateEdge>` (edges harvested since
  the last refresh), `mst_backbone`, `published: snapshot::SnapshotPublisher`,
  `source: Arc<D>`, and `last_refresh_len: usize` (written, never read).
  `point_count()` returns `self.index.len()`. `labels()` returns
  `self.published.latest().labels()`, an `Arc<Vec<usize>>`.
  `snapshot_version()` returns `self.published.latest().version()`.
- `config.rs` defines `SessionRefreshPolicy` (lines 29–54) and `SessionConfig`
  (lines 99–136). `SessionConfig::refresh_policy()` returns the policy.
- `session_impl.rs` holds `append` (lines 229–286). For each index it rejects
  an out-of-range index with `ChutoroError::DataSource`, calls
  `self.index.insert_harvesting(index, source)`, maps a failure to
  `ChutoroError::CpuHnswFailure` (or `DataSource` for a distance failure),
  extends `pending_edges`, and marks the point's core distance dirty. It
  returns at the first failure and keeps earlier insertions. It ends with
  `Ok(())`. It also holds `describe_session_metrics` (lines 40–101).
- `refresh_impl.rs` holds `refresh` (lines 95–134). It recomputes dirty core
  distances (HNSW searches, run on the Rayon pool), rebuilds the tree and
  labels through the pure `refresh::rebuild_mst_labels`, and only then calls
  `publish_refresh` (lines 168–173), which publishes labels, replaces the
  backbone, clears `pending_edges`, and sets `last_refresh_len`. A failed
  refresh publishes nothing. A successful refresh always publishes
  `labels.len() == point_count()`, including the empty session and the warm-up
  case below `min_cluster_size` (all-noise labels).
- `snapshot.rs` defines `ClusteringSnapshot` (with `version()`, `labels()` and
  `label_slice()`) and `SnapshotPublisher`, whose `publish_next(&mut self, …)`
  is the only writer.
- Errors: `ChutoroError` in `chutoro-core/src/error.rs` (lines 142–230,
  `#[non_exhaustive]`). `append` can return `DataSource` and `CpuHnswFailure`.
  `refresh` can return those two (from the recompute) and `CpuMstFailure`
  (including code `INVALID_NODE_ID` for non-contiguous point ids) and
  `CpuHierarchyFailure`.
- Appended indices must form the contiguous prefix `[0, point_count)`.
  `append(&[0, 1, 3])` is accepted; the following refresh fails with
  `INVALID_NODE_ID` until index 2 is appended.
- `append` and `refresh` take `&mut self`, so they never run concurrently.
  Readers on other threads hold a `SnapshotReader` and are unaffected.

Nothing outside tests and compile-contract fixtures reads `refresh_policy()`.

### Tests and fixtures that exist

- Unit tests: `chutoro-core/src/session/tests/`, declared in `tests/mod.rs`.
  `common.rs` provides the `rstest` fixture `session_builder()`,
  `session_test_source_with_len(len)` and `make_session(builder, source_len)`.
  `append.rs`, `builder.rs`, `refresh.rs`, `refresh_errors.rs`,
  `refresh_metrics.rs` (feature `metrics`), `refresh_properties.rs` and
  `snapshot_reader_model/` (`mod.rs` plus `coverage.rs`) are the closest
  models. All existing append tests use the default (manual) policy, so they
  stay valid; `append_does_not_publish_label_snapshot` should gain "under the
  manual policy" in its name.
- `chutoro-core/tests/support/failable_source.rs` defines `FailableSource`
  with `fail()` and `recover()`. It is one global switch: once armed, every
  distance query fails.
- `chutoro-core/src/test_utils/mod.rs` defines `CountingSource` (crate-private,
  test-only), which counts `distance` calls, and `suite_proptest_config(cases)`.
- Behavioural tests (BDD, behaviour-driven development) use `rstest-bdd`:
  `chutoro-core/tests/session_append_bdd.rs` with
  `tests/features/session_append.feature`, and
  `chutoro-core/tests/session_snapshot_bdd.rs` (with a `session_snapshot_bdd/`
  step directory) and `tests/features/session_snapshot.feature`. The latter has
  a `[[test]]` block with `required-features = ["cpu"]` in
  `chutoro-core/Cargo.toml`.
- Compile contracts: `chutoro-compile-contracts/tests/session_api_surface.rs`
  compiles `tests/trybuild/session_api_cpu_enabled.rs`. No change is needed
  while signatures are unchanged.
- No Kani harness and no benchmark covers session `append` or `refresh`.
- Verus: `verus/session_core_distance.rs` and `verus/session_refresh.rs` are
  abstract-model proofs. Their headers state that they verify a model, not the
  Rust functions. `make verus` runs every root in `VERUS_PROOF_FILES`
  (`Makefile` lines 146–148). A new root must also be added to `DEFAULT_PROOFS`
  in `tests/workflow_contracts/prover_make_targets_test.py` and to
  `docs/formal-verification-ledger.md`
  (`tests/workflow_contracts/formal_verification_ledger_test.py` requires every
  default root to be listed), and to the file list in the developers' guide
  Verus section. GitHub enforces `build-test` and `verus-proofs` on main. This
  plan also requires a passing `kani` run before merge.

### Gates

Run from the repository root. Formatting, lint and tests run sequentially, and
the `scrutineer` subagent is the preferred runner for full gates.

- `make check-fmt`: `cargo fmt --all -- --check` plus the Markdown table check.
- `make lint`: docstring coverage for Python (`interrogate`), rustdoc, Clippy
  with warnings denied, the Whitaker lint suite, `yamllint` and `actionlint`.
- `make test`: `cargo nextest run --all-targets --all-features` excluding
  benches, with `-D warnings`, then workspace doctests.
- `make markdownlint` (which runs `make spelling` first) and `make nixie` for
  documentation changes; `make fmt` applies formatting.
- `make test-workflow-contracts` when `Makefile` or
  `tests/workflow_contracts/` changes.
- `make verus` for the proof milestone.
- `make test-msrv` checks that libraries and binaries compile on Rust 1.89.0.
- `make kani` is unaffected: no harness is added or changed. The pull-request
  check still runs it.

Toolchain: `nightly-2026-12-03` (`rust-toolchain.toml`); published crates
declare `rust-version = "1.89.0"`. Nextest's default profile ends a test at 60
seconds.

### Documentation and skills to consult

- `docs/chutoro-design.md` §12.3 (session structure), §12.5 (refresh steps and
  `RefreshDecision`), §12.6 (concurrency and refresh scheduling), §12.7
  (testing expectations).
- `docs/adrs/adr-0017-session-snapshot-publication.md` and
  `docs/adrs/adr-0010-incremental-refresh-domain-boundary.md`.
- `docs/developers-guide.md`: "Session public APIs", "Snapshot publication",
  "Refresh domain boundary", "Session internal architecture", the assertion
  crate notes, the tested-example rules for guide code fences, the Verus and
  Kani sections, and "Choosing a verification tool".
- `docs/users-guide.md`: "Use incremental sessions" and its metrics table.
- `docs/property-testing-design.md` §1.3 and §6.2;
  `docs/rust-testing-with-rstest-fixtures.md` §IV.A and §VIII.B;
  `docs/rust-doctest-dry-guide.md` §2.4 and §4.2 (the developers' guide forbids
  hidden `#` lines in tested guide examples, which overrides §2.4 there);
  `docs/complexity-antipatterns-and-refactoring-strategies.md` §III and §V.C;
  `docs/documentation-style-guide.md` for the ADR.
  `docs/benchmark-dataset-retrieval.md` concerns dataset ingestion and does not
  apply to this item.
- `docs/formal-verification-ledger.md` and `docs/repository-layout.md`.
- Skills: `execplans`, `rust-router` (then `rust-unit-testing`, `proptest`,
  `rust-errors` as needed), `verus`, `kani` (for the decline rationale),
  `hexagonal-architecture`, `codegraph-mcp`, `nextest`, `commit-message`,
  `pr-creation`, and `en-gb-oxendict`.

The repository names no single "component architecture document" for the
session module. This plan treats design §12 as the architecture description and
the developers' guide "Session internal architecture" as the home for internal
interfaces.

## Composition with roadmap 11.2.4

Roadmap 11.2.4 (full-refresh triggers and gating) is planned in PR #559,
<https://github.com/leynos/chutoro/pull/559>, in
`docs/execplans/11-2-4-full-refresh-triggers-and-gating.md`. That plan adds a
second refresh mode, a full pass that recomputes every core distance, and
chooses the mode inside `refresh()`. This section records what the two planning
agents agreed (`D13`). The clause labels are those of the 11.2.4 plan, which
leads the coordination. Terms from that plan: `n` is the point count, `af` is
its counter of points appended since the last successful full pass (that plan
writes it `a`; this plan writes `af` because `auto` is close by), `fa` is its
appended-fraction threshold, _phase 1_ is the fraction test and _phase 2_ is
the drift test against an accepted baseline.

Nothing here approves either plan, ratifies an ADR or settles a decision
reserved for the maintainer. Where the maintainer must choose, the clause says
so.

### C1. Trigger composition

- This item answers one question, whether `append` refreshes. Roadmap 11.2.4
  answers another, which mode a refresh runs. The count kernel never sees the
  mode and the mode selector never sees the threshold.
- When the count trigger is due, `append` calls `refresh()` once, after every
  insertion of the call has succeeded. `refresh()` selects the mode from the
  state after those insertions: phase 1, then phase 2.
- One `append` therefore performs at most one refresh, at most one full pass
  and one publication, however many multiples of the threshold and however many
  full-refresh conditions its points cross. If the count trigger and a
  full-refresh condition are both satisfied, the result is one full refresh,
  not an incremental refresh followed by a full one.
- `append` never calls `refresh_full()`.

### C2. Ownership

- This item owns: the kernel `is_refresh_due`, `refresh_if_due`, the derived
  backlog, the removal of `last_refresh_len`, and the automatic-refresh metric.
  `last_refresh_len` is deleted, not repurposed.
- Roadmap 11.2.4 owns: mode selection, `refresh_full()`, `FullRefreshPolicy`,
  the baseline, `RefreshDecision` and `appended_since_full`.
- The two quantities are different and neither duplicates the other: the
  backlog counts points not yet covered by the published snapshot and falls to
  zero on any successful refresh; `af` counts points since the last full pass
  and falls to zero only on a successful full pass.
- Accounting: every successfully inserted point counts towards the backlog,
  whatever label it later receives; a noise point is covered once published.
  This rests on `AXIOM-REFRESH`. A later item that lets a published snapshot
  hold fewer labels than `point_count()` must revisit the backlog.
- With no published points the backlog equals `point_count()` and `af = n`,
  so with `fa` below 1 the first refresh is a full one by phase 1. It costs the
  same searches as an incremental pass, because every point is dirty.
- Neither plan hard-codes an ADR number (`D14`); each ADR cites the other.

### C3. Failure semantics

- ADR 0023 and `D16` settle the failure rule for every session policy.
  A failed manual or automatic refresh in either mode returns its error and
  publishes nothing. The version, labels, backbone, pending edges, `af` and
  baseline remain unchanged. A full pass commits all its core distances or
  none. Earlier incremental updates survive a later failure.
- Under `D4`, `append` keeps every index inserted before the refresh.
  `point_count()` witnesses that progress. Retry with
  `append(&indices[inserted..])` or `refresh()` without reinserting points.
- The retry mode is not sticky. No "full refresh owed" flag exists; the mode
  is a function of current state.
  - Retry with no intervening append (empty `append`, or `refresh()`): the
    state is the same, so the same mode is selected.
  - Retry after an intervening append: the backlog only grows, so the count
    trigger stays due. Phase 1 stays due, because
    `(af + k) × 10⁶ − fa × (n + k) ≥ af × 10⁶ − fa × n` when `fa ≤ 10⁶`.
    Phase 2 is scored afresh and may pass. If the intervening `append`
    itself fails during insertion, no refresh is attempted and the trigger
    stays due.
  - Manual `refresh()` after a failed automatic refresh: the same decision as
    the automatic retry; on success the backlog is zero.
  - Manual `refresh_full()`: a full pass by explicit request; on success the
    backlog and `af` are zero. A forced full refresh changes the mode of that
    one call only, and leaves no state that changes later decisions except
    through `af`.
  - No published points: a failure leaves the empty snapshot at version zero
    and the same rules apply.
- A persistent full-pass failure, such as an unreadable stored row, makes
  each subsequent append that finishes insertion return the refresh error. The
  points remain inserted, the trigger stays due and the policy is fixed at
  construction. Incremental recomputation has this exposure for dirty rows.

### C4. Latency and predictability

- With `refresh_every_n == None`, `append` never refreshes, in either plan.
- With a threshold, the C1 limit holds: one refresh, one full pass, one
  publication per `append`.
- `full_refresh_due()` reads current state, so it cannot say whether an
  `append` will run a full pass when that call's own points cross the fraction
  threshold, and `af` is not public. It is not sufficient. The additional API
  requirement, owned by 11.2.4 and subject to the maintainer's approval, is
  `full_refresh_due_after(additional_points: usize) -> bool`, with
  `full_refresh_due()` equal to `full_refresh_due_after(0)`. It predicts phase
  1 only. Drift escalation cannot be predicted cheaply and is bounded at one
  per accepted baseline. This item adds no public API.
- To keep refresh work out of `append`, use the manual policy and schedule
  `refresh()` separately. Disabling the fraction trigger still allows the count
  trigger to fire.
- Documentation wording. If this item lands first, its Rustdoc and users'
  guide say that a triggering `append` "may take as long as a `refresh()`", and
  11.2.4 updates that text when it adds the full mode. If 11.2.4 has landed,
  this item says an automatic refresh may be a full refresh and points to
  `full_refresh_due_after`, without restating 11.2.4's defaults. The 11.2.4
  plan's clause C6 has the item that lands second re-read the first item's
  cost-model text, which covers the first case.

### C5. Verification

Linking invariants between this plan's model (`p`, `s`, `auto`, `m`) and the
11.2.4 model (which adds `af`, the version `v` and the baseline `B`):

- `LINK-publish`: every successful refresh, of either mode, publishes exactly
  `n` labels and advances the version by one. This is `AXIOM-REFRESH` for both
  modes, so `L-AMORTIZED` does not depend on the mode.
- `LINK-backlog`: `p − s ≤ af ≤ n` in every reachable state.
- `LINK-one`: one `Append` transition of this model contains at most one
  refresh transition of the 11.2.4 model.
- `LINK-fail`: a failed refresh transition changes none of `s`, `v`, `auto`,
  `m`, `af` and `B`.

Frequency is not cost. `L-AMORTIZED` bounds how often an automatic refresh
succeeds: at most one per `N` appended points. It says nothing about cost and
neither plan may cite it as a cost bound. Every refresh rebuilds the whole
candidate set, a full refresh adds `n` searches, and failed attempts are
outside the lemma altogether. The 11.2.4 plan carries a separate argument,
which is its own and is not derived from `L-AMORTIZED`: for the fraction
trigger alone, consecutive successful fraction-triggered full passes satisfy
`n_prev < (1 − fa) × n`, so their total search count is at most `n / fa`,
independent of `N`. That argument excludes failed attempts, drift-triggered
passes and explicit `refresh_full()` calls, and it bounds searches, not the
tree rebuild.

Shared integration matrix, in
`chutoro-core/src/session/tests/refresh_trigger_composition.rs`, owned by
whichever item lands second (`D15`):

1. Neither trigger fires.
2. Only the count trigger fires; the refresh is incremental.
3. The count trigger fires and phase 1 selects a full refresh.
4. The count trigger fires and phase 2 (drift) selects a full refresh.
5. One `append` crosses several multiples of `N` and the fraction threshold:
   one refresh, one full pass, version plus one.
6. An automatic full refresh fails after insertion: the error is returned,
   the points are kept, nothing is published, `af` and the backlog are kept.
7. Retry by empty `append`, by manual `refresh()`, and after an intervening
   `append`: it succeeds, no point is inserted twice, and the mode is as C3
   states.
8. Manual `refresh_full()` after a failed automatic refresh.
9. A stale or too-small baseline: no drift escalation; the fraction trigger
   still fires.
10. Manual policy with a full-refresh policy set: `append` never refreshes.
    A threshold with the appended fraction set to 1: behaviour equals this
    item alone.
11. No published points; the first automatic refresh, succeeding and
    failing.
12. Insertion fails part-way with the fraction due: the insertion error is
    returned, no refresh is attempted, and the next successful `append`
    starts one.

Model-based testing: this plan's `count_refresh_model` oracle is mode-agnostic
and stays valid unchanged. The item that lands second extends one stateful
property (this module if 11.2.3 landed first, otherwise the 11.2.4 plan's
`full_refresh_properties.rs`) with `af`, a `RefreshFull` operation, a failing
full pass and a baseline, and asserts `LINK-backlog`, `LINK-fail` and that
plan's `INV-retry-stable` after every step. Its coverage classifier must see a
count-triggered full refresh, a failed automatic full refresh and each kind of
retry.

This item's own obligations from the contract, in either order: a unit test
that an `append` crossing several multiples of the threshold publishes once
(already in `EP-M1`), and the wording rules of C4.

### C6. Sequencing

See `D15`. The 11.2.4 plan's quality-agreement acceptance question is separate
from this contract.

## Conformance basis

Upstream artefacts, all inspected at `682f4444`:

- `docs/roadmap.md` item 11.2.3 (lines 996–999). It has no acceptance criteria
  of its own; this plan supplies them.
- `docs/chutoro-design.md` §12.6 "Refresh scheduling" (lines 3932–3936), §12.3
  (lines 3355–3499) and §12.7 (lines 3966–3970).
- ADR-0017 (single publication path) and ADR-0010 (all-or-nothing commit).
- `AGENTS.md` (code, test, error-handling and observability rules).
- There is no Terms of Reference document for this item.

Requirements derived from them:

- `REQ-TRIGGER`: with `refresh_every_n == Some(N)`, an `append` call whose
  insertions all succeed and which leaves a backlog of at least `N` calls
  `refresh()` once before returning.
- `REQ-MANUAL`: with `refresh_every_n == None`, `append` never refreshes.
- `REQ-FAILURE`: a failed automatic refresh returns its error from `append`,
  loses no inserted point, publishes nothing, and is retried by the next
  `append` or by `refresh()`.
- `REQ-SINGLE-PATH`: every publication goes through `publish_refresh`.
- `REQ-PARITY`: an automatic refresh produces exactly what a manual
  `refresh()` at the same point would produce, and the manual policy costs
  nothing extra.
- `REQ-OBSERVE`: the automatic path is visible in tracing and metrics.
- `REQ-DOCS`: the design, ADR, users' guide, developers' guide and changelog
  describe the delivered contract.

Gaps at the base revision:

- `GAP-INERT`: the threshold is never read.
- `GAP-DEAD-FIELD`: `last_refresh_len` is written and never read.
- `GAP-DOCS`: the users' guide says nothing triggers a refresh; design §12.6
  claims the opposite; `config.rs` Rustdoc says "later roadmap work".

Trace:

```plaintext
roadmap 11.2.3 -> REQ-TRIGGER, REQ-MANUAL -> GAP-INERT -> EP-M1
  -> session::tests::count_refresh::*, session_refresh_policy_bdd
design 12.6 + ADR-0010 -> REQ-FAILURE -> EP-M1, EP-M2
  -> count_refresh::failed_automatic_refresh_*, count_refresh_model
ADR-0017 -> REQ-SINGLE-PATH -> EP-M1
  -> count_refresh::reader_observes_automatic_publication + code review
project constraint (parity) -> REQ-PARITY -> EP-M2
  -> count_refresh::automatic_refresh_matches_manual_refresh,
     count_refresh::manual_policy_adds_no_distance_calls
design 12.7 -> INV-BOUND, L-AMORTIZED -> EP-M2, EP-M3
  -> count_refresh_model, verus/session_refresh_policy.rs
AGENTS.md observability -> REQ-OBSERVE -> EP-M1 -> refresh_metrics tests
AGENTS.md documentation -> REQ-DOCS, GAP-DOCS -> EP-M4 -> docs gates
plan 11.2.2 D9 -> GAP-DEAD-FIELD -> EP-M1 -> field removed, gates green
```

## Verification plan

The implementation structure was chosen from the model below, not the other way
round. The model exposed two facts that shaped the design: the bound on a
successful `append` holds only if the check follows the insertions and tests
the backlog (a check on batch length loses triggers after a failure), and the
amortization bound holds only if each automatic refresh consumes at least `N`
points (so the backlog, not a per-call count, must be compared).

### Abstract model

State: natural numbers `p` (points inserted), `s` (points covered by the
published snapshot), `auto` (successful automatic refreshes) and `m`
(successful manual refreshes; once roadmap 11.2.4 exists this count includes
`refresh_full()`), with `s ≤ p`. The initial state is all zeros. The policy is
a constant `T`, either `None` or `Some(N)` with `N ≥ 1`.

Transitions:

- `Append(k, j, r)`, where `k` is the batch length, `j ≤ k` is the number of
  insertions that succeed, and `r` says whether a refresh attempted now would
  succeed. `p` becomes `p + j`. If `j < k` the call returns `Err` (insertion)
  and nothing else changes. If `j = k`, and `T = Some(N)`, and `p + j − s ≥ N`,
  a refresh is attempted: if `r`, then `s` becomes `p + j`, `auto` becomes
  `auto + 1`, and the call returns `Ok`; otherwise the call returns `Err`
  (refresh) with `s` unchanged. In every other case the call returns `Ok`.
- `Refresh(r)`: if `r`, then `s` becomes `p` and `m` becomes `m + 1`.

Representation relation to production: `p = point_count()`,
`s = labels().len()`, and `snapshot_version() = auto + m` while the version is
below `u64::MAX`. `auto` and `m` are ghost counters; production exposes only
their sum. The model assumes contiguous point ids, because a successful refresh
then publishes exactly `p` labels. It omits version saturation and the
non-contiguous state in which `r` is always false; examples cover those.
Malformed input needs no model: the threshold is a `NonZeroUsize`, so `N = 0`
cannot be constructed.

### Invariants and lemmas

- `INV-MANUAL-INERT` (`REQ-MANUAL`): if `T = None`, no `Append` changes `s` or
  `auto`.
- `INV-BOUND` (`REQ-TRIGGER`): if `T = Some(N)` and an `Append` returns `Ok`,
  then afterwards `p − s < N`.
- `INV-ONE` (`REQ-TRIGGER`): an `Append` raises `auto` by at most one, and never
  raises `m`.
- `INV-NO-LOST-TRIGGER` (`REQ-FAILURE`): in any state with `p − s ≥ N`, an
  `Append` with `j = k` attempts a refresh, including when `k = 0`.
- `INV-FAIL-KEEPS` (`REQ-FAILURE`): an `Append` that returns `Err` leaves `s`,
  `auto` and `m` unchanged and keeps the `j` inserted points.
- `INV-WITNESS` (`REQ-FAILURE`): an `Append` returns `Err` with `j = k` exactly
  when the refresh failed; so `p' − p = k` identifies a refresh failure.
- `L-AMORTIZED` (`REQ-TRIGGER`): in every state reachable from the initial
  state, `N × auto ≤ s ≤ p`. The policy never performs more than one successful
  automatic refresh per `N` appended points.
- `INV-PARITY` (`REQ-PARITY`): an automatic refresh leaves the session in the
  same observable state as a manual `refresh()` issued at the same point.

`INV-MANUAL-INERT`, `INV-BOUND`, `INV-ONE`, `INV-NO-LOST-TRIGGER`,
`INV-FAIL-KEEPS` and `INV-WITNESS` each follow from a case split on one
transition. `L-AMORTIZED` is the only claim about all traces: it needs the
inductive invariant `N × auto ≤ s ∧ s ≤ p`, whose automatic-refresh step is
`N × (auto + 1) = N × auto + N ≤ s + N ≤ p' = s'`, using the trigger condition
`p' − s ≥ N`; the manual-refresh step uses `s ≤ p` to show `s` does not fall.
These are hypotheses about the eventual proof structure; implementation may
show that a supporting lemma is needed.

### Axioms (trusted, not verified here)

- `AXIOM-REFRESH`: a successful `refresh()` publishes
  `labels.len() == point_count()` and a failed one publishes nothing. Source:
  `refresh` Rustdoc and ADR-0010; exercised by the existing
  `refresh_publishes_a_partition_covering_every_point` and
  `failed_refresh_preserves_snapshot_and_pending` tests. The `s := p` step
  depends on it.
- `AXIOM-LEN`: `CpuHnsw::len()` grows by one per successful insertion and not
  at all on a failed one. Source: `chutoro-core/src/hnsw/cpu/mod.rs`; exercised
  by `append_failure_preserves_prior_successes`. `INV-WITNESS` depends on it.
  The test rejects an out-of-bounds index before `insert_harvesting` runs. It
  checks the error, point count, snapshot version and pending edges. It cannot
  detect a partial commit inside the HNSW insertion executor.
- `AXIOM-DETERMINISM`: with a fixed HNSW seed and the same operations, two
  sessions produce identical labels. Source:
  `refresh_is_deterministic_for_identical_inputs`. `INV-PARITY`'s test depends
  on it; backbone and core-distance bit-equality are asserted in that test and
  treated as a finding, not a flake, if they differ.
- `AXIOM-VERUS`: the pinned Verus release (`tools/verus/VERSION`) and Z3 are
  sound.

### Methods per obligation

- Obligation: the kernel computes `Some(n) => backlog >= n`, `None => false`.
  Method: parameterized `rstest` table. Rationale: a finite truth table over
  the boundaries is exhaustive in kind. Domain: `None` with 0, 1 and
  `usize::MAX`; `Some(1)` with 0 and 1; `Some(4)` with 3, 4 and 5;
  `Some(usize::MAX)` with `usize::MAX − 1` and `usize::MAX`. Artefact:
  `chutoro-core/src/session/tests/count_refresh.rs`,
  `refresh_is_due_only_at_or_above_the_threshold`. Evidence: red (function
  missing), then green. Non-vacuity: both outcomes appear for each policy
  shape; the seeded fault `>=` to `>` fails the `Some(4), 4` and `Some(1), 1`
  rows.
- Obligation: `INV-MANUAL-INERT`, `INV-BOUND`, `INV-ONE`,
  `INV-NO-LOST-TRIGGER`, `INV-FAIL-KEEPS`, `INV-WITNESS` on the real session.
  Method: named `rstest` examples (see `EP-M1`) plus the model test. Rationale:
  each is a single-transition property with a small number of material cases;
  the model test adds sequences. Artefact: `count_refresh.rs` and
  `count_refresh_model/`. Evidence and non-vacuity: given per test in `EP-M1`
  and `EP-M2`.
- Obligation: every invariant above over operation sequences, and the sampled
  bridge for `L-AMORTIZED`. Method: `proptest` model test with an integer
  oracle. Rationale: failures in this feature depend on history (a failed
  refresh, then an empty append), which examples under-sample. Domain: threshold
  `None` or `Some(1..=5)`; up to 24 operations from
  `Append(0..=2N+1 next contiguous ids)`, `AppendWithInvalidTail(k)` (valid ids
  then one out-of-range id), `ManualRefresh`, `FailingManualRefresh` and
  `FailingEmptyAppend` (arm the source, `append(&[])`, recover); source length
  48; 64 cases through `suite_proptest_config`. Artefact:
  `chutoro-core/src/session/tests/count_refresh_model/mod.rs` and
  `coverage.rs`. Oracle: the transition rules above, written directly as
  integer arithmetic in the test. The oracle must not call `is_refresh_due`,
  `SessionRefreshPolicy` or any session method. The harness tracks `auto`
  itself: a version increase during an `append` call is automatic, one during
  `refresh()` is manual. After every step it asserts `point_count() == p`,
  `labels().len() == s`, `snapshot_version() == auto + m`, the `Ok`/`Err`
  outcome, `INV-BOUND` after an `Ok` append, and `N × auto ≤ s`. Healthy-source
  rule: when the source is not armed and ids are valid, the operation must
  return `Ok`; only the outcome of an armed operation is read from the result
  (as `snapshot_reader_model` does for `FailingRefresh`), and then the oracle
  still fixes the state it must leave behind. Limits, stated honestly: the
  oracle shares this plan's reading of the contract, so it cannot detect a
  specification error; it observes only `point_count`, published length,
  version and results; it excludes `refresh_full`, `pending_edges`, clustering
  quality and readers, which roadmap 11.4.5 owns. 11.4.5 absorbs this module's
  operations and oracle. Non-vacuity: `coverage.rs` classifies every executed
  case and the test fails unless the run contains at least one of each:
  automatic refresh; append below threshold; batch of at least `2N` with
  exactly one refresh; insertion failure leaving a backlog of at least `N`;
  failed automatic refresh on an empty append; successful retry by a later
  append; manual refresh resetting the backlog; and a `None` policy case with a
  batch above five points. Negative controls: three temporary manual mutations
  of production code, each applied, run, recorded in `Artefacts and notes`, and
  reverted (the mechanism plan 11.2.1 used): the kernel's `>=` becomes `>`;
  `refresh_if_due` compares `indices.len()` instead of the backlog; the check
  moves before the insertion loop. Each must be rejected by a named test for
  the stated reason; a compile error or timeout does not count. Any
  `proptest-regressions` file a mutation creates is deleted with the mutation.
  Seeds: failures persist through proptest's regression files; a genuine
  regression file is committed.
- Obligation: `L-AMORTIZED` for all traces.
  Method: Verus proof over the abstract model. Rationale: see
  `Formal verification decision`. Domain: all finite traces, all `N ≥ 1`,
  unbounded naturals. Artefact: `verus/session_refresh_policy.rs`. Evidence:
  `make verus` reports the new root verified with zero errors; before the proof
  body exists the same command reports the lemma unproved. Non-vacuity: a
  proved witness lemma exhibits a concrete trace (`N = 2`: append 2, append 2)
  reaching `auto = 2, s = 4`, so the antecedents are inhabited and the bound is
  tight; a temporary mutation of the model that attempts the refresh when
  `p' − s ≥ 1` must make the proof fail; the file contains no `assume`, `admit`
  or `external_body`, checked by reading and by `--no-cheating` if the pinned
  runner accepts it (verify with `prover-tools verus run --help`; do not assume
  the flag exists).
- Obligation: `INV-PARITY` and zero cost under the manual policy.
  Method: one differential example and one work-count example. Artefact:
  `count_refresh.rs`. See `Performance and parity evidence`.

### Formal verification decision

Verus is warranted for exactly one claim, `L-AMORTIZED`. It is the only
obligation quantified over every trace and every threshold, it is the cost
contract a caller relies on when choosing `N`, and its proof needs a real
inductive invariant with one non-linear step, not an unfolding of a definition.
The repository already keeps abstract-model session proofs and a required
`verus-proofs` check, so the marginal cost is one small file, one Makefile
entry, one contract-test entry, one ledger row and one developers' guide line.

Verus is not used for `INV-MANUAL-INERT`, `INV-BOUND`, `INV-ONE`,
`INV-NO-LOST-TRIGGER`, `INV-FAIL-KEEPS` or `INV-WITNESS`. Each follows from a
single transition by case analysis; a machine proof would restate the
transition, which the repository's rules reject. `INV-BOUND` may appear in the
proof file as a step lemma, labelled as non-inductive, only if the inductive
proof needs it. Tests cover these on the real session.

What the proof does not establish, and how the plan says so: it is a model
proof, not a refinement of `append`. The proof header and the ledger row must
state, in the style of `verus/session_refresh.rs`, that `auto` and `m` are
ghost counters with production exposing only `snapshot_version = auto + m`; that
`s := p` assumes contiguous ids; that version saturation and the
non-contiguous failure state are omitted; that the bound concerns successful
refreshes, not attempts; and that the connection to production is the model
test, evidence class "sampled".

Kani is declined. The kernel is one comparison, so a harness would check
`backlog >= n` against `backlog >= n`; the trace properties are unbounded,
which is outside bounded model checking; and the only arithmetic hazard, the
backlog subtraction, is removed by `saturating_sub`. Diagnostics, tracing,
metrics and the `append` control flow receive no proof obligation.

If the owner drops `EP-M3`, `L-AMORTIZED` is carried by the model test's
`N × auto ≤ s` assertion and a short argument in the `SessionRefreshPolicy`
Rustdoc, and the plan records the residual gap (sampled, not proved).

### Performance and parity evidence

No hot path is modified. The per-point loop, the HNSW insertion, the distance
kernels (scalar and SIMD), the core-distance recompute, the tree build and
label extraction are untouched. The change adds one `Option` test and at most
one subtraction and comparison per `append` call, after the loop. Algorithmic
and numerical parity therefore reduces to two checkable facts:

- `automatic_refresh_matches_manual_refresh`: two sessions with the same seed
  and source; one has `Some(4)` and appends `[0..9)` in one call; the other is
  manual, appends the same batch and calls `refresh()`. Labels, version,
  backbone and core distances (compared with `f32::to_bits`) must be equal,
  asserted with `pretty_assertions`.
- `manual_policy_adds_no_distance_calls`: using `CountingSource`, a manual
  session's `append` performs exactly the number of `distance` calls that a
  direct `CpuHnsw::insert_harvesting` sequence performs (the existing
  `harvest_expected_edges` baseline), and an automatic session performs exactly
  the calls of the manual-equivalent append-then-refresh sequence. Complete
  workload: 32 scalar points, HNSW `M = 4`, `ef_construction = 16`, seed 41,
  thresholds `None` and `Some(8)`. Threshold: zero additional calls. If Rayon
  scheduling makes the refresh call count non-deterministic, pin the comparison
  to the append phase and record why.

A timing benchmark is not planned. The predicate is O(1) per call and would be
below Criterion's noise beside HNSW insertion; no session benchmark exists to
match against; and adding one changes the benchmark workflow contracts. Native
target evidence is `make test` on the host (x86-64 Linux); minimum supported
Rust version evidence is `make test-msrv`.

Retain-the-baseline rule: if either parity test cannot be made to pass with
exact equality, or the manual policy shows any extra distance call, do not
merge the trigger. Leave `append` as it is at the base revision, record the
evidence, and escalate.

### Suggested BDD features

Adopted, not merely suggested: the repository has an `rstest-bdd` runner.
Feature file `chutoro-core/tests/features/session_refresh_policy.feature`,
bound by `chutoro-core/tests/session_refresh_policy_bdd.rs`. Runner command:

```bash
NESTED_BUILDS_PREPARED=1 cargo nextest run -p chutoro-core --all-features \
  -E 'binary(session_refresh_policy_bdd)'
```

```gherkin
Feature: Count-triggered session refresh
  A session configured with a refresh threshold refreshes itself from append.

  Scenario: Reaching the threshold publishes a snapshot
    Given a session over 8 points that refreshes every 4 points
    When the caller appends points 0 to 2
    Then the snapshot version is 0
    When the caller appends point 3
    Then the snapshot version is 1
    And the labels cover 4 points

  Scenario: One large batch causes one refresh
    Given a session over 12 points that refreshes every 4 points
    When the caller appends points 0 to 8
    Then the snapshot version is 1
    And the labels cover 9 points

  Scenario: The manual policy never refreshes from append
    Given a session over 8 points with the manual refresh policy
    When the caller appends points 0 to 7
    Then the snapshot version is 0

  Scenario: An explicit refresh restarts the count
    Given a session over 8 points that refreshes every 4 points
    When the caller appends points 0 to 2
    And the caller refreshes the session
    And the caller appends points 3 to 5
    Then the snapshot version is 1
    And the labels cover 3 points

  Scenario: A failed automatic refresh keeps the points and is retried
    Given a session over 8 points that refreshes every 3 points
    When the caller appends points 0, 1 and 3
    Then the append fails with the invalid node id code
    And the session holds 3 points
    And the snapshot version is 0
    When the caller appends point 2
    Then the snapshot version is 1
    And the labels cover 4 points
```

Scenarios map to `REQ-TRIGGER`, `REQ-TRIGGER` (`D2`), `REQ-MANUAL`,
`REQ-TRIGGER` (reset), and `REQ-FAILURE`; all belong to `EP-M1`. Keep the
feature text here synchronized with the file.

### Test kinds not used, and why

- Snapshot tests (`insta`): the change introduces no multi-variant output
  format. The existing `insta` snapshot in `session/tests/refresh.rs` must
  remain unchanged.
- End-to-end tests beyond the behavioural suite: the behavioural test drives
  the public API from an integration-test binary, which is the externally
  observable workflow. The change touches no command line, persistence, network
  or user-interface surface, and the CLI does not expose sessions (confirm with
  CodeGraph callers of `build_session` in `EP-M1`).
- Tracing capture tests: the events are diagnostics; they are reviewed, not
  asserted, unless an existing session tracing-capture helper is found during
  `EP-M1`, in which case one test asserts the failure event's fields.

## Plan of work

### `EP-M1` Count-triggered refresh in `append`

Requirements: `REQ-TRIGGER`, `REQ-MANUAL`, `REQ-FAILURE`, `REQ-SINGLE-PATH`,
`REQ-OBSERVE`; gaps `GAP-INERT`, `GAP-DEAD-FIELD`. Decisions `D1`–`D6`, `D11`.

Red first. Add `mod count_refresh;` to `chutoro-core/src/session/tests/mod.rs`
and create `count_refresh.rs` with a `//!` header. Use `rstest` fixtures from
`common.rs`; add one helper there, `session_refreshing_every(n, source_len)`,
only if no equivalent exists. Use `googletest` matchers through `assert_that!`
(which works under plain `#[rstest]`); if `expect_that!` is wanted, the test
needs `#[gtest]` placed before `#[rstest]` (googletest 0.14 documentation) and
the nextest case count must confirm each case runs once. Use
`pretty_assertions::assert_eq` for structural comparisons. Tests:

- `refresh_is_due_only_at_or_above_the_threshold` (kernel table).
- `append_below_threshold_does_not_refresh`.
- `append_reaching_threshold_publishes_once` (version 1, labels cover every
  point, `pending_edges` empty).
- `appends_accumulate_across_calls`.
- `one_large_batch_refreshes_once` (`2N + 1` points, version 1).
- `count_restarts_after_refresh::automatic`.
- `count_restarts_after_refresh::manual`.
- `manual_policy_never_refreshes_from_append` (batch larger than any
  threshold); rename the existing `append_does_not_publish_label_snapshot` to
  `append_does_not_publish_label_snapshot_under_manual_policy`.
- `insertion_failure_defers_the_refresh_to_the_next_append`:
  `append(&[0, 1, 2, 3, out_of_range])` with `N = 4` returns the bounds error,
  version stays 0, `point_count()` is 4; `append(&[])` then returns `Ok` and
  version is 1.
- `failed_automatic_refresh_keeps_points_and_reports_refresh_error`:
  `append(&[0, 1, 3])` with `N = 3` returns `CpuMstFailure` with
  `INVALID_NODE_ID`; `point_count()` grew by 3 (the `D4` witness); version 0;
  `pending_edges` non-empty; `append(&[2])` returns `Ok`, version 1, labels
  cover 4 points.
- `skipped_index_fails_every_append_until_filled`: after the same start,
  `append(&[4])` also returns `INVALID_NODE_ID` while inserting the point.
- `transient_refresh_failure_is_retried_by_an_empty_append`: with
  `FailableSource`, leave a backlog through an out-of-range tail, arm the
  source, `append(&[])` returns a `DataSource` error and `point_count()` is
  unchanged (a zero-length batch grew by zero, so the witness says "refresh");
  recover; `append(&[])` returns `Ok` and publishes.
- `retry_idiom_resumes_after_either_failure`: drives
  `append(&indices[inserted..])` after an insertion failure and after a refresh
  failure.
- `reader_observes_automatic_publication`: a `SnapshotReader` taken before the
  append sees version 1 afterwards.
- With feature `metrics`, beside `refresh_metrics.rs`:
  `automatic_refresh_increments_its_counter_once`, and
  `failed_automatic_refresh_is_counted_under_append_and_refresh_errors`.

Create the feature file and `session_refresh_policy_bdd.rs`, mirroring
`session_snapshot_bdd.rs`, and add its `[[test]]` block to
`chutoro-core/Cargo.toml`.

Run the focused commands (see `Concrete steps`); they must fail because
`is_refresh_due` does not exist and versions stay 0.

Green. In `config.rs` add:

```rust,ignore
/// Returns whether `backlog` unrefreshed points call for a refresh.
#[must_use]
pub(super) const fn is_refresh_due(self, backlog: usize) -> bool {
    match self.refresh_every_n {
        Some(threshold) => backlog >= threshold.get(),
        None => false,
    }
}
```

In `session_impl.rs` add a private query `refresh_backlog(&self) -> usize`
(`D1`) and a private command `refresh_if_due(&mut self) -> Result<()>` that
returns `Ok(())` when the kernel says no and otherwise emits a `debug!` event
with `backlog` and `threshold`, calls `self.refresh()`, and on success
increments `chutoro.session.append.auto_refreshes_total`; on failure it emits
`warn!` with `backlog`, `threshold` and the error, increments
`chutoro.session.append.errors_total` with `reason = "auto_refresh"`, and
returns the error. Replace the final `Ok(())` of `append` with
`self.refresh_if_due()`. Describe the new counter in
`describe_session_metrics`. The counter counts successful automatic
publications, so it agrees with `L-AMORTIZED`; failures are visible through the
error counters.

Delete `last_refresh_len` from the struct in `mod.rs`, from
`new_with_index_result`, and from `publish_refresh`.

Rewrite the Rustdoc of `SessionRefreshPolicy`, its field,
`with_refresh_every_n`, `refresh_every_n`, and `append` (summary, a new
"Automatic refresh" section, `# Errors`, and an example that shows the
threshold firing). State: the postcondition (`INV-BOUND`); once per call
(`D2`); the `chunks(n)` recipe; the failure contract, witness and retry idiom
(`D4`); that a backlog at or above the threshold on entry arises only after an
earlier error; the skipped-index case and its recovery (append the missing
index, or rebuild the session); that poisoned-lock failures are terminal for
the session; and the cost model (a triggering `append` may take as long as a
`refresh()`; each refresh reprocesses the whole edge set, so small thresholds
are expensive; `append` now also runs searches on the Rayon pool; and the
amortization bound limits how often refreshes happen, not what they cost),
worded as clause C4 of `Composition with roadmap 11.2.4` requires. Correct the
stale "roadmap item 11.1.4" sentence in `mod.rs`.

Refactor, as a separate commit after the functional one (`AGENTS.md` "Separate
Atomic Refactors"): extract the loop body of `append` into a private
`insert_point(&mut self, index: usize) -> Result<()>` so `append` reads as
"insert each, then refresh if due". Behaviour must not change; rerun the
focused tests and the gates.

Validation: focused tests green; `make check-fmt`, `make lint`, `make test`.

### `EP-M2` Model test, negative controls and parity evidence

Requirements: `REQ-FAILURE`, `REQ-PARITY`; invariants as listed in
`Methods per obligation`. Decisions `D9`, `D12`.

Create `chutoro-core/src/session/tests/count_refresh_model/mod.rs` and
`coverage.rs`, following the structure of `snapshot_reader_model` without
importing from it. Keep each file under 400 lines. The test must fail first for
a reason that shows it can fail: write the oracle and assertions, run it
against the `EP-M1` code with the first seeded fault applied, and record the
rejection; then revert and record the pass. Apply the other two seeded faults
the same way. Measure and record the model test's wall time; if it exceeds 20
seconds on the host, reduce the operation count before reducing case count.

Add `automatic_refresh_matches_manual_refresh` and
`manual_policy_adds_no_distance_calls` to `count_refresh.rs`. Apply the
retain-the-baseline rule if either cannot pass exactly.

Validation: focused tests green; three negative-control transcripts recorded;
`make check-fmt`, `make lint`, `make test`.

### `EP-M3` Verus model proof of the amortization bound

Requirement: `L-AMORTIZED`. Decision `D8`. Skip this milestone only if the
owner drops it at approval; then apply the fallback in
`Formal verification decision`.

Read the `verus` skill and `verus/session_refresh.rs` first. Create
`verus/session_refresh_policy.rs` with a `//!` header carrying the trust
statement, a spec state struct, a spec step function for the two transitions, a
spec predicate for the inductive invariant, a lemma that one step preserves it,
the trace lemma by induction on trace length with a `decreases` clause, and the
witness lemma. Expect to need `by(nonlinear_arith)` for the `N × (auto + 1)`
step; solver plumbing beyond that is decided when the verification conditions
are seen. Add the root to `VERUS_PROOF_FILES` in `Makefile` (and correct the
comment above it), to `DEFAULT_PROOFS` in
`tests/workflow_contracts/prover_make_targets_test.py`, to
`docs/formal-verification-ledger.md` with evidence class and stated gaps, and
to the Verus file list in `docs/developers-guide.md`, with one sentence
recording that whichever of roadmap 11.2.3 and 11.2.4 lands second extends the
model test and re-checks this header (`D15`).

Validation: `make verus` green with the new root; the model-mutation negative
control recorded and reverted; `make test-workflow-contracts`, `make lint` (for
`interrogate` over `tests/`), `make markdownlint`.

### `EP-M4` Documentation and delivery closure

Requirement: `REQ-DOCS`; gap `GAP-DOCS`. Decisions `D7`, `D10`.

- `docs/adrs/adr-0023-count-triggered-session-refresh.md` already exists and
  is Accepted (`D16`); confirm that the delivered behaviour matches it. Its
  content: context, the decision (`D1`–`D6`), the alternatives considered
  (per-boundary refresh, a `refresh_due()` query leaving the call to the
  caller, a wrapper error variant, an outcome return type), consequences (cost
  model, what is not bounded, the skipped-index loop), and the proof's role.
  Follow `docs/documentation-style-guide.md`.
- `docs/chutoro-design.md`: §12.6 "Refresh scheduling" states the contract and
  cites ADR 0023; §12.3 drops `last_refresh_len` from the structure sketch and
  from the `append` description adds the automatic step. Do not state where
  11.2.4's thresholds will live.
- `docs/users-guide.md`, "Use incremental sessions": replace the "nothing
  triggers a refresh from it yet" bullet; update the append error list, the
  retry guidance ("call `refresh()` again, or the next `append` retries"), the
  note that `append` can return `INVALID_NODE_ID`, the threading note, and the
  metrics table (new counter and the `auto_refresh` reason). Add a short
  "Refresh automatically" subsection with the retry idiom. Any Rust fence added
  there must follow the developers' guide tested-example rules.
- `docs/developers-guide.md`: "Session public APIs" (correct `const fn`, state
  the append contract); "Snapshot publication" (count-triggered refresh now
  exists and publishes through `refresh()`); "Session internal architecture"
  (the kernel, its single caller, the re-use rule from `D3`, the division of
  labour with roadmap 11.2.4 from `D13`, the derived backlog, and the metric);
  the Verus section; a line in the verification-tool guidance recording why no
  Kani harness exists for the kernel.
- `docs/repository-layout.md`: new test modules, feature file and proof file.
- `docs/contents.md`: index this ExecPlan (ADR 0023 is already indexed).
- `CHANGELOG.md`: `## [Unreleased]`, `### Changed` (`D10`).
- `docs/roadmap.md`: tick 11.2.3. Leave 11.4.5 and 11.2.4 unticked.
- Open the follow-up issue from `D7` and reference it from the count-trigger
  ADR.

Search for stale claims with CodeGraph's document search or by reading the
sections named above for "nothing triggers", "later roadmap work",
"`last_refresh_len`" and "only when `refresh()` is called"; completed ExecPlans
are excluded.

Validation: `make fmt`, then `make check-fmt`, `make lint`, `make test`,
`make markdownlint`, `make nixie`, `make verus`, `make test-msrv`. After
`make fmt`, confirm no footnote definition was merged and that only intended
Markdown files changed.

## Milestones and plateaus

- `EP-M1`. Outcome: sessions with a threshold refresh from `append`; default
  sessions are unchanged. Requirements and gaps: `REQ-TRIGGER`, `REQ-MANUAL`,
  `REQ-FAILURE`, `REQ-SINGLE-PATH`, `REQ-OBSERVE`; `GAP-INERT`,
  `GAP-DEAD-FIELD`. Acceptance evidence: tests requiring the missing trigger
  fail before wiring and pass after. Manual and explicit controls remain green.
  All five behavioural scenarios pass after implementation. `make check-fmt`,
  `make lint` and `make test` exit 0. Conformance check:
  - the trigger calls `self.refresh()` and nothing else publishes;
  - `append` and `refresh` signatures are unchanged and the compile-contract
    suite passes untouched;
  - no new public item, dependency or error variant;
  - no counter field was added; the per-point loop gained no policy work;
  - trace links in `Conformance basis` name tests that exist.
  Recovery: revert the milestone's commits; the feature is inert under the
  default policy, and the removed field is private. Remaining gaps: sequence
  coverage, parity evidence, proof, documentation outside Rustdoc.
  Compatibility decision: none. The crate is pre-1.0 (`0.1.0-beta1`); the
  behaviour change is recorded in the changelog instead.
- `EP-M2`. Outcome: the contract is checked over operation sequences and
  shown able to fail. Requirements: `REQ-FAILURE`, `REQ-PARITY`. Acceptance
  evidence: the model test passes with every coverage class present; three
  negative-control transcripts show rejection for the intended reason; both
  parity tests pass exactly; gates exit 0. Conformance check:
  - the oracle calls no production decision code;
  - the model observes only the four values `D12` and the plan allow;
  - no production code changed in this milestone (mutations reverted, and
    `git status` clean of regression files that the mutations created);
  - trace links current.
  Recovery: the milestone adds tests only; revert its commits. Remaining gaps:
  unbounded proof, documentation. Compatibility decision: none.
- `EP-M3`. Outcome: `L-AMORTIZED` is machine-checked on the abstract model.
  Requirements: `L-AMORTIZED`. Acceptance evidence: `make verus` verifies the
  new root with zero errors; the witness lemma is proved; the model mutation is
  rejected; `make test-workflow-contracts` exits 0; the ledger row states the
  gaps. Conformance check:
  - no `assume`, `admit` or trusted body;
  - the header's trust statement matches `Formal verification decision`;
  - the model's transitions match `Abstract model` and the model test's
    oracle;
  - trace links current.
  Recovery: remove the root from the Makefile, the contract test, the ledger
  and the guide, and delete the file; production code is unaffected. Remaining
  gaps: documentation. Compatibility decision: none.
- `EP-M4`. Outcome: documentation describes the delivered contract and the
  roadmap item is closed. Requirements and gaps: `REQ-DOCS`; `GAP-DOCS`.
  Acceptance evidence: every gate in `Concrete steps` exits 0; the stale
  phrases are gone from live documents; the roadmap box is ticked; the
  follow-up issue exists. Conformance check:
  - design §12.6, ADR 0023, users' guide and Rustdoc state the
    same contract;
  - no completed ExecPlan was edited;
  - final counts are within `Tolerances`;
  - discoveries are reconciled in `Outcomes & retrospective`.
  Recovery: documentation commits revert independently. Remaining gaps: none
  for this item; 11.4.5 absorbs the model test. Compatibility decision: none.

## Concrete steps

Working directory: the repository root. Enable `pipefail` so a failing gate
cannot appear to pass through `tee`. Logs go to `/tmp`; never use `/tmp` as a
build target.

```bash
set -o pipefail
B=11-2-3-count-triggered-refresh-policy
```

Focused commands. `NESTED_BUILDS_PREPARED=1` skips the nested-build warm-up
scripts, which these tests do not use. Always run tests through
`cargo nextest`, never by executing a test binary directly.

```bash
# EP-M1 unit tests
NESTED_BUILDS_PREPARED=1 cargo nextest run -p chutoro-core --all-features \
  -E 'test(/session::tests::count_refresh::/)' \
  2>&1 | tee /tmp/focus-unit-chutoro-$B.out
# EP-M1 behavioural tests
NESTED_BUILDS_PREPARED=1 cargo nextest run -p chutoro-core --all-features \
  -E 'binary(session_refresh_policy_bdd)' \
  2>&1 | tee /tmp/focus-bdd-chutoro-$B.out
# EP-M2 model test
NESTED_BUILDS_PREPARED=1 cargo nextest run -p chutoro-core --all-features \
  -E 'test(/session::tests::count_refresh_model::/)' \
  2>&1 | tee /tmp/focus-model-chutoro-$B.out
```

```plaintext
Red (EP-M1): compile error "no method named `is_refresh_due`", then, once the
  kernel exists but append is unchanged, assertion failures such as
  "snapshot_version: expected 1, got 0".
Green (EP-M1): all count_refresh tests and 5 behavioural scenarios pass.
Red (EP-M2, per seeded fault): the named test fails with a version or backlog
  mismatch, not a compile error or timeout.
Green (EP-M2): model test passes; coverage classes all non-zero.
```

Gate sequence, in this order, one at a time:

```bash
make check-fmt 2>&1 | tee /tmp/check-fmt-chutoro-$B.out
make lint 2>&1 | tee /tmp/lint-chutoro-$B.out
make test 2>&1 | tee /tmp/test-chutoro-$B.out
```

Additional gates where they apply:

```bash
make verus 2>&1 | tee /tmp/verus-chutoro-$B.out                  # EP-M3, EP-M4
make test-workflow-contracts 2>&1 | tee /tmp/contracts-chutoro-$B.out  # EP-M3
make fmt 2>&1 | tee /tmp/fmt-chutoro-$B.out                      # EP-M4, first
make markdownlint 2>&1 | tee /tmp/markdownlint-chutoro-$B.out    # EP-M3, EP-M4
make nixie 2>&1 | tee /tmp/nixie-chutoro-$B.out                  # EP-M4
make test-msrv 2>&1 | tee /tmp/test-msrv-chutoro-$B.out          # EP-M4
```

Expected result for each: exit status 0. `make test` prints a nextest summary
with no failed tests. A global or per-test budget expiry under compile
contention is not a test failure: check the summary for `FAIL` entries and the
cause before acting. Builds queue for a shared compile slot; a waiting build is
not hung.

Checks that are not ordinary repository gates:

- Proof: `make verus` (downloads the pinned prover through `uv` on first use).
- Host-only: `make lint` needs the `whitaker` wrapper on `PATH`; if absent,
  ask the user and use `make lint-clippy` only as an interim check.
- Continuous integration only: verify the enforced checks `build-test` and
  `verus-proofs` plus the plan check `kani`. Push every commit and end
  checkpoint commit messages with `[skip ci]` and omit it on the commit that
  completes each milestone.
- Human-only: approving this plan; marking the pull request ready; merging.

## Validation and acceptance

A human can verify the feature by running the behavioural suite and reading the
five scenarios, or by running the `append` Rustdoc example
(`cargo test --doc -p chutoro-core --all-features append`).

Red-Green-Refactor evidence to record in `Artefacts and notes`:

- Red: the focused unit and behavioural commands before the production change,
  with the failures quoted above.
- Green: the same commands after the minimal change.
- Refactor: the same commands and the three gates after the `insert_point`
  extraction.

Verification evidence to record: the three negative-control transcripts and
their reverts; the coverage-class counts from the model test; the model test's
wall time; the `make verus` summary line for the new root; the model-mutation
rejection; the final `git diff --numstat` totals by category.

Quality criteria:

- Tests: `make test` exits 0; every new test listed in `EP-M1` and `EP-M2`
  exists and passes; no existing test was weakened.
- Verification: every invariant in `Invariants and lemmas` is discharged by
  its method; `L-AMORTIZED` is proved by Verus or, if `EP-M3` was dropped,
  recorded as sampled.
- Lint and formatting: `make check-fmt` and `make lint` exit 0 with no new
  suppression.
- Performance: `manual_policy_adds_no_distance_calls` passes with zero extra
  calls; `make test-msrv` exits 0.
- Documentation: `make markdownlint` and `make nixie` exit 0; the stale
  phrases are absent from live documents.
- Security: no new dependency, no `unsafe`, no new trust boundary.

## Idempotence and recovery

Every step can be repeated. Tests and gates do not modify tracked files, except
`make fmt` and `make spelling`, which may rewrite Markdown and `typos.toml`;
review their diff before committing, and commit an unrelated `typos.toml`
change separately. Seeded faults are temporary: apply one, run, record, and
`git checkout -- <file>` before the next; never commit one. Delete any
`proptest-regressions` file a seeded fault produced.

Rollback: each milestone is one or more commits on the branch and reverts
cleanly in reverse order. The feature is inert unless a caller sets a
threshold, so reverting `EP-M1` restores the base behaviour exactly. If `/tmp`
or the disk fills, stop and tell the user.

## Artefacts and notes

On 2026-12-28, `count_triggered_refresh_matches_the_operation_model` rejected
three temporary production faults. Each counterexample had threshold one and
observed zero published labels where the model expected one.

- Strict comparison (`>`) failed on `Append(1)`.
- Batch length in place of backlog failed on `AppendWithInvalidTail(1)`
  followed by `FailingEmptyAppend`. The insertion error left one point due.
- Checking before insertion failed on `Append(1)`.

Each run exited 100 at the assertion. Restored production and removed only the
mutation seed before each passing rerun. The model checks eight coverage
classes over generated sequences and deterministic witnesses. The manual policy
matched direct harvest call counts. Automatic publication matched manual append
plus refresh in calls, labels, version, backbone and core distance bits.

The following excerpts pair each mutation with its restored test run. All three
failures reported `Test failed: published label length 0, expected 1.`

```plaintext
strict comparison   FAIL [1.744s]  exit 100    restored PASS [0.652s]  exit 0
batch length        FAIL [1.339s]  exit 100    restored PASS [0.742s]  exit 0
early check         FAIL [0.851s]  exit 100    restored PASS [0.613s]  exit 0
```

A diagnostic run recorded the class set before each merge into the coverage
union. The counts below include 64 generated histories and five witnesses. Each
history contributes at most once per class. Generated counts vary. The
temporary diagnostic was removed before validation.

```plaintext
Automatic                41
BelowThreshold           16
DeferredByInsertion      40
FailedEmptyRetry         22
LargeBatch               22
LargeManualBatch         12
ManualReset              41
SuccessfulRetry          9
```

Reconnaissance observations at `682f4444` (obtained, not expected):

```plaintext
chutoro-core/src/session/config.rs:32   refresh_every_n: Option<NonZeroUsize>
chutoro-core/src/session/session_impl.rs:230  pub fn append(&mut self, indices: &[usize]) -> Result<()>
chutoro-core/src/session/session_impl.rs:285  Ok(())            <- trigger goes here
chutoro-core/src/session/refresh_impl.rs:96   pub fn refresh(&mut self) -> Result<()>
chutoro-core/src/session/refresh_impl.rs:172  self.last_refresh_len = node_count;   <- only use
docs/users-guide.md:1038-1040  "nothing triggers a refresh from it yet"
docs/chutoro-design.md:3932-3934  "Count-triggered: Refresh after every N appended points."
```

Design review (2026-12-24): three independent expert reviews (structure and
alternatives; contracts and failure modes; verification proportionality) all
returned "proceed with conditions". Conditions applied: the phase-ambiguity
contract with a witness, idiom and tests (`D4`); no new file and no decision
enum (`D3`, `D11`); the refactor as a separate commit; the postcondition wording
(`INV-BOUND`); metric semantics; the Verus proof shrunk to one lemma with an
explicit trust statement (`D8`); the unreachable failure branch replaced by the
empty-append route; the generative differential suite cut to one example
(`D9`); and the budget raised to match the reviewers' estimate. Conditions
declined, with reasons: hoisting the contiguity check (`D7`); back-off (`D6`);
a public backlog accessor (the backlog is already
`point_count() - labels().len()` through public methods).

Prior art consulted: `std::io::BufWriter` (an implicit flush failure surfaces
from `write` and buffered data is kept); `googletest` 0.14 documentation on
combining its test attribute with `rstest`.

The Progress entries identify the gated commits and their review evidence.

## Interfaces and dependencies

No dependency is added. No public interface is added or changed.

At the end of `EP-M1` these must exist:

```rust,ignore
// chutoro-core/src/session/config.rs
impl SessionRefreshPolicy {
    pub(super) const fn is_refresh_due(self, backlog: usize) -> bool;
}

// chutoro-core/src/session/session_impl.rs
impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Points appended since the published snapshot was taken.
    fn refresh_backlog(&self) -> usize;
    /// Refreshes once when the count policy says the backlog is due.
    fn refresh_if_due(&mut self) -> Result<()>;
    /// Inserts one point and buffers its harvested edges (refactor commit).
    fn insert_point(&mut self, index: usize) -> Result<()>;
}
```

Unchanged and relied upon: `ClusteringSession::append`,
`ClusteringSession::refresh`, `ClusteringSession::point_count`,
`ClusteringSession::labels`, `ClusteringSnapshot::label_slice`,
`SnapshotPublisher::latest`, and `ClusteringSession::publish_refresh`.

Ownership and re-use policy, in hexagonal-architecture terms: the policy value
and its kernel are pure domain logic in `config.rs`, with no I/O and no
knowledge of the session; `refresh_if_due` is the imperative shell that reads
state, asks the kernel, and invokes the existing refresh command. Only
`refresh_if_due` calls the kernel, and only `append` calls `refresh_if_due`.
Any future trigger that decides whether `append` refreshes must extend this one
decision point rather than add a second check elsewhere in `append`, and must
publish through `refresh()`. Which mode a refresh runs is decided inside
`refresh()` by roadmap 11.2.4's `RefreshDecision`, not here.

Metrics (feature `metrics`): new counter
`chutoro.session.append.auto_refreshes_total` (successful automatic
publications); new label value `reason = "auto_refresh"` on the existing
`chutoro.session.append.errors_total`. Both are low-cardinality.

Test-support reuse: `session_builder`, `make_session`,
`session_test_source_with_len`, `harvest_expected_edges`, `FailableSource`,
`CountingSource` and `suite_proptest_config`. Do not add a failure-injection
mode to `FailableSource`; the empty-append route makes it unnecessary for this
item's tests. The shared matrix uses that two-call form too, except row 6, for
which the 11.2.4 plan adds a test source that fails from a given distance-call
ordinal; if that ordinal proves unstable under Rayon, row 6 falls back to the
two-call form and records the limitation.

## Revision note

- 2026-12-24: Initial draft from reconnaissance at `682f4444` and a
  three-reviewer design review. The review changed the first design in these
  ways: the Verus scope shrank from three lemmas to one; the trigger helper
  moved from a proposed new file into `session_impl.rs`; the error contract
  gained an explicit witness and retry idiom; the model test's failure
  injection changed route; the differential suite became one example; and the
  budgets rose to the reviewers' estimate. No implementation has started; the
  plan awaits approval.
- 2026-12-26: Cross-plan coordination with roadmap 11.2.4 (PR #559). Added
  `Composition with roadmap 11.2.4` and decisions `D13`–`D15`; amended `D3` and
  `D4`; renamed the model's automatic-refresh counter from `a` to `auto` to
  match the linking invariants; scoped the no-second-counter constraint to the
  backlog; removed the hard-coded ADR number, which `main` has since used;
  reworded the cost model so that the frequency bound is not read as a cost
  bound; and added owner decision 7 and a conditional code budget. Reviewed the
  11.2.4 plan at `1c044993` and aligned the matrix (twelve rows) and the
  model-extension wording with it. What remains to do is unchanged except that
  the item landing second also writes the shared matrix and extends the model
  test. No implementation has started; the plan awaits approval.
- 2026-12-26: The maintainer accepted owner decisions 1–7 and ratified the
  ADR, with this pull request leading on ADRs. Added ADR 0023 and its index
  entry, decision `D16` (superseding `D14`), and merged `origin/main` at
  `9630dfff`. `EP-M4` now checks the ADR against delivery and no longer creates
  it. Implementation has not started.
- 2026-12-26: Landing order decided (11.2.3 first) and #559 stacked on this
  pull request; removed the conditional code budget for landing second.

2026-12-27. Recorded explicit implementation approval before starting EP-M1.

2026-12-28. Recorded implementation, validation and the D7 follow-up.
