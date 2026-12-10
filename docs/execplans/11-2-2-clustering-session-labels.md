# 11.2.2 Publish label snapshots to readers without blocking the writer

This ExecPlan (execution plan) is a living document. The sections `Constraints`,
`Tolerances (exception triggers)`, `Risks`, `Progress`,
`Surprises & discoveries`, `Decision log`, `Outcomes & retrospective`,
`Conformance basis`, and `Verification plan` must be kept up to date as work
proceeds.

Status: COMPLETE (2026-12-03). `EP-M1`, `EP-M2` and `EP-M3` are delivered, and
ADR-0017 is accepted.

Branch: `11-2-2-clustering-session-labels`

Roadmap item: `11.2.2` in `docs/roadmap.md`.

## Purpose / big picture

Chutoro is a Rust clustering library implementing FISHDBC, a hierarchical,
density-based clustering algorithm built on an approximate nearest-neighbour
graph. Its `ClusteringSession` type maintains a clustering that grows over
time. The caller appends source indices with `session.append(&[...])`, calls
`session.refresh()` to recompute the clustering, and reads the resulting flat
labels (one cluster number per point) with `session.labels()`. That accessor
returns an `Arc<Vec<usize>>`, a reference-counted vector that nobody can
modify. Each successful refresh _publishes_ a new label snapshot, meaning it
replaces the session's current snapshot with a new one, and advances
`session.snapshot_version()` by one.

Roadmap item 11.2.1 already shipped `labels(&self) -> Arc<Vec<usize>>`, because
its acceptance criteria were phrased in terms of that accessor (see
`docs/adrs/adr-0010-incremental-refresh-domain-boundary.md`). It did not
deliver the property this item names: reading the latest snapshot **without
blocking the writer**. Design §12.6 promises a single-writer, multiple-reader
model in which "readers never block the writer and vice versa". Today that is
false for any reader on another thread:

- `append` and `refresh` take `&mut self`, so a program that shares one session
  between a writer thread and reader threads has to wrap it in a lock, typically
  `Arc<RwLock<ClusteringSession<D>>>`. The repository's own concurrency tests
  (`chutoro-core/src/session/tests/concurrency.rs`) do exactly that.
- Under that lock, a reader calling `labels()` holds a read guard, so the
  writer's `refresh()` cannot start until every reader has let go. Every reader
  then waits for the whole refresh, which rebuilds a minimum spanning tree in
  O(E log E) time for E candidate edges, before it can read even the previous
  snapshot.
- A reader cannot read `labels()` and `snapshot_version()` as one consistent
  pair without holding the lock across both calls, because they are stored in
  two separate fields. Reading a version from one refresh and labels from
  another is called a _torn read_ in this plan.

After this change, a caller asks the session for a detached reader handle and
gives clones of it to any number of threads:

```rust,ignore
let mut session = ChutoroBuilder::new()
    .with_min_cluster_size(2)
    .build_session(source)?;
let reader = session.snapshot_reader(); // SnapshotReader: Clone + Send + Sync + 'static

std::thread::scope(|scope| {
    scope.spawn(|| {
        let snapshot = reader.snapshot(); // Arc<ClusteringSnapshot>: one consistent pair
        report(snapshot.version(), snapshot.label_slice());
    });
    session.append(&[0, 1, 2, 3])?; // the writer keeps &mut access; no caller lock
    session.refresh()            // publication never waits for a refresh or a held snapshot
})?;
```

Readers never borrow the session, never hold a lock while doing their own work,
and never see a torn read. A refresh computes everything outside any lock.
Publication then replaces one pointer inside a critical section, and a reader's
critical section is a single reference-count increment. A _critical section_ is
the code that runs while a lock is held. A reader that keeps an old snapshot
keeps exactly that snapshot, unchanged, for as long as it likes, without
delaying the writer. The existing `session.labels()` keeps its signature.

Preserved behaviour: `labels()` still returns `Arc<Vec<usize>>`, and its length
still equals `point_count()` after every successful refresh. The version still
advances by exactly one per successful refresh and saturates at `u64::MAX`.
Publication remains all-or-nothing, so a failed refresh publishes nothing. One
signature change is deliberate: `snapshot_version()` stops being a `const fn`,
because it now reads through the published snapshot.

Clarified behaviour, documented for the first time: a snapshot covers points
`[0, len)` only. After `append` without `refresh`, `point_count()` exceeds the
snapshot's length, so a reader must index labels by snapshot length, not by
`point_count()`. Core distances are not part of the snapshot.

### What this plan does and does not authorize

It authorizes:

- two new public types, `ClusteringSnapshot` (the published value) and
  `SnapshotReader` (the handle);
- two new `ClusteringSession` methods, `snapshot` and `snapshot_reader`;
- removing `const` from `ClusteringSession::snapshot_version`;
- one new ADR, ADR-0017, and an amendment banner on ADR-0010;
- a `FailableSource::with_values` constructor in shared test support;
- rewording roadmap items 11.4.4 and 12.1.1 so they match what ships.

It adds no production dependency (decision `D1`).

It does not authorize:

- count-triggered refresh (11.2.3);
- `refresh_full` (11.2.4);
- historical-edge retention (11.2.5);
- the full snapshot-consistency suite (11.4.4) or the session state-machine
  suite (11.4.5), both of which build on the tests introduced here;
- the richer `ClusteringSnapshot` fields of design §13.1 (probabilities,
  cluster statistics, lineage, `ClusterLabel`, `SnapshotVersion`), which remain
  roadmap 12.1.x.

## Constraints

- Implementation begins only after the user explicitly approves this plan.
- `ClusteringSession::labels(&self) -> Arc<Vec<usize>>` keeps its exact
  signature (roadmap wording and ADR-0010 commitment).
- Publication stays all-or-nothing. The published snapshot changes only after
  every fallible step of `refresh` succeeds, inside the infallible
  `publish_refresh` block in `chutoro-core/src/session/refresh_impl.rs`.
- Exactly one code path may publish: `ClusteringSession::publish_refresh`,
  through a publisher method that takes `&mut self`. No public type may expose
  a way to publish or modify a snapshot.
- No lock is held while a refresh computes, while a reader runs its own code,
  or while an old snapshot is freed.
- No new production or development dependency. `arc-swap` is explicitly
  rejected for this item (`D1`).
- No new `ChutoroError` variant. Nothing in this item can fail at run time.
- No `unsafe`, no `unwrap`/`expect` outside tests, and no lint suppression
  without a tightly scoped reason (`Cargo.toml` `[workspace.lints.clippy]`
  denies `indexing_slicing`, `expect_used` and others in all code;
  `clippy.toml` only relaxes `expect` in tests).
- No code file may exceed 400 lines (`AGENTS.md`). `session/mod.rs` is 284
  lines today; new accessors go in a new file if `mod.rs` would cross 400.
- Every new module starts with a `//!` comment, and every public item has
  Rustdoc with an example (`AGENTS.md`, `docs/rust-doctest-dry-guide.md`).
- Tests must not mutate environment variables.
- Historical ExecPlans (`docs/execplans/11-2-1-*.md` and earlier) must not be
  edited. ADR-0010's decision text must not be rewritten; it receives only the
  style guide's `Amended by ADR-0017` banner and an `## Amendments` section.
- Do not install, upgrade or downgrade Whitaker; `make lint` uses the installed
  wrapper.

## Tolerances (exception triggers)

Comparison base: the required base of the delivered PR, `main` at `f8b48922`.
Earlier bases `a4d98676`, `a9efe097`, `afbc1a11` and `028c976` appear below
only as history, and the measurements taken against them are historical. The
plan's original planning base was `028c976`; it remains in the reconnaissance
records below as history, and the comparisons taken against it are historical
measurements, not the delivery count. Counting command, run from the repository
root:

```bash
git diff --numstat f8b48922 -- . ':(exclude)docs/execplans/*'
```

Classification is whole-file, except where noted:

- Code: `*.rs` under `chutoro-core/` and `chutoro-compile-contracts/`,
  `*.feature` and `*.stderr` files, the fenced Rust program in
  `chutoro-core/docs/session-refresh-example.md`, and the one-line registry
  addition in `scripts/release/release_consumer_documents.py`. The example file
  is classified hunk by hunk, because its fence is executable test input.
- Configuration: `Cargo.toml` files and `Cargo.lock`, including the
  compile-contract fixture's lockfile.
- Documentation: other `*.md` under `docs/` and the prose of
  `chutoro-core/docs/session-refresh-example.md`.
- This ExecPlan is excluded from every count.

Limits, each measured as net lines (additions minus deletions) and enforced
independently:

- Files: if more than 28 non-ExecPlan files change, stop and escalate.
- Code: if code exceeds +1,300 net lines, stop and escalate.
- Configuration: if configuration changes by more than +8 net lines, or
  changes anything other than one `[[test]]` block for `session_snapshot_bdd`
  with `required-features = ["cpu"]` in `chutoro-core/Cargo.toml` (decision
  `D13`), stop and escalate. No dependency is added, so `Cargo.lock` must not
  change.
- Documentation: if documentation exceeds +600 net lines, stop and escalate.
- Interface: any public item beyond `ClusteringSnapshot`, `SnapshotReader`,
  `ClusteringSession::snapshot`, `ClusteringSession::snapshot_reader` and the
  `const` removal on `snapshot_version` requires escalation.
- Architecture: holding a lock across refresh computation or reader code,
  giving readers any publish or modify capability, or publishing from any path
  other than `publish_refresh` requires escalation.
- Iterations: if a gate still fails after three fix attempts on the same
  cause, stop and escalate.
- Flakiness: if any new concurrency test fails even once on a re-run without a
  code change, stop and escalate. Do not add retries.
- Time: if a milestone takes more than six hours of active work, stop and
  escalate.
- Ambiguity: if the noise-label representation (issue #462) or the
  `SnapshotVersion` newtype has to be settled to finish this item, stop and
  escalate. This plan treats label values as opaque and keeps versions as `u64`.

Budget evidence (see `Context and orientation`): the closest predecessor,
11.2.1, set 14 files and +1,000 lines. It finished at 43 files and +6,710
insertions after one approved increase. Its growth came from a new pure
pipeline, a Verus proof file, a build-script example loader and five milestones
of documentation, and none of those recur here. 11.1.2, 11.1.3 and 11.1.4
stayed inside 8–12 file limits with no recorded increase. This item adds one
small module, rewires two fields, and is test-heavy. The estimate is about 20
files and +800–1,000 code lines, roughly 70% of them tests, with about six
configuration lines (the `D13` test-target block) and +400–480 documentation
lines. The limits carry about 30% contingency because 11.2.1 showed that
`-D warnings`, the 400-line cap and compile contracts add files late.

Escalation record (2026-12-03; recomputed 2026-12-10 against the rebased base):
the delivered change exceeds two limits, measured against the required base
`f8b48922`. It changes 41 non-ExecPlan files (limit 28) for +2,814 net code
lines (limit +1,300), made up of 2,807 Rust, feature and stderr lines, six
changed code lines in the executable example fence, and one Python registry
line; the guide example must also compile as a doctest. Documentation is +393
(limit +600) and configuration is exactly the one approved `[[test]]` block
(+6). Earlier measurements were 41 files and +2,809 code lines against
`f8b48922` before the CodeScene refactor of the poison test, 41 files and
+2,790 code lines against `f8b48922` before the final test-assertion repair, 41
files, +2,657 code lines and +389 documentation lines against `f8b48922` before
the poison-recovery repair, 39 files, +2,643 code lines and +350 documentation
lines against `f8b48922` before the guide example became executable, 39 files,
+2,643 code lines and +348 documentation lines against `a4d98676`, 39 files,
+2,643 code lines and +360 documentation lines against `a9efe097`, 38 files and
+2,572 code lines at `841ab4a9` (against `afbc1a11`), 39 files and +2,642 code
lines at `dde95bac` (against `afbc1a11`), and 37 files and +2,314 code lines
against `20777aab`. The causes are structural rather than added scope:

- the 400-line cap splits the new code into `snapshot.rs`,
  `snapshot_reader.rs` and `snapshot_impl.rs`, and the test suites into the
  `snapshot_reader_model/` and `session_snapshot_bdd/` child modules;
- `AGENTS.md` requires a Rustdoc example on every new public function, which
  contributes about 250 code lines;
- about 1,700 of the code lines are tests (unit, model, concurrency,
  behavioural and trybuild);
- `main`'s documentation registry requires every marked fence in the users'
  guide to be a complete, registered `rust` example, so the reader snippet is a
  tested program listed in the compile-contracts and release-consumer
  registries.

The public interface is exactly the authorized set, and the two fixture splits
and the local behavioural source are recorded as `D16` and `D17`. The current
delivery count uses the `f8b48922` comparison base and command in `Tolerances`;
the `a4d98676`, `a9efe097`, `afbc1a11` and `028c976` measurements are
historical.

On 2026-12-03 the user explicitly authorized the agent to decide this overage
for PR #482. Under that authorization the delivery **accepts the overage** for
this PR: 41 non-ExecPlan files and +2,814 code lines against `f8b48922`, with
documentation at +393 and configuration at the approved `[[test]]` block. The
structural justification is the paragraph above; the growth is the
repository-mandated file splits, Rustdoc examples and test volume, not added
interface or scope. The decision reopens if the user reverses the authorization
(`D21`).

## Risks

- Risk: the std lock makes "never blocks" weaker than §12.6's wording.
  Severity: medium. Likelihood: certain. Status: accepted by the maintainer on
  2026-11-30, who ruled that "without blocking the writer" permits
  synchronization around a single `Arc` clone (`D1`). Mitigation: the plan
  states the precise guarantee and updates §12.6, ADR-0010 (by amendment
  banner), the roadmap wording and the users' guide to match. The guarantee is
  that publication never waits for a refresh, for reader code, or for a held
  snapshot. It can wait only for another thread's single pointer copy. A wait
  is short while the holder stays in its critical section, but no strict bound
  holds: the scheduler and lock fairness can delay it, and readers may acquire
  the lock before a waiting writer, so this design does not prevent writer
  starvation. ADR-0017 records the lock-free alternative and the evidence that
  would justify it later.
- Risk: a later roadmap item adds a second publication path, for example
  count-triggered refresh inside `append` (11.2.3), `refresh_full` (11.2.4),
  seeding (11.3.1) or restore (12.2.3), and breaks version monotonicity or
  silently strands existing readers. Severity: high. Likelihood: medium.
  Mitigation:
  - `publish_next` takes `&mut self`, so the compiler rejects concurrent
    publishers.
  - The developers' guide states that every publication goes through
    `publish_refresh`.
  - The publisher is created once, in the session constructor. Replacing it
    would freeze every existing reader, so the guide forbids it.
  - Seeded or restored sessions must use a named
    `SnapshotPublisher::with_initial` extension, which this item does not add.
- Risk: the concurrency stress test hangs or flakes under compile-admission
  contention on a shared 6-core host. Severity: medium. Likelihood: low.
  Mitigation:
  - Barriers make the observed version set deterministic.
  - Every wait has a deadline.
  - A drop guard on the writer releases waiting readers if it panics.
  - Results are collected and asserted on the main thread.
  - Thread counts are small: four readers and four cycles.
- Risk: the trybuild compile contract or the no-`cpu` fixture needs updating
  for the new types. Severity: low. Likelihood: certain. Mitigation: planned in
  `EP-M2`. The fixture lockfile
  `chutoro-compile-contracts/tests/fixtures/session_api_without_cpu/Cargo.lock`
  is unaffected because no dependency is added. Do not regenerate it.
- Risk: `snapshot_version()` losing `const` breaks a caller. Severity: low.
  Likelihood: low. Mitigation: a repository search found no `const` use (the
  `public_const_apis.rs` contract does not use it), and the crate is pre-1.0
  and unreleased, so no compatibility shim is warranted. Recorded in
  `docs/v0-1-0-migration-guide.md`.
- Risk: the saturation test writes the private `snapshot_version` field, which
  disappears. Severity: low. Likelihood: certain. Mitigation: the test seeds
  the publisher through a test-only method (`EP-M1`).
- Risk: `ClusteringSnapshot` lands before 12.1.1 defines its full shape.
  Severity: medium. Likelihood: certain. Mitigation: all fields are private, so
  adding §13.1's fields later is not a breaking change. `Eq` is not derived,
  because a later `f32` field would force its removal. The 12.1.1 roadmap text
  is reworded to "extend" this type (`D2`).

## Progress

- [x] (2026-11-28 14:10Z) Branch renamed to `11-2-2-clustering-session-labels`,
  upstream configured for `origin/11-2-2-clustering-session-labels`.
- [x] (2026-11-28 14:40Z) Reconnaissance by a Wyvern team: session code,
  test infrastructure, documentation surface, and historical budgets.
- [x] (2026-11-28 14:50Z) Prior-art check on `arc-swap` progress guarantees.
- [x] (2026-11-28 15:30Z) Initial draft written and committed (`5242ba3`).
- [x] (2026-11-28 16:45Z) Community-of-experts design review (four reviewers:
  structure and contracts, failure modes and cost, verification and tests,
  alternatives and long-term fit) applied in this revision.
- [x] (2026-11-28 17:20Z) Branch pushed; draft pull request #482 opened.
- [x] (2026-11-30) Maintainer decisions recorded: "without blocking the
  writer" permits synchronization around a single `Arc` clone (`D1`); removing
  `const` from `snapshot_version` is accepted (`D12`); the no-Verus, no-Kani,
  no-`loom` decision is accepted (`D10`).
- [x] (2026-11-30) Plan reconciled with `main` at `1950f5b`. The only material
  change is the new convention that a test target using a `cpu`-gated export
  declares `required-features` (`D13`). Session code, ADR numbering and the
  11.x and 12.1 roadmap entries are unchanged.
- [x] (2026-12-03) Plan approved by the user for implementation.
- [x] (2026-12-03) Rebased onto `main` at `848334f`; nothing changed under
  `chutoro-core/src/session/` since the plan's `1950f5b` reconciliation.
  `cargo nextest run -p chutoro-core -E 'test(/session::/)'` passed 82/82
  before any edit.
- [x] (2026-12-03) `EP-M1` Internal rewire:
  `chutoro-core/src/session/snapshot.rs` adds `ClusteringSnapshot`,
  `next_snapshot_version` and the private `SnapshotPublisher`; the session's
  `labels` and `snapshot_version` fields are replaced by `published`, and
  `publish_refresh` publishes through `publish_next`. Red evidence was
  `error[E0432]: unresolved imports` (not the plan's predicted E0425).
  `next_snapshot_version_cases` (5 rows) and
  `fresh_publisher_holds_an_empty_version_zero_snapshot` pass, the adapted
  saturation test passes, and all 88 session tests pass. Gate evidence
  (2026-12-03): `make check-fmt`, `make lint` (rustdoc, Clippy, Whitaker,
  yamllint, actionlint) and `make markdownlint` (including spelling) passed, as
  did `make nixie`. A verbatim `make test` could not complete while the shared
  host's compile-admission queue held about 200 pending compilations: the
  `warm-compile-contracts-default` setup script exhausted its 600 s allowance
  even with a warm build, running zero tests. The identical nextest selection,
  run with only the setup-script budgets raised in a private config file,
  passed 1,851 of 1,851 tests (1 skipped), and `make test-doc` ran the
  workspace doctests separately.
- [x] (2026-12-03) `EP-M2` Public reader surface. `ClusteringSnapshot` is
  public with `version`, `labels` and `label_slice`; `SnapshotReader` lives in
  `session/snapshot_reader.rs`; the session accessors and their threaded
  example live in `session/snapshot_impl.rs`. Red evidence was `error[E0432]`
  for the unresolved re-exports plus `error[E0599]` for the missing
  `snapshot_reader` and `snapshot` methods. Green evidence: the 14 focused
  unit, progress, `Debug`, failure-path and model tests pass, the 10
  `session_snapshot_bdd` scenarios pass, all 93 session tests pass, the
  concurrency test passes 50 of 50 stress iterations, and both compile-contract
  tests pass with the new pass and compile-fail fixtures.
  - Test files were split to honour the 400-line cap: the model's pure
    classifier lives in `session/tests/snapshot_reader_model/coverage.rs`, and
    the behavioural suite's steps and source live in
    `tests/session_snapshot_bdd/{steps,source}.rs`.
  - Gate evidence (2026-12-03): `make check-fmt`, `make lint-clippy` and
    `make lint-whitaker` passed. The full nextest selection passed 1,866 of
    1,866 tests (1 skipped), and the workspace doctests passed. The first
    doctest run failed on the threaded `snapshot_reader` example because
    `mpsc::Receiver` is not `Sync`; moving the receiver into the spawned
    closure fixed it. A verbatim `make test` remains constrained by the same
    saturated-compile-queue setup-script budget recorded under `EP-M1`.
- [x] (2026-12-03) `EP-M3` Published example, documentation, ADR-0017 and
  roadmap closure. The example creates a reader before `append`, then asserts
  the published version, the label slice, and the shared allocation. ADR-0017
  is accepted; ADR-0010 carries the amendment banner and an `## Amendments`
  section. Design §12.2, §12.3 (including Figure 3), §12.5, §12.6 and §13.1
  match the shipped code. The users' guide gains "Reading snapshots from other
  threads"; the developers' guide gains the new signatures and the "Snapshot
  publication" convention; repository layout, migration notes and contents are
  updated; the roadmap marks 11.2.2 complete and rewords 11.4.4 and 12.1.1.
  Gate evidence: `make fmt`, `make check-fmt`, `make markdownlint` (including
  spelling) and `make nixie` pass; the published-example, append and snapshot
  behavioural suites pass; the full nextest selection and workspace doctests
  pass (see `EP-M2`).
- [x] (2026-12-03) CodeRabbit pre-merge review repair. Its Testing (Overall)
  check asked for a direct reader-side regression for "a reader never waits for
  a refresh". A test-only `RefreshPause` rendezvous holds a refresh inside the
  computation, after the core-distance recompute and before the rebuild;
  `reader_loads_complete_while_a_refresh_is_paused_mid_computation` runs
  `snapshot()` and `snapshot_version()` on worker threads with 5-second
  deadlines, releases the writer before asserting, and observes the previous
  publication while the writer is paused and the next one after release
  (`D18`). A follow-up round restored the concurrent version check as
  `concurrent_versions_match_the_last_publication`. The check's other two
  suggestions are dispositioned on the PR as already covered: the
  session-wide-lock contrast harness is the plan's required negative control,
  and `concurrent_readers_see_paired_monotone_snapshots` plus the model suite
  replace the deleted `snapshot_version` immutability checks. The plan's status
  is now COMPLETE, answering the Developer Documentation warning.
- [x] (2026-12-03) Tolerance decision. On 2026-12-03 the user authorized the
  agent to decide the overage for PR #482. The overage is accepted under that
  authorization, recorded in `Tolerances` and `D21`.
- [x] (2026-12-03, 2026-12-06, 2026-12-07) Rebases onto `main`. `main`
  independently added ADR-0012 (upper-layer isolation policy) at `afbc1a11`,
  ADR-0013 (CodeScene coverage gate boundary) at `a9efe097`, and ADR-0014
  (trusted workspace publishing), ADR-0015 (CLI configuration layering) and
  ADR-0016 (CI runner-placement telemetry) at `a4d98676`, each collision
  renumbering this item's ADR. The rebased history makes `main`'s records the
  first appearance, so this item's ADR moved 0012→0013→0014→0017 with the style
  guide's duplicate-number notes and every inbound link updated (`D19`). The
  2026-12-07 rebase onto `a4d98676` also resolved conflicts in
  `docs/contents.md`, `docs/repository-layout.md` and `docs/users-guide.md`: it
  kept `main`'s new ADR and batch-distance material, moved the reader guide
  into the incremental-session section, and ported the snapshot migration note
  into `main`'s replacement `docs/v0-1-0-migration-guide.md` after `main`
  deleted `docs/migration-notes.md`. The relocated reader snippet needed a
  `tested-example` marker because the release consumer refuses an unmarked
  fence; it stays `rust,ignore` and is excluded from the compiled examples. A
  second 2026-12-07 rebase onto `f8b48922` followed prerequisite PR #514, which
  bumped `serde_json` to 1.0.157 for RUSTSEC-2026-0649 and RUSTSEC-2026-0650;
  it replayed without conflicts and inherited the patched lockfile. The branch
  SHAs cited in earlier entries (`5242ba3`, `fe9f7303`, `ec5ea80b`, `841ab4a9`,
  `dde95bac`) name the pre-2026-12-07 commits; their replayed counterparts have
  new IDs, and each measurement stays bound to the revision where it was taken.
- [x] (2026-12-03) ExecPlan completeness-assessment repair. The assessment
  found that the coverage classifier credited `HoldSnapshot` when no reader
  existed, and that the four model negative controls had no run records. The
  classifier now mirrors the runtime no-op and has positive and negative unit
  tests; each control was run and its rejection recorded in the Verification
  plan (`D20`). The pause-hook progress wording was corrected, and the
  assessment's tolerance item was raised with the maintainer. The verbatim
  `make test` gate now passes on this candidate: 1,882 of 1,882 tests with 1
  skipped, followed by the workspace doctests. The earlier setup-script
  expiries were host-contention effects, not test or product defects.

- [x] (2026-12-03) Formal review repair. CodeRabbit's first full review
  requested ten minor changes and one pre-merge Testing (Overall) item; all
  were applied. The model oracle now checks the reader allocation immediately
  after a rejected refresh; the coverage test no longer requires an exact
  observation count (saved replays add observations); the progress and contrast
  tests release and report bounded completion before joining, and the contrast
  test signals the write attempt before its timeout; the reader release waits
  use `recv`; the BDD success step asserts the refresh result; the lock-wait
  and starvation claims in ADR-0017 (then numbered 0013), the plan and the
  roadmap, and the users' guide writer note, now state the refined guarantee. A
  new poison-recovery test covers every reader and publisher `into_inner` path,
  and the session Rustdoc examples now execute as doctests (`D22`).
- [x] (2026-12-10) Verbatim gate on the final candidate. `make test` passed on
  `f07e35d4` on a clean GitHub-hosted runner: nextest ran 2,421 tests with
  2,421 passed and 1 skipped, followed by the workspace doctests, all of which
  passed. Run: <https://github.com/leynos/chutoro/actions/runs/48584493425> (the
  `verbatim-gate` job, which checks out the candidate SHA). The local host
  could not complete the same gate: the shared compile-admission queue
  exhausted the nextest setup-script budgets, later the nextest 80-minute
  global timeout after 1,057 of 2,421 tests, and the worktree's `target/`
  directory was removed between sessions. The gate was therefore run on a clean
  hosted runner, as the assessment requested. The only change after this run is
  this ExecPlan record.
- [x] (2026-12-10) Verbatim gate on the repaired code head. The assessment
  renewal asked for gate evidence covering the poison-recovery repair, so the
  pinned hosted gate was rerun on `55c80cde`: `make test` passed with 2,421
  tests run, 2,421 passed and 1 skipped, followed by the workspace doctests,
  all passing. Run:
  <https://github.com/leynos/chutoro/actions/runs/48638482802> (the
  `verbatim-gate` job, checkout pinned to the candidate SHA). The only change
  after this run is this ExecPlan record.
- [x] (2026-12-10) Verbatim gate on the final code head. After the final
  warning-assertion repair, the pinned hosted gate was rerun on `733af56d`:
  `make test` passed with 2,421 tests run, 2,421 passed and 1 skipped, followed
  by the workspace doctests, all passing. Run:
  <https://github.com/leynos/chutoro/actions/runs/48645403185> (the
  `verbatim-gate` job, checkout pinned to the candidate SHA). The only change
  after this run is this ExecPlan record.
- [x] (2026-12-10) Verbatim gate after the CodeScene refactor. The pinned
  hosted gate was rerun on `12f82b7e`: `make test` passed with 2,421 tests run,
  2,421 passed and 1 skipped, followed by the workspace doctests, all passing.
  Run: <https://github.com/leynos/chutoro/actions/runs/48654233426> (the
  `verbatim-gate` job, checkout pinned to the candidate SHA). The only change
  after this run is this ExecPlan record.
- [x] (2026-12-10) Final assessment and pre-merge reconciliation. The
  assessor's whole-plan verdict is clear on `94ba3ee1`, with one documentation
  correction: the code total counts the one-line Python registry entry. After
  the module-documentation and poison-recovery repairs the final total is
  +2,814 (2,807 Rust, feature and stderr lines + 6 example-fence lines + 1
  Python line), and the classification says so. The saved pre-merge
  assessment's Module-Level Documentation row was valid against
  `chutoro-core/tests/support/failable_source.rs`; its module docs now state
  the purpose, utility and include relationships. The Unit Architecture row's
  preferred remedy (a public `Result` poison error) contradicts the approved
  interface and ADR-0017's poison-recovery decision, so it is rebutted with
  that evidence.
- [x] (2026-12-10) Poison-recovery observability repair. CodeRabbit's saved
  Unit Architecture row correctly noted that the developers' guide requires a
  `chutoro::poison_recovery` WARN for every recovered lock, and that the
  publication cell recovered silently. The publisher (including the test seed
  path) and both reader accessors now emit the fixed message with the
  `session.snapshot_publication` resource; the guide's resource table and
  ADR-0017 record it, the public reader docs describe recovery, and the poison
  regression captures the target, message and resource for the reader and
  writer recoveries and requires an unpoisoned access to stay silent. The
  earlier rebuttal's precedent claim was wrong: `DistanceCache` does emit the
  warning.
- [x] (2026-12-10) Final warning-assertion and count repair. The poison
  regression's negative check now counts every event on the
  `chutoro::poison_recovery` target independently of the message and resource
  filters, so a recovery warning with different fields cannot slip through, and
  the final check also requires every target event after the recoveries to be a
  publication-cell warning. The final delivered size is 41 non-ExecPlan files,
  +2,814 code lines (2,807 Rust, feature and stderr lines + 6 example-fence
  lines + 1 Python line) and +393 documentation lines against `f8b48922`, with
  +6 configuration lines.
- [x] (2026-12-10) CodeScene repair. The hosted CodeScene gate reported a
  Large Method advisory against
  `poisoned_publication_lock_recovers_for_readers_and_writer` (79 lines). The
  test now uses `captured` for the recording subscriber, a
  `poison_publication_lock` helper and field-specific counters; the function is
  well under the threshold and the file scores 10.00 under `cs check`. The
  final delivered size is 41 non-ExecPlan files, +2,814 code lines (2,807 Rust,
  feature and stderr lines + 6 example-fence lines + 1 Python line) and +393
  documentation lines against `f8b48922`, with +6 configuration lines.

## Surprises & discoveries

- Observation: `ClusteringSession::labels` already exists.
  Evidence: `chutoro-core/src/session/mod.rs` defines
  `pub fn labels(&self) -> Arc<Vec<usize>>`; the 11.2.1 Decision log and
  ADR-0010 record that it landed early. Impact: this item's substance is the
  non-blocking, multi-reader contract, not the accessor.
- Observation: the "never blocks the writer" claim is untrue for cross-thread
  readers and is untested. Evidence: `session/tests/concurrency.rs` shares the
  session as `Arc<RwLock<ClusteringSession>>`, never calls `labels()`, and
  never refreshes while readers run. The same claim appears in design §12.3,
  §12.5 ("Early `labels()` accessor") and §12.6, in ADR-0010, in the
  `ClusteringSession` Rustdoc and in the users' guide. Impact: the gap is real,
  which motivates the reader handle. The wording is corrected everywhere it
  appears.
- Observation: labels and version are separate fields, so no reader could read
  a consistent pair without a lock. Impact: the snapshot pairs them.
- Observation: design §13.1 already specifies a `ClusteringSnapshot` that
  "replaces the raw `Arc<Vec<usize>>`", and roadmap 12.1.1 requires 11.2.2.
  Evidence: `docs/chutoro-design.md` §13.1; `docs/roadmap.md` 12.1.1. Impact:
  this item introduces that type's first two fields instead of a separately
  named type that 12.1.1 would then have to replace (`D2`).
- Observation: `arc-swap` 1.9.2, the version in `Cargo.lock`, has known
  memory-safety bugs. Evidence: the crate's own `CHANGELOG.md`. Version 1.9.4
  fixed a use-after-free involving strong and weak pointers stored in different
  instances. Version 1.9.5 fixed `load` returning a value stored into a
  _different_ instance after a freed address was reused. Versions 1.9.0 and
  1.9.1 strengthened orderings because the "original proofs [were] based on
  wrong reading of standard". Impact: decision `D1` changed from `arc-swap` to
  the standard library.
- Observation: stale references. `session/mod.rs` cites tests in
  `session/tests.rs`, but they are in `session/tests/concurrency.rs`.
  `session/tests/concurrency.rs` says the session is "defined in
  `session_impl.rs`", but it is defined in `session/mod.rs`. The
  `publish_refresh` comment in `refresh_impl.rs` cites the 11.2.1 plan's
  tolerance. Impact: fixed in `EP-M1` and `EP-M2`, because those comments
  describe code being changed.
- Observation: a rebuild-stage refresh failure leaves core distances
  recomputed and dirty bits cleared. Labels, version, pending edges and
  backbone stay unchanged. Evidence: `refresh_impl.rs`,
  `recompute_and_rebuild`. Impact: none for publication. The users' guide says
  that core distances are not part of the snapshot.
- Observation: `FailableSource` always serves three values, and a refresh with
  no dirty core distances never queries the source. Evidence:
  `chutoro-core/tests/support/failable_source.rs` (`new`);
  `session/core_distance.rs` returns early when nothing is dirty. Impact: a
  "failing refresh" test must append a point before enabling failure, as
  `refresh_errors.rs::failed_refresh_preserves_snapshot_and_pending` does.
- Observation: `last_refresh_len` is written by `publish_refresh` and never
  read, and it always equals the published length. Impact: out of scope here.
  11.2.3 should derive its count trigger from the snapshot length and may
  remove the field then (`D9`).
- Observation: the `/tmp` gate logs named for this branch have mixed
  provenance. `markdownlint-chutoro-11-2-2-clustering-session-labels.out` dates
  from the 2026-11-28 plan authoring and reports stale findings; the 2026-12-03
  run is clean. Impact: check a gate log's modification time before treating
  its verdict as current, and overwrite with `tee` on every re-run.
- Observation: the approved plan's `Barrier` rendezvous needs a
  generation-counting abort protocol to avoid deadlocking when the writer fails
  or panics. Impact: the delivered stress test uses per-reader acknowledgement
  channels with deadlines instead (`D15`); the deterministic observed-version
  set and the drop-guard requirement are preserved.
- Observation: including the shared `FailableSource` fixture in the new
  behavioural binary leaves `FailureMode::NonFinite`,
  `FailureMode::PairDataSource`, `FailableSource::new` and
  `FailableSource::recover` unconstructed there, and `-D warnings` turns the
  resulting `dead_code` into a build error. Impact: the suite defines a small
  local `SnapshotSource` in `tests/session_snapshot_bdd/source.rs`, following
  the append suite's local-source precedent (`D16`).
- Observation: one trybuild `compile_fail` file cannot pin both the private
  publisher and the private snapshot fields. An unresolved import suppresses
  type checking, so only `E0432` is emitted. Impact: the privacy contract is
  two fixtures, one per error (`D17`).
- Observation: `std::sync::mpsc::Receiver` is `Send` but not `Sync`, so the
  `thread::scope` example that borrows one fails the spawned closure's `Send`
  bound. Impact: the published `snapshot_reader` example moves the receiver
  (and the reader) into the spawned closure.
- Observation: Clippy's `self_named_module_files` requires
  `snapshot_reader_model/mod.rs` once that test module owns a child module.
  Impact: the model suite is a directory module, and the coverage split keeps
  both files under 400 lines.
- Observation: the shared host's compile-admission queue reached roughly 300
  waiting compiler requests during the EP-M1 gates, held at a capacity of 4 by
  other agents' concurrent builds. Impact: the `warm-compile-contracts-default`
  nextest setup script cannot fit its 600 s allowance in that state even when
  its build is warm, because each trybuild snippet compile queues. The test
  bodies themselves finish normally; the infrastructure-adjusted suite passed
  1,851 of 1,851. A verbatim `make test` should be re-attempted if the queue
  clears before delivery, and CI's quieter runners are expected to fit the
  budget.

## Decision log

- D1. Decision: publish through
  `std::sync::RwLock<Arc<ClusteringSnapshot>>` shared between the session's
  publisher and its readers. Each critical section is one pointer replacement
  (writer) or one `Arc` clone (reader), and the old snapshot is dropped after
  the lock is released. Maintainer decision (2026-11-30): "without blocking the
  writer" permits synchronization around a single `Arc` clone; a lock-free
  publication path is not required. The guarantee callers receive is therefore
  exact:
  - The writer never waits for a refresh, for reader code, or for a held
    snapshot.
  - The writer can wait only for readers that are inside their critical
    section, between taking the read guard and finishing one `Arc::clone`.
  - A reader can wait only for the writer's pointer replacement.
  - Each wait is short while the holder stays inside its short critical
    section. No strict bound holds: it depends on the platform scheduler and
    lock fairness. The standard `RwLock` guarantees no priority policy, so
    readers can overtake a waiting writer and this design does not prevent
    writer starvation.
  - Poisoning, which happens when a thread panics while holding the lock, is
    unreachable: neither critical section can panic (`Arc::clone` aborts on
    overflow and does not unwind). Lock results are still handled with
    `PoisonError::into_inner`, never `expect`.
  Rejected:
  - `arc-swap` (lock-free). 1.9.2 has the memory-safety bugs recorded in
    `Surprises & discoveries`, even 1.9.5 brings about 70 `unsafe` sites and
    the `rustversion` dependency into the production graph, and no contention
    measurement shows the lock is a bottleneck. ADR-0017 records `arc-swap`
    1.9.5 or later as a measured future option behind the same private type.
  - A home-grown `AtomicPtr` scheme: needs `unsafe` and its own memory
    reclamation proof.
  - Splitting the session at construction into writer and reader: a breaking
    change that gains nothing over `snapshot_reader(&self)`.
  - `std::sync::mpsc`: queue semantics with a single consumer, not "latest
    value".
  - `tokio::sync::watch`: brings tokio into the core crate.
  - `left-right`: makes the writer wait for readers.
  - A seqlock: needs `Copy` data or `unsafe`.
  - Documenting `Arc<RwLock<ClusteringSession>>`: does not meet the roadmap
    item.
  ADR-0010's "no new production dependency" driver was scoped to 11.2.1, so it
  was not the reason for this choice. Date/Author: 2026-11-28, revised after
  design review (original draft chose `arc-swap`).
- D2. Decision: the published value is the `ClusteringSnapshot` of design
  §13.1, introduced here with its first two fields, `version: u64` and
  `labels: Arc<Vec<usize>>`, all fields private. It derives `Clone` and
  `PartialEq`, not `Eq`, and has a handwritten `Debug` that prints the version
  and the label count rather than every label. Rationale: one name for the
  published read model avoids a guaranteed rename in 12.1.1. Private fields
  make 12.1.1's additions non-breaking. Avoiding `Eq` keeps a later `f32` field
  possible. A compact `Debug` keeps `tracing` fields small. Rejected: a separate
  `LabelSnapshot` that 12.1.1 would supersede, which means two public types
  and a churned name. Date/Author: 2026-11-28, design review.
- D3. Decision: versions stay `u64`. The `SnapshotVersion` newtype from §13.1
  is deferred to 12.1.1. Rationale: `snapshot_version() -> u64` is existing
  public API, 11.2.4 subtracts versions, and 12.1.1 owns the snapshot's type
  vocabulary, including `ClusterLabel`. Introducing half of that vocabulary
  here would pre-empt its design. Date/Author: 2026-11-28, design review.
- D4. Decision: split capabilities between two types.
  - `SnapshotPublisher` is private to the session module, does not implement
    `Clone`, and is owned by the session. It holds a writer-local
    `latest: Arc<ClusteringSnapshot>` and the shared cell, and its only
    mutating method is `publish_next(&mut self, labels)`.
  - `SnapshotReader` is public and can only read.
  Rationale: `&mut self` turns "exactly one writer" (`L-SINGLE-WRITER`) into a
  compiler-checked property rather than a comment. The writer-local copy means
  the session's own reads never touch the lock, and `publish_next` never has to
  load before it stores. Date/Author: 2026-11-28, design review (the draft used
  `&self`).
- D5. Decision: `SnapshotReader` exposes `snapshot() -> Arc<ClusteringSnapshot>`
  and `snapshot_version() -> u64`, and has no `labels()`. Rationale: separate
  `labels()` and `snapshot_version()` calls on a reader would bring back the
  torn read this item removes. `snapshot_version()` is kept as a documented
  cheap "has anything changed?" check. Returning `Arc<ClusteringSnapshot>`
  keeps the copy O(1) as §13.1's fields arrive. The session's own `labels()` and
  `snapshot_version()` stay, because `&self` already excludes a concurrent
  refresh. Date/Author: 2026-11-28, design review.
- D6. Decision: `ClusteringSession::labels`, `snapshot_version` and `snapshot`
  read the publisher's writer-local `latest`. The fields
  `labels: Arc<Vec<usize>>` and `snapshot_version: u64` are removed. Rationale:
  there is one source of truth, so `session.labels()` and
  `reader.snapshot().labels()` return the same allocation
  (`INV-SAME-PUBLICATION`). Date/Author: 2026-11-28, planning.
- D7. Decision: a reader outliving its session keeps returning the final
  published snapshot, and there is no "session closed" signal. Rationale: the
  snapshot is still a valid, immutable result, and a liveness signal would add
  API with no current consumer. ADR-0017 records that a leaked reader keeps the
  final snapshot's memory alive, about `8n` bytes for `n` labels on 64-bit
  targets. Date/Author: 2026-11-28, planning.
- D8. Decision: keep the published example single-threaded and put the
  threaded demonstration in the `snapshot_reader` Rustdoc using
  `std::thread::scope`. Rationale: `chutoro-core/build.rs` extracts exactly one
  example identifier (`EXAMPLE_ID = "session-refresh"`). Its generated `run()`
  returns `Result<(), ChutoroError>`, which cannot carry a thread-join error
  without `expect`. A racy "either version 0 or 1" assertion would also teach
  the wrong pattern. Date/Author: 2026-11-28, design review.
- D9. Decision: leave `last_refresh_len` untouched.
  Rationale: removing it is unrelated to reader publication. 11.2.3 owns the
  count trigger that would replace it. Date/Author: 2026-11-28, design review.
- D10. Decision: no Verus proof, Kani harness or `loom` model.
  Rationale: see `Formal verification decision`. Date/Author: 2026-11-28,
  planning, wording revised after design review; accepted by the maintainer on
  2026-11-30.
- D11. Decision: `insta` is not used for label data. The two handwritten
  `Debug` outputs are new formatted output, so each is pinned with an exact
  `assert_eq!` on `format!("{:?}", …)` instead. Rationale: each output is one
  short line, and an exact assertion is clearer than a snapshot file.
  Date/Author: 2026-11-28, design review.
- D12. Decision: `ClusteringSession::snapshot_version` stops being a
  `const fn`, because it now reads through the published `Arc`. Rationale: the
  crate is pre-1.0 and unreleased, and nothing calls the method in a `const`
  context. `docs/v0-1-0-migration-guide.md` records the change. Date/Author:
  2026-11-28, planning; accepted by the maintainer on 2026-11-30.
- D13. Decision: declare the new behavioural suite in
  `chutoro-core/Cargo.toml` as `[[test]] name = "session_snapshot_bdd"` with
  `required-features = ["cpu"]`. Rationale: `main` at `1950f5b` added the
  developers' guide convention "Test targets that need a crate feature": a test
  target that imports a feature-gated export declares the requirement, so that a
  `--no-default-features` build skips the target instead of failing to resolve
  its imports. The new suite imports the `cpu`-gated session types. Rejected: a
  crate-level `#![cfg(feature = "cpu")]`. The older
  `users_guide_session_refresh.rs` uses that pattern, but the guide now
  prescribes the manifest block. The existing `session_append_bdd.rs` has
  neither guard; that pre-existing gap is out of scope here and is left for a
  separate change. Date/Author: 2026-11-30, reconciliation with `main`.
- D14. Decision: split the new code across three files instead of putting
  every new item in `session/snapshot.rs`: `snapshot.rs` owns
  `ClusteringSnapshot`, `next_snapshot_version` and `SnapshotPublisher`;
  `snapshot_reader.rs` owns the public `SnapshotReader`; and `snapshot_impl.rs`
  owns the session's `snapshot` and `snapshot_reader` methods with their
  examples. Rationale: the public Rustdoc examples required by `AGENTS.md` take
  `snapshot.rs` past the 400-line cap, and `session/mod.rs` is already close to
  it. The capability split of `D4` is unchanged; only the file boundaries moved.
  `docs/repository-layout.md` records both new files in `EP-M3`. Date/Author:
  2026-12-03, implementation.
- D15. Decision: the concurrency stress test rendezvouses with one
  acknowledgement channel per reader and `recv_timeout` deadlines, instead of
  the single `Barrier` the Verification plan sketched. The writer cannot
  publish version `i + 1` until every reader acknowledges version `i`, so each
  reader still observes exactly `{0, 1, 2, 3, 4}`. Rationale: a `Barrier`
  cannot be released on the writer's panic or error path without a
  generation-counting protocol that can itself deadlock; channel send failure
  or a `done` flag makes a reader exit promptly, and every writer wait has a
  deadline. A writer drop guard sets `done` on panic, and a normal writer error
  sets it explicitly before joining readers. The rest of the plan's risk
  mitigation is unchanged: small thread counts, collected results asserted on
  the main thread, and no retries. Date/Author: 2026-12-03, implementation.
- D16. Decision: the behavioural suite defines a minimal local
  `SnapshotSource` in `tests/session_snapshot_bdd/source.rs` instead of
  including the shared `FailableSource` fixture, and its steps live in
  `tests/session_snapshot_bdd/steps.rs`. Rationale: a one-scenario binary that
  includes the shared fixture leaves two failure-mode variants and two methods
  unconstructed, and `-D warnings` makes that `dead_code` a build error; the
  append suite already defines its own local source. The step split keeps every
  test file under the 400-line cap. Rejected: `#[allow(dead_code)]` (the
  workspace denies blanket allows) and artificial fixture tests that construct
  unused variants only to silence the lint. Date/Author: 2026-12-03,
  implementation.
- D17. Decision: the publisher-privacy contract and the snapshot-field-privacy
  contract are two trybuild `compile_fail` fixtures. Rationale: in one file an
  unresolved `SnapshotPublisher` import suppresses type checking, so the
  private-field error is never emitted and the stderr file pins only part of
  the contract. Two fixtures pin `E0432` and `E0451` independently.
  Date/Author: 2026-12-03, implementation.
- D18. Decision: add a `#[cfg(test)]`-only `RefreshPause` rendezvous to the
  refresh path and use it in
  `reader_loads_complete_while_a_refresh_is_paused_mid_computation`. Rationale:
  CodeRabbit's pre-merge Testing (Overall) check correctly observed that the
  progress test cannot fail while the public API never hands out a guard. The
  hook holds the writer inside the computation, after the core-distance
  recompute and before the rebuild, and each reader call runs on its own worker
  thread with a bounded deadline. The reader-side claim is therefore directly
  falsifiable: both calls must complete against the previous publication, and
  the next version must become visible after release. A follow-up round also
  replaced the deleted concurrent version check with
  `concurrent_versions_match_the_last_publication`, covering
  `SnapshotReader::snapshot_version()` and the session accessor after an append
  without a refresh.
  - Negative control for the pause hook (2026-12-03): a temporary test-only
    write guard on the publication cell, held across the computation and
    released before publication, made the pause test fail cleanly in 10
    seconds with `left: Err(Timeout), right: Ok((1, 2))`; the mutant was then
    removed and no test-only accessor remains. The hook is test-only,
    one-shot, and holds no lock.
  Rejected: a public pause API (outside the approved interface) and relying on
  the structural argument alone against the repository's pre-merge policy.
  Date/Author: 2026-12-03, review response.
- D19. Decision: renumber this item's ADR after duplicate-number collisions
  with `main`. `main` added ADR-0012 (upper-layer isolation policy) at
  `afbc1a11`, so the rebased record moved 0012→0013 on 2026-12-03; `main` then
  added ADR-0013 (CodeScene coverage gate boundary) at `a9efe097`, so the
  record moved 0013→0014 on 2026-12-06; `main` then added ADR-0014 (trusted
  workspace publishing), ADR-0015 (CLI configuration layering) and ADR-0016 (CI
  runner-placement telemetry) at `a4d98676`, so the record moved 0014→0017 on
  2026-12-07. Rationale: the rebased history places `main`'s records first, so
  the documentation style guide's duplicate-number rule assigns those numbers to
  `main` and requires this branch's later record to take the next free number,
  with all "Renumbered from …" lines under its title and every inbound link
  updated. The alternative, renaming the already-published `main` records,
  would rewrite published history for an unmerged feature. Date/Author:
  2026-12-03, 2026-12-06, 2026-12-07, rebase.
- D20. Decision: make the coverage classifier mirror the runtime `HoldSnapshot`
  no-op when no reader exists, and record a run result for each of the four
  model negative controls. Rationale: an ExecPlan completeness assessment
  showed that `[HoldSnapshot(0), Refresh]` could satisfy the
  held-across-refresh coverage class without holding a snapshot, weakening the
  suite's non-vacuity claim. The classifier now requires a selected reader and
  has positive and negative unit tests; the recorded controls show each named
  mutant is rejected by `reader_tracks_publications`. Date/Author: 2026-12-03,
  assessment response.
- D21. Decision: accept the tolerance overage. On 2026-12-03 the user
  explicitly authorized the agent to decide the tolerance overage for PR #482.
  The delivered size at the final head is 41 non-ExecPlan files and +2,814 net
  code lines against the plan's 28-file and +1,300-line limits, with
  documentation at +393 and configuration at the approved `[[test]]` block
  (recomputed against `f8b48922` on 2026-12-10). Rationale: the public
  interface is exactly the authorized set, every quality gate passes, and the
  growth is structural—400-line-cap splits, mandatory Rustdoc examples and
  required test volume. Date/Author: 2026-12-03, user authorization.
- D22. Decision: add poison-recovery coverage, report recovery through the
  standard warning, and make the session examples executable.
  `poisoned_publication_lock_recovers_for_readers_and_writer` poisons the
  publication cell and requires both reader accessors and the next publication
  to recover; changing the publication or reader recoveries to `expect` makes
  it fail. Every recovery emits the developers' guide's
  `chutoro::poison_recovery` WARN with the `session.snapshot_publication`
  resource, and the test captures the target, level and resource and requires
  an unpoisoned access to stay silent. The `ClusteringSnapshot`,
  `SnapshotReader` and session accessor examples changed from `rust,no_run` to
  `rust`, so their assertions run in the doctest gate. Date/Author: 2026-12-03,
  2026-12-10, review response.

## Outcomes & retrospective

- `EP-M1` (2026-12-03, commit `fe9f7303`): the session publishes through a
  private `SnapshotPublisher` with no observable change. The version arithmetic
  table test and the adapted saturation test pass; all 88 pre-existing session
  tests stayed green.
- `EP-M2` (2026-12-03, commit `ec5ea80b`): the public reader surface and its
  unit, progress, concurrency, model, behavioural and compile-contract tests
  pass. Two files needed splitting to hold the 400-line cap: the model
  classifier moved under `snapshot_reader_model/`, and the behavioural suite's
  steps and source became child modules. The privacy contract became two
  trybuild fixtures because one file cannot emit both errors.
- `EP-M3` (2026-12-03): the published example, ADR-0017, the ADR-0010
  amendment, the design sections, both guides, migration notes, repository
  layout, contents and roadmap match the shipped code.
- Retrospective: the approved architecture held without change. The practical
  lessons are that including a broad shared test fixture in a narrow binary
  trips `dead_code` under `-D warnings`, that Clippy's
  `self_named_module_files` forces `mod.rs` once a test module gains a child,
  that a trybuild `compile_fail` file emits only the first resolution failure,
  and that the shared host's compile queue makes the nextest setup-script
  budgets, not the test bodies, the binding constraint on a local `make test`.
- Budget outcome: 41 non-ExecPlan files and +2,814 net code lines against
  the required base `f8b48922`, over the plan's 28-file and +1,300-line limits
  (earlier measurements were 41 files, +2,657 code lines and +389 documentation
  lines against `f8b48922` before the poison-recovery repair, 39 files, +2,643
  code lines and +350 documentation lines against `f8b48922` before the guide
  example became executable, 39 files, +2,643 code lines and +348 documentation
  lines against `a4d98676`, 39 files, +2,643 code lines and +360 documentation
  lines against `a9efe097`, 38 files and +2,572 lines at `841ab4a9` against
  `afbc1a11`, 39 files and +2,642 lines at `dde95bac` against `afbc1a11`, and
  37 files and +2,314 lines against `20777aab`). The interface stayed within
  the authorized set; the growth is the file splits, required Rustdoc examples
  and test volume recorded in the escalation record. Future plans for similarly
  test-heavy items should budget code lines per required example and per
  400-line split.

## Context and orientation

Inspected base revision: `028c976` (`main`, "Cancel superseded pull-request
runs in every PR workflow (#481)"). Re-checked on 2026-11-30 against `main` at
`1950f5b`. Nothing changed under `chutoro-core/src/session/`, in
`chutoro-core/src/lib.rs`, in the compile contracts, or in the ADR list.
`chutoro-core/Cargo.toml` gained a `[[test]]` block with
`required-features = ["cpu"]` for `mst_edge_preparation_bdd`, and the
developers' guide gained the matching convention "Test targets that need a
crate feature" (`D13`). To relocate symbols, run
`rg -n 'fn labels|fn snapshot_version|fn publish_refresh' chutoro-core/src/session`.

The session module lives in `chutoro-core/src/session/` and is compiled only
with the `cpu` feature, which is on by default. `chutoro-core/src/lib.rs`
declares `#[cfg(feature = "cpu")] mod session;` and re-exports
`ClusteringSession`, `SessionConfig` and `SessionRefreshPolicy`.

- `session/mod.rs` (284 lines) defines
  `ClusteringSession<D: DataSource + Send + Sync>`, which derives `Debug`,
  together with its private fields and its read accessors:
  - `config`;
  - `point_count`;
  - `snapshot_version`, a `const fn` returning the `snapshot_version: u64`
    field;
  - `labels`, which returns `Arc::clone(&self.labels)`;
  - `core_distance`.

  It also holds a compile-time `Send + Sync` assertion for the session.
- `session/session_impl.rs` (286 lines) constructs the session and implements
  `append`. Its `new_with_index_result` sets `labels: Arc::new(Vec::new())` and
  `snapshot_version: 0`.
- `session/refresh_impl.rs` (208 lines) implements `refresh`. It calls
  `recompute_and_rebuild`, and only on `Ok` calls `publish_refresh`. That
  method cannot fail. It sets `self.labels = Arc::new(outcome.labels)`,
  replaces the backbone, clears `pending_edges`, records `last_refresh_len`,
  and sets `self.snapshot_version = self.snapshot_version.saturating_add(1)`. On
  `Err`, `refresh` logs a `warn!` and returns the error with nothing published.
- `session/refresh/mod.rs` is the pure rebuild, `rebuild_mst_labels`. Labels
  come from `extract_labels_from_mst` (`chutoro-core/src/hierarchy/mod.rs`):
  cluster ids `0..k`, noise as `k` when present, and all zeros when no cluster
  is selected. This plan treats label values as opaque.
- Tests live under `session/tests/`:
  - `common.rs` provides the `session_builder` and `make_session` fixtures.
  - `concurrency.rs` holds two `RwLock`-based reader tests.
  - `refresh.rs` includes
    `refresh_saturates_snapshot_version_at_the_representational_limit`, which
    writes `session.snapshot_version = u64::MAX` directly.
  - `refresh_errors.rs` has a `SnapshotState` capture helper and uses
    `FailableSource` from `chutoro-core/tests/support/failable_source.rs`.
    That source serves the three values `0.0, 1.0, 2.0` and has `fail()` and
    `recover()`.
  - `refresh_properties.rs` holds the existing refresh properties.
- Proptest conventions: `crate::test_utils::suite_proptest_config(cases)`
  (`chutoro-core/src/test_utils.rs`) sets per-suite case counts. A suite that
  checks coverage across its cases uses an explicit `TestRunner` with
  `fork: false` and collects results in a `RefCell`, as in
  `chutoro-core/src/hnsw/tests/property/edge_harvest_output/suite.rs`. An
  explicit runner writes no regression file unless `source_file` is set.
  ADR-0001 records the resulting warning.
- Behavioural tests use `rstest-bdd` 0.6.0, through the `rstest-bdd` and
  `rstest-bdd-macros` dev-dependencies of `chutoro-core`. The pattern is in
  `chutoro-core/tests/session_append_bdd.rs` (298 lines) with
  `chutoro-core/tests/features/session_append.feature`:
  - a `#[fixture] fn world` returning `StepResult<World, _>`;
  - `#[given]`, `#[when]` and `#[then]` step functions;
  - one `#[scenario(path = ..., name = ...)]` function per scenario.

  Steps are registered per test binary, so a new binary cannot call the append
  suite's steps; it reuses only their wording.
- The published example `chutoro-core/docs/session-refresh-example.md` is
  extracted by `chutoro-core/build.rs`, which supports a single `EXAMPLE_ID`.
  It is run by `chutoro-core/tests/users_guide_session_refresh.rs` and by the
  append BDD suite.
- `chutoro-compile-contracts/tests/session_api_surface.rs` runs `trybuild`
  cases:
  - `pass` cases, including `tests/trybuild/session_api_cpu_enabled.rs`;
  - `compile_fail` cases with `.stderr` files, for example
    `run_cpu_pipeline_is_private.rs`.

  It also builds `tests/fixtures/session_api_without_cpu` and asserts that the
  session types are unavailable without `cpu`.
- Dev-dependencies already present in `chutoro-core`:
  - `rstest` 0.28 and `rstest-bdd` 0.6;
  - `proptest` 1.8 (1.12 in the lockfile);
  - `googletest` 0.14.4, `pretty_assertions` 1.4.1 and `insta` 1.49.

  `loom` and `shuttle` are not present anywhere.
- `.config/nextest.toml` sets `slow-timeout = 60s` with `terminate-after = 1`.
- Proof tooling:
  - Verus proofs live in the top-level `verus/` directory and run with
    `make verus`, which uses the default list in the `Makefile`.
  - Kani harnesses run with `make kani`.
  - Neither covers session publication.
- Gates:
  - `make check-fmt`;
  - `make lint`, which runs interrogate, rustdoc, Clippy with `-D warnings`,
    and Whitaker;
  - `make test`, which runs nextest over all targets and features, then the
    doctests;
  - `make markdownlint` (with spelling) and `make nixie` for documentation.

Abstraction sweep, as the `AGENTS.md` abstraction policy requires: a
repository-wide search of `*.rs` files for `RwLock<Arc`, `Mutex<Arc`,
`AtomicPtr`, `ArcSwap` and `OnceLock<Arc` found no existing publication cell,
so the new publisher/reader pair duplicates nothing.

Budget survey:

- 11.1.2: 10 files / 450 lines, no increase.
- 11.1.3: 8 files / 350 lines, no increase. It had one approved
  dev-dependency.
- 11.1.4: 12 files / 600 lines, no increase.
- 11.2.1: 14 files / 1,000 lines. It finished at 43 files and +6,710
  insertions after one user-approved increase. Approved scope growth drove the
  increase: a pure pipeline, a Verus file and an example loader. Repository
  constraints added to it: `-D warnings` dead-code gating, a four-argument
  Clippy limit, and the 400-line cap.

Nothing in this item resembles 11.2.1's growth drivers, so the limits in
`Tolerances` sit between 11.1.4 and 11.2.1.

Terms used in this plan:

- _Single writer, multiple readers_: one thread changes the session while any
  number of threads read published results.
- _Critical section_: code that runs while a lock is held.
- _Linearizable_: every operation appears to take effect at one instant
  between its start and its end. A lock guarantees this for the operations it
  protects.
- _Lock-free_: some thread always makes progress even if others are paused.
- _Wait-free_: every thread finishes in a bounded number of its own steps.
- _Red-Green-Refactor_: first write a test that fails for the expected reason
  (red), then make the smallest change that passes it (green), then tidy the
  code with the test still passing (refactor).
- _Plateau_: a milestone's end state, which must be coherent and pass every
  gate.
- _Non-vacuity_: evidence that a test or proof could fail if the code were
  wrong.
- _Negative control_: a deliberate fault that a test must reject.
- _Trybuild compile contract_: a test that asserts a snippet compiles (`pass`)
  or fails to compile with a given error (`compile_fail`).
- _Y-statement_: the one-sentence ADR summary "In the context of …, facing …,
  we decided for …, to achieve …, accepting …".

Relevant documentation and skills for the implementer:

- `docs/chutoro-design.md`:
  - §12.2 and §12.3 (session lifecycle and the "Reading" phase);
  - §12.5 (the "Early `labels()` accessor" paragraph);
  - §12.6 (concurrency model);
  - §12.7 (differential and state-machine testing);
  - §13.1 (`ClusteringSnapshot`).
- `docs/adrs/adr-0010-incremental-refresh-domain-boundary.md` explains why
  `labels()` landed early and why publication is one commit block.
- `docs/property-testing-design.md` covers property-test conventions and CI
  routing.
- `docs/rust-testing-with-rstest-fixtures.md` covers fixtures and
  parameterized cases.
- `docs/rust-doctest-dry-guide.md` covers doctest style and hidden setup lines.
- `docs/complexity-antipatterns-and-refactoring-strategies.md`: keep helpers
  small, and avoid "bumpy road" functions that Whitaker and CodeScene flag.
- `docs/developers-guide.md`: the "Session public APIs", "Assertion crates"
  and "Choosing a verification tool" sections.
- `docs/documentation-style-guide.md`: the ADR section (required headings,
  template and amendment banner).
- Skills:
  - `rust-router`, then `rust-async-and-concurrency` for shared state and
    `Send`/`Sync`;
  - `rust-types-and-apis` for the shape of the public types;
  - `rust-unit-testing` for rstest, googletest and pretty_assertions;
  - `proptest`;
  - `rust-verification` for method selection;
  - `arch-decision-records` for ADR-0017;
  - `codegraph-mcp` for navigation.

## Conformance basis

Upstream artefacts at revision `028c976`:

- `docs/roadmap.md` item 11.2.2 (`RM-11.2.2`): "Implement
  `ClusteringSession::labels` returning the latest `Arc<Vec<usize>>` label
  snapshot without blocking the writer. Requires 11.2.1."
- `docs/chutoro-design.md`:
  - §12.2, `DES-12.2-SWMR`: "Single writer, concurrent readers", with an
    immutable label snapshot.
  - §12.3 phase 4, `DES-12.3-READ`: readers get an `Arc<Vec<usize>>` that does
    not block the writer.
  - §12.6, `DES-12.6-NONBLOCK`: readers never block the writer and vice versa.
  - §12.6, `DES-12.6-SWAP`: a new snapshot is published atomically by swapping
    the `Arc`.
  - §13.1, `DES-13.1-SNAPSHOT`: `ClusteringSnapshot` is the immutable,
    versioned read model.
- ADR-0010 (accepted 2026-11-23) fixes the `labels()` signature and makes
  publication all-or-nothing (`ADR10-ATOMIC-PUBLISH`).
- Roadmap item 11.2.1 acceptance (`RM-11.2.1-ACC`): `labels().len()` equals the
  total point count after refresh, and the version increments by exactly one
  per refresh.
- Downstream consumers of this item:
  - 11.2.3, 11.2.4 and 11.3.1 add new publication triggers;
  - 11.4.4 and 11.4.5 test the snapshot;
  - 11.5.1 and 11.5.2 document it and expose it in the CLI;
  - 12.1.1 extends `ClusteringSnapshot`;
  - 12.2.3 restores a session at a non-zero version;
  - 14.3.1 compacts the session.
- No Terms of Reference document exists for this work.

`DES-12.6-NONBLOCK` is refined, not followed literally (decision `D1`). The
refined statement is that readers never wait for a refresh, and the writer
never waits for reader code or held snapshots. The two synchronize only around
a single `Arc` clone or pointer replacement. The maintainer accepted this
interpretation of the roadmap's "without blocking the writer" on 2026-11-30.
Design §12.6, ADR-0010 (by amendment banner), ADR-0017 and the roadmap entry
are updated to state it.

Requirements derived here:

- `REQ-LATEST`: any reader can obtain the most recently published snapshot.
- `REQ-NONBLOCK`: no reader waits for a refresh, and the writer never waits
  for reader code or for held snapshots. Synchronization is limited to O(1)
  critical sections around a single `Arc` clone or pointer replacement, as the
  maintainer ruled on 2026-11-30.
- `REQ-PAIR`: a reader obtains version and labels as one consistent value.
- `REQ-SIGNATURE`: `labels(&self) -> Arc<Vec<usize>>` is unchanged.
- `REQ-PRESERVE`: the length, per-refresh increment, saturation and
  all-or-nothing publication rules from 11.2.1 still hold.
- `REQ-EXTENSIBLE`: 12.1.1 can add §13.1's fields without breaking this
  item's API.

Gaps at the base revision:

- `GAP-CROSS-THREAD`: cross-thread readers must lock the whole session.
- `GAP-TORN-PAIR`: labels and version are separate fields.
- `GAP-UNTESTED`: no test reads labels while a refresh runs.

Trace links:

```plaintext
RM-11.2.2 -> DES-12.6-NONBLOCK -> REQ-NONBLOCK -> D1 -> EP-M2
  -> session::tests::snapshot_reader::progress::writer_publishes_while_a_reader_holds_a_snapshot
RM-11.2.2 -> DES-12.6-NONBLOCK -> REQ-NONBLOCK -> D18 -> EP-M2
  -> session::tests::snapshot_reader::progress::reader_loads_complete_while_a_refresh_is_paused_mid_computation
RM-11.2.2 -> DES-12.6-SWAP -> REQ-LATEST -> EP-M2
  -> session::tests::snapshot_reader_model::reader_tracks_publications
DES-12.2-SWMR -> REQ-PAIR -> D2, D5 -> EP-M2
  -> session::tests::snapshot_reader::concurrent_readers_see_paired_monotone_snapshots
ADR10-ATOMIC-PUBLISH -> REQ-PRESERVE -> EP-M2
  -> session::tests::refresh_errors::failed_refresh_leaves_reader_snapshot_unchanged
RM-11.2.1-ACC -> REQ-PRESERVE -> EP-M1 -> session::snapshot::tests::next_snapshot_version_cases
  ; EP-M1 -> refresh_saturates_snapshot_version_at_the_representational_limit
REQ-SIGNATURE, D4 -> EP-M2 -> trybuild session_snapshot_reader.rs and snapshot_publisher_is_private.rs
DES-13.1-SNAPSHOT -> REQ-EXTENSIBLE -> D2, D3 -> EP-M2 (private fields, no Eq) -> EP-M3 roadmap 12.1.1 wording
DES-12.3-READ -> EP-M2 -> tests/session_snapshot_bdd.rs ; EP-M3 -> tests/users_guide_session_refresh.rs
```

## Verification plan

The verification is designed before the implementation. The abstract model
below fixes what must be true. The implementation structure was then chosen so
that each obligation reduces to a small local argument or to a documented
standard-library axiom. That structure is one immutable snapshot value, one
private publisher with an `&mut self` publish, one public reader, and one
`RwLock` whose critical sections touch only a pointer.

### Abstract model

A snapshot is a pair `s = (v, L)` of a version `v ∈ u64` and a label vector
`L`. The session has a point count `n` and a publication history
`H = [h₀, h₁, …, h_k]`. The initial snapshot `h₀` is `(0, [])` for every
session constructed today. Later constructors may choose another initial
snapshot (see `L-SAT`). A shared publication cell `C` always holds the last
element of `H`. The writer also keeps a local copy `W` that is always equal to
`C`.

Transitions, all performed by the single writer:

- `append(ids)`: may change `n`; `H`, `C` and `W` are unchanged.
- `refresh()` succeeding with labels `L′`, where `|L′| = n`: append
  `h_{k+1} = (sat_inc(h_k.v), L′)` to `H`, then set `C := h_{k+1}` and
  `W := h_{k+1}`. Here `sat_inc(v) = v + 1` if `v < u64::MAX`, and `u64::MAX`
  otherwise.
- `refresh()` failing: `H`, `C` and `W` are unchanged.

Reader operations, on any thread at any time:

- `load()`: returns the value of `C` at one instant during the call.

There are no preconditions at the API level. `snapshot_reader()`, `snapshot()`
and `load()` are total and cannot fail, and readers supply no input, so
malformed input is impossible.

### Invariants and lemmas

- `INV-PAIR` (`REQ-PAIR`): every `Arc<ClusteringSnapshot>` returned by
  `SnapshotReader::snapshot` or `ClusteringSession::snapshot` is some
  `h_i ∈ H`. Its version and labels always come from the same publication.
- `INV-LATEST` (`REQ-LATEST`): if the writer's publication of `h_k` happens
  before a `load()` begins, that `load()` returns `h_j` with `j ≥ k`. With no
  concurrent writer it returns exactly `h_k`.
- `INV-MONO` (`REQ-LATEST`): if one thread makes two `load()` calls in order,
  they return `h_i` and then `h_j` with `i ≤ j`, so the versions it observes
  never decrease.
- `INV-IMMUTABLE`: once returned, a snapshot's version and labels never change.
- `INV-ATOMIC-PUBLISH` (`REQ-PRESERVE`): a failed refresh leaves `C` and `W`
  unchanged.
- `INV-LEN` (`REQ-PRESERVE`): `|h_i.L|` equals the point count at the moment
  `h_i` was published. This is 11.2.1's obligation, preserved.
- `INV-SAME-PUBLICATION`: when no publication happens between them,
  `session.labels()` and `reader.snapshot().labels()` return the same allocation
  (`Arc::ptr_eq`).
- `INV-NONBLOCK` (`REQ-NONBLOCK`):
  - The writer holds the lock only to replace one pointer, and readers hold it
    only to clone one `Arc`. The writer waits while any reader holds the read
    guard, and lock fairness lets later readers acquire it first, so a stream
    of new readers can delay a waiting writer. That is the synchronization the
    maintainer accepted; it is bounded only while holders stay in their short
    critical section.
  - No lock is held during refresh computation, during reader code, or while
    an old snapshot is freed.
  - Holding any number of snapshots never delays publication.
- `L-SAT` (version arithmetic): `sat_inc(v) ≥ v`, with equality only at
  `u64::MAX`. Versions in `H` are therefore non-decreasing from any initial
  snapshot. From `h₀ = (0, [])` this gives `h_i.v = min(i, u64::MAX)`.
- `L-SINGLE-WRITER`: only `SnapshotPublisher::publish_next(&mut self, …)` can
  write `C`. The publisher is private to `session`, does not implement `Clone`,
  and is owned by one session. Every call to `publish_next` therefore needs
  `&mut ClusteringSession`, so publications are totally ordered by the writer's
  program order, and `H` is well defined.
- `L-MONO-COMPOSE`: `INV-MONO` follows from three facts:
  - `L-SINGLE-WRITER`: publications form one sequence;
  - `AXIOM-RWLOCK`: each load reads one element of that sequence, in an order
    consistent with real time;
  - `L-SAT`: the versions in that sequence never decrease.

### Axioms (trusted, not verified here)

- `AXIOM-RWLOCK`: `std::sync::RwLock` gives mutual exclusion between a writer
  and readers. Releasing a guard happens-before any later acquisition of the
  lock, so operations under the lock are linearizable. On Linux the policy is
  not guaranteed. Source: the standard library documentation for `RwLock` and
  its futex implementation. Boundary: the shared cell in `session/snapshot.rs`.
- `AXIOM-ARC`: `std::sync::Arc<T>` gives shared, unchangeable access. Without
  interior mutability in `T`, the pointee cannot change while it is shared.
  `Arc::clone` cannot unwind. Boundary: `ClusteringSnapshot` has no `Cell`,
  `RefCell`, atomic or `Mutex` field, and no code calls `Arc::get_mut` or
  `Arc::make_mut` on published data.
- `AXIOM-OWNERSHIP`: Rust's `&mut self` exclusivity and module privacy. The
  compiler enforces `L-SINGLE-WRITER` once `publish_next` takes `&mut self` and
  the publisher type is private and not `Clone`.

### Methods per obligation

- Obligation: `L-SAT`.
  Method: a parameterized `rstest` table over the pure helper
  `next_snapshot_version(u64) -> u64`. Rationale: the function is one
  saturating addition. A table covers both regimes and the boundary. A
  `proptest` over `any::<u64>()` would almost never reach `u64::MAX` and would
  only restate `saturating_add`, so none is used. Domain: the rows `0 → 1`,
  `1 → 2`, `41 → 42`, `u64::MAX - 1 → u64::MAX`, and `u64::MAX → u64::MAX`.
  Artefact: `next_snapshot_version_cases` in the `#[cfg(test)]` module of
  `chutoro-core/src/session/snapshot.rs`. Evidence: fails to compile before
  `EP-M1` and passes afterwards. Non-vacuity: the rows include both the
  increment and the saturated case. The mutant `v.wrapping_add(1)` fails the
  `u64::MAX` row, and returning `v` unchanged fails the `0` row.
- Obligation: `REQ-PRESERVE` across the rewire (saturation).
  Method: the existing named test
  `refresh_saturates_snapshot_version_at_the_representational_limit`, adapted.
  It seeds the publisher at `u64::MAX` through the test-only `seed_for_test`
  and refreshes. In `EP-M2` it also asserts that a reader created _before_
  seeding observes `u64::MAX` and four labels. Saturation stays out of the
  behavioural suite, because reaching it needs private seeding.
- Obligation: `INV-LATEST`, `INV-MONO` (sequential form), `INV-PAIR`,
  `INV-SAME-PUBLICATION`, `INV-IMMUTABLE`, `INV-LEN`, `INV-ATOMIC-PUBLISH`.
  Method: a model-based `proptest` over sequences of operations on a real
  session. Rationale: these are properties of histories in which writer and
  reader operations interleave. Generated sequences reach orderings that named
  tests would not, for example:
  - a reader cloned between refreshes;
  - a refresh with no new points;
  - a failed refresh between successful ones;
  - many readers;
  - snapshots held across several refreshes.
  Domain: sequences of 1–24 operations over a ten-point `FailableSource` with
  `min_cluster_size` in `1..=3`. The operations are:
  - `AppendNext(k ∈ 0..=3)`: appends the next contiguous indices, capped at
    the source length.
  - `Refresh`.
  - `FailingRefresh`: calls `fail()`, then `refresh()`, then `recover()`, so no
    append ever runs while the source is failing.
  - `NewReader`.
  - `CloneReader(r)`.
  - `Load(r)`.
  - `HoldSnapshot(r)`.
  - `SessionRead`.

  Reader indices resolve as `r % readers.len()`, and an operation is a no-op
  when no reader exists. That keeps the generator total (no `prop_assume`) and
  keeps sequences valid when shrinking removes a `NewReader`. Oracle, which is
  independent of the implementation:
  - The model holds `n` (points appended), `k` (successful refreshes) and the
    published length.
  - It also holds a `Vec<usize>` copy of every snapshot taken by
    `HoldSnapshot`.
  - `FailingRefresh` accepts either outcome. On `Ok` the model advances `k`
    and the published length. On `Err` the next load must be the same
    allocation as before (`Arc::ptr_eq`). This keeps the oracle free of
    dirty-tracking details.
  Assertions:
  - Each `Load` returns version `k` and the model's published length.
  - Every held snapshot still equals its copy after every later operation.
  - `SessionRead` checks that `session.snapshot()` is `ptr_eq` to a fresh
    reader load, and that `session.labels()` is `ptr_eq` to that load's
    `labels()`.
  - `snapshot_version()` agrees on both sides.
  Artefact: `reader_tracks_publications` in
  `chutoro-core/src/session/tests/snapshot_reader_model/mod.rs`. It needs a
  `FailableSource::with_values(Vec<f32>, FailureMode)` constructor in
  `chutoro-core/tests/support/failable_source.rs`. Evidence: fails to compile
  before `EP-M2`, and passes afterwards at `suite_proptest_config(64)`.
  Non-vacuity:
  - The suite runs an explicit `TestRunner` built from
    `suite_proptest_config(64)` with `fork: false` and
    `source_file: Some(file!())`.
  - Each case returns the coverage classes that a pure `classify(&[Op])`
    assigns to it, pushed into a `RefCell<Vec<_>>`.
  - The runner enforces the configured number of new successes; saved
    counterexample replays can add observations, so the suite makes no exact
    observation-count assertion.
  - It also asserts that each class appeared at least once:
    - a reader created before two or more successful refreshes;
    - a snapshot held across a refresh;
    - a cloned reader observing a later refresh;
    - a `FailingRefresh` that returned `Err`.
  - Any regression file goes under `chutoro-core/proptest-regressions/` and is
    committed.

  Negative controls that must be rejected, each run once by hand and then
  reverted:
  - a publication write guard held across the refresh computation, which the
    pause-hook test rejects with a read timeout;
  - the four model controls, run on 2026-12-03 and all rejected by
    `reader_tracks_publications`:
    - a reader caching its snapshot at creation: "snapshot version 0 disagrees
      with 1 successful refreshes", minimal history
      `[NewReader, Refresh, Load(0)]`;
    - `Clone` copying the snapshot into a new cell: the same disagreement,
      with a minimal history containing `CloneReader`;
    - `publish_next` updating `latest` but not the shared cell: the same
      disagreement, minimal history `[Refresh, NewReader, Load(0)]`;
    - publication on the failure path: "a failed refresh replaced the published
      snapshot", minimal history `[AppendNext(1), FailingRefresh]`.

    The behavioural suite was also run against each mutant, as the EP-M2 steps
    require:
    - reader caching at creation: 6 of 10 scenarios fail, including
      `cloned_readers_see_the_same_publication` and
      `held_snapshot_survives_a_refresh`;
    - `Clone` copying the cell: `cloned_readers_see_the_same_publication` fails
      (9 of 10 pass);
    - writer-local-only publication: 8 of 10 scenarios fail; only
      `reader_created_before_any_refresh` and `refreshing_an_empty_session`
      pass;
    - failure-path publication: `failed_refresh_keeps_the_reader_snapshot`
      fails (9 of 10 pass).

    Every mutant was reverted, and no regression file created by them remains.
  - the three poison-recovery calls, each changed to `expect` in turn and
    rejected by `poisoned_publication_lock_recovers_for_readers_and_writer`
    with `PoisonError` on the reader snapshot, the reader version, and the
    writer's next publication respectively.
  - `SnapshotReader` caching its snapshot at creation (a stale `Load`);
  - a `Clone` that copies the snapshot into a new cell (the cloned reader goes
    stale);
  - `publish_refresh` updating `latest` but not the shared cell (a stale
    `Load`, and `ptr_eq` breaks);
  - a publication on the failure path (a held-copy mismatch, or the version
    advancing on `Err`).
- Obligation: `INV-ATOMIC-PUBLISH` as a named regression.
  Method: a named `rstest` test using `FailableSource`. Domain: append
  `[0, 1]`, refresh, create a reader, append `[2]`, call `fail()`, then
  refresh. Then call `recover()` and refresh again. Artefact:
  `failed_refresh_leaves_reader_snapshot_unchanged` in
  `chutoro-core/src/session/tests/refresh_errors.rs`. Evidence: fails to
  compile before `EP-M2`. After it, the failing refresh returns `Err`, which is
  asserted with
  `assert_that!(err, matches_pattern!(ChutoroError::DataSource { .. }))`. The
  reader still sees version 1 with two labels, compared with
  `pretty_assertions::assert_eq!`. After recovery it sees version 2 with three
  labels. Non-vacuity: the test asserts that the failure really happened. The
  "publish before the fallible rebuild" mutant is rejected.
- Obligation: `INV-MONO` and `INV-PAIR` under real concurrency.
  Method: a multithreaded test with per-cycle barriers. Rationale: the
  sequential model cannot exercise a load that overlaps a store. This test
  overlaps them, and its observed-version set is deterministic. Domain: an
  eight-point source and four reader threads, all in `std::thread::scope`. The
  writer runs four cycles. Each cycle appends two points, refreshes, and waits
  at a `Barrier` shared with the readers. Readers behave as follows:
  - Before cycle 1, each reader loads once (observing version 0), and all
    threads, writer included, meet at the barrier. Without that meeting, a fast
    writer could publish before a reader's first load, and the reader would
    never see version 0.
  - Each reader then loads in a loop, recording every distinct version it
    sees.
  - In cycle `i` it loads until it observes version `≥ i`, then waits at the
    barrier.
  - Every spin has a 10-second deadline, after which the reader stops and
    records a timeout.
  - Readers call `std::thread::yield_now()` between loads.

  Writer safeguards:
  - A drop guard on the writer sets a `done` flag (`Release`/`Acquire`) if it
    panics.
  - It also breaks the barrier wait by recording an abort, so readers exit
    instead of hanging.

  Results are returned from the threads and asserted on the main thread:
  - every observed snapshot satisfies `labels.len() == 2 * version`, a closed
    form that needs no indexing;
  - each reader's versions never decrease;
  - each reader observed exactly `{0, 1, 2, 3, 4}`;
  - no reader timed out.

  Artefact: `concurrent_readers_see_paired_monotone_snapshots` in
  `chutoro-core/src/session/tests/snapshot_reader/mod.rs`. Evidence: fails to
  compile before `EP-M2`. Afterwards it passes, and
  `cargo nextest run … --stress-count 50` passes without a failure.
  Non-vacuity: the exact observed-set assertion fails if readers miss a
  publication. The closed-form length check fails on a torn pair. A seeded
  fault that publishes version and labels through two separate cells is
  recorded as best-effort evidence only, because a torn pair cannot be forced
  deterministically. `INV-PAIR` also rests structurally on `D2` and `D5`: one
  `Arc<ClusteringSnapshot>` is stored and loaded as one pointer, and the reader
  exposes no separate field reads.
- Obligation: `INV-NONBLOCK`.
  Method: a pause-hook test for the reader side, a named progress test, plus a
  contrast test that runs the same harness.

  Pause-hook test (added in the review response, `D18`): a test-only
  `RefreshPause` holds the writer inside the refresh computation, after the
  core-distance recompute and before the rebuild. Each read runs on its own
  worker thread with a bounded deadline, so a regression that held a
  publication lock across the computation fails the deadline rather than
  hanging the test. While the writer is paused, `snapshot()` must return the
  previous version and label count and `snapshot_version()` the previous
  version; after release the next publication is visible. This is the direct
  guard for "a reader never waits for a refresh" that the earlier progress test
  could not provide.

  Harness:
  - A reader thread takes a snapshot, signals "holding", and parks until it is
    told to release, or until its release channel disconnects.
  - The writer runs on a detached `std::thread::spawn`, appends and refreshes,
    then reports completion on a channel.
  - The main thread waits with `recv_timeout`.

  Progress test: the timeout is 30 seconds, inside nextest's 60-second
  slow-timeout. The writer must complete while the reader is still parked. The
  reader's held snapshot must be unchanged, and a fresh load after release must
  return the new version. Contrast test: the parked reader instead holds a read
  guard on `Arc<RwLock<ClusteringSession>>`, which is the pattern this item
  replaces. The writer signals immediately before its write attempt, and the
  harness must observe a timeout after 200 ms from that signal. The test then
  releases the reader, waits for the writer's bounded completion, asserts both
  observed outcomes (the blocked attempt and the successful completion), and
  only then joins the writer and reader threads. The contrast test is
  deterministic, because a held read guard always blocks a writer. It proves
  the harness can detect blocking. Artefacts:
  `writer_publishes_while_a_reader_holds_a_snapshot` and
  `shared_session_lock_blocks_the_writer_while_a_reader_holds_it` in
  `session/tests/snapshot_reader/mod.rs` and
  `session/tests/snapshot_reader/progress.rs`, together with
  `reader_loads_complete_while_a_refresh_is_paused_mid_computation`. These
  replace the two `RwLock` tests in `session/tests/concurrency.rs`, which is
  removed. Honest scope: the progress test is a regression guard that cannot
  fail while the public API never hands out a guard; the pause-hook test is the
  direct, falsifiable reader-side guard. The substantive argument for
  `INV-NONBLOCK` is also structural:
  - the writer's critical section is `std::mem::replace` of one `Arc`;
  - each reader's critical section is one `Arc::clone`;
  - the old snapshot is dropped after the guard is released;
  - no guard escapes `snapshot.rs`.

  Code review checks each of these points against `AXIOM-RWLOCK`.
- Obligation: `L-SINGLE-WRITER`, and the reader's independence from the
  session borrow. Method: trybuild compile contracts and code review. Artefacts:
  - A `pass` fixture,
    `chutoro-compile-contracts/tests/trybuild/session_snapshot_reader.rs`. It
    asserts `SnapshotReader: Clone + Send + Sync + 'static` and
    `ClusteringSnapshot: Send + Sync`. It also moves a reader into a spawned
    thread and then calls `session.refresh()` while that thread is alive,
    which shows the reader does not borrow the session.
  - A `compile_fail` fixture, `snapshot_publisher_is_private.rs` with its
    `.stderr` file. It tries to name `chutoro_core::SnapshotPublisher` and to
    construct a `ClusteringSnapshot` directly, and both must fail to compile.
  - The no-`cpu` fixture asserts that `ClusteringSnapshot` and
    `SnapshotReader` are unavailable.

  Evidence: `cargo nextest run -p chutoro-compile-contracts` passes.
  Non-vacuity: the `pass` fixture stops compiling if `SnapshotReader` gains a
  lifetime parameter. The `compile_fail` fixture's `.stderr` file pins the
  exact privacy error.
- Obligation: compact `Debug` output (`D2`, `D11`).
  Method: exact `assert_eq!` on `format!("{snapshot:?}")` and
  `format!("{reader:?}")`, for example
  `ClusteringSnapshot { version: 1, label_count: 4 }`.

### Formal verification decision

No Verus proof, Kani harness or `loom` model is planned (decision `D10`).

- Verus is not warranted. The only repository-owned proof content is the
  monotonicity of `min(·, u64::MAX)` behind `L-SAT`, which is shallow. A Verus
  model of `L-MONO-COMPOSE` would combine that fact with `AXIOM-RWLOCK`, which
  is assumed, so it would add no substantive assurance. The publication model
  is also scheduled to change in 11.2.3, 11.2.4 and 11.3.1. The developers'
  guide ("Choosing a verification tool") warns that a proof transcribed from
  production logic drifts when that logic changes underneath it.
- `L-SINGLE-WRITER` is discharged by the Rust compiler (`AXIOM-OWNERSHIP`) and
  the `compile_fail` contract. That is stronger evidence than a model of it.
- Kani is unsuitable for concurrency (ADR-0002).
- `loom` would explore the standard library's lock, and this item's own code
  has no atomics or lock-free logic of its own. It would also be a new
  dependency. If a later item replaces the lock with repository-owned atomics or
  `arc-swap`, that item must revisit this decision with `loom`.
- `L-MONO-COMPOSE` is stated in this plan and in design §12.6 as an informal
  proof sketch. It remains an unproved theorem statement in documentation. No
  `assume`, `admit` or trusted proof body is introduced.

`make verus` is not an acceptance criterion, because no proof file changes. It
must still pass unchanged in CI.

### Suggested BDD features

The feature file is `chutoro-core/tests/features/session_snapshot.feature`, run
by `chutoro-core/tests/session_snapshot_bdd.rs`. That is a new step binary,
because the append suite is already 298 lines and steps do not cross binaries.
Step wording mirrors `session_append.feature` where the meaning is the same.
The world holds `session: Option<ClusteringSession<…>>` so that a scenario can
drop the session. Scenarios trace to `REQ-LATEST`, `REQ-PAIR` and
`REQ-PRESERVE`, and to `EP-M2`.

```gherkin
Feature: Reading clustering session snapshots
  Scenario: A reader created before any refresh sees the empty snapshot
    Given a clustering session over 4 points with min cluster size 2
    When I create a snapshot reader
    Then the reader sees version 0 with 0 labels

  Scenario: A reader observes a refresh published after it was created
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    Then the reader sees version 1 with 4 labels
    And the reader and the session return the same labels

  Scenario: A reader created after a refresh sees the latest snapshot
    Given a clustering session over 4 points with min cluster size 2
    When I append source indices "0,1,2,3"
    And I refresh the session
    And I create a snapshot reader
    Then the reader sees version 1 with 4 labels

  Scenario: Refreshing an empty session publishes an empty snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I refresh the session
    Then the reader sees version 1 with 0 labels

  Scenario: Appending without refreshing does not change the snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1"
    And I refresh the session
    And I append source indices "2,3"
    Then the session contains 4 points
    And the reader sees version 1 with 2 labels

  Scenario: A held snapshot is unchanged by a later refresh
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And the reader holds its current snapshot
    And I refresh the session
    Then the held snapshot has version 1 with 4 labels
    And the reader sees version 2 with 4 labels

  Scenario: Cloned and independent readers see the same publication
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I clone the snapshot reader
    And I create a second snapshot reader
    And I append source indices "0,1,2,3"
    And I refresh the session
    Then all readers see version 1 with 4 labels

  Scenario: A reader on another thread sees the published snapshot
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And another thread reads the snapshot
    Then the thread saw version 1 with 4 labels

  Scenario: A failed refresh leaves the reader's snapshot unchanged
    Given a clustering session over a failable source
    And a snapshot reader for the session
    When I append source indices "0,1"
    And I refresh the session
    And I append source indices "2"
    And the source starts failing
    And I refresh the session
    Then the refresh is rejected
    And the reader sees version 1 with 2 labels

  Scenario: A reader outlives its session
    Given a clustering session over 4 points with min cluster size 2
    And a snapshot reader for the session
    When I append source indices "0,1,2,3"
    And I refresh the session
    And I drop the session
    Then the reader sees version 1 with 4 labels
```

Run the scenarios with
`cargo nextest run -p chutoro-core --test session_snapshot_bdd`. The step file
reuses `FailableSource` through
`#[path = "support/failable_source.rs"] mod failable_source;`, the same way the
session unit tests include it.

## Plan of work

### `EP-M1` Internal rewire through a private publisher

Assigned: `REQ-PRESERVE`, `L-SAT`, `L-SINGLE-WRITER` (structure), decisions
`D1`, `D4` and `D6`. The milestone changes no behaviour: every existing session
test is the safety net, and the new `L-SAT` table is the red test.

Red: create `chutoro-core/src/session/snapshot.rs`. It contains a `//!` module
comment and a `#[cfg(test)] mod tests` holding the
`next_snapshot_version_cases` table and a test that a fresh publisher's
`latest()` is `(0, [])`. Declare `mod snapshot;` in `session/mod.rs`. Run the
focused command. It fails to compile because `next_snapshot_version` and
`SnapshotPublisher` do not exist.

Green: in `snapshot.rs`, implement only what the session uses now, so that no
dead code exists:

- `pub(crate) struct ClusteringSnapshot`, holding `version: u64` and
  `labels: Arc<Vec<usize>>`, with `pub(crate) const fn version(&self) -> u64`
  and `pub(crate) fn labels(&self) -> Arc<Vec<usize>>`. It derives `Clone` and
  `PartialEq` and has a handwritten `Debug` (`D2`). It also has a private
  constructor, `fn new(version, labels: Vec<usize>)`. Visibility becomes `pub`
  in `EP-M2`.
- `const fn next_snapshot_version(current: u64) -> u64`, which returns
  `current.saturating_add(1)`. Its Rustdoc carries the saturation explanation
  moved from `publish_refresh`.
- `pub(super) struct SnapshotPublisher`, deriving `Debug` and not `Clone`, with
  these fields:

  ```rust
  latest: Arc<ClusteringSnapshot>,
  shared: Arc<RwLock<Arc<ClusteringSnapshot>>>,
  ```

  and these methods:
  - `new() -> Self`, which holds the empty snapshot at version 0;
  - `latest(&self) -> &Arc<ClusteringSnapshot>`;
  - `publish_next(&mut self, labels: Vec<usize>)`;
  - `#[cfg(test)] pub(super) fn seed_for_test(&mut self, snapshot)`, which
    `debug_assert!`s that the version does not decrease.

  `publish_next` builds the next snapshot outside the lock, stores it in the
  shared cell with `std::mem::replace` under the write guard, drops the guard,
  then drops the previous `Arc`, and finally sets `latest`. The write guard is
  taken with `.write().unwrap_or_else(PoisonError::into_inner)`.

Then, in the session:

1. In `session/mod.rs`, replace the fields `labels: Arc<Vec<usize>>` and
   `snapshot_version: u64` with `published: snapshot::SnapshotPublisher`.
   Update the field documentation.
2. In `session/session_impl.rs`, have `new_with_index_result` initialize
   `published: SnapshotPublisher::new()`. This is the only place a publisher is
   created.
3. In `session/refresh_impl.rs`, have `publish_refresh` replace the two
   assignments with `self.published.publish_next(outcome.labels)`. The other
   updates stay in the same block, which cannot fail. Rewrite the method's
   comment to drop the stale reference to the 11.2.1 plan's tolerance, and
   correct the module documentation that names the removed fields.
4. Rewrite the accessors. `snapshot_version(&self) -> u64` loses `const` and
   returns `self.published.latest().version()`. `labels(&self)` returns
   `self.published.latest().labels()`.
5. In `refresh_saturates_snapshot_version_at_the_representational_limit`
   (`session/tests/refresh.rs`), replace the field write with
   `session.published.seed_for_test(...)` at `u64::MAX`.

Refactor: run the focused tests, then `make check-fmt`, `make lint` and
`make test`. Commit.

### `EP-M2` Public snapshot reader surface

Assigned:

- requirements `REQ-LATEST`, `REQ-NONBLOCK`, `REQ-PAIR`, `REQ-SIGNATURE` and
  `REQ-EXTENSIBLE`;
- decisions `D2`, `D3`, `D5`, `D7` and `D11`;
- gaps `GAP-CROSS-THREAD`, `GAP-TORN-PAIR` and `GAP-UNTESTED`.

Red (outside-in): write every new test before any production code. Each fails
to compile with error E0599 (no method `snapshot_reader`) or error E0412/E0433
(unresolved `SnapshotReader`).

- `session/tests/snapshot_reader/mod.rs` holds the concurrency and
  contrast tests, plus the `Debug` pins.
- `session/tests/snapshot_reader_model/mod.rs` holds the model property.
- `failed_refresh_leaves_reader_snapshot_unchanged` goes in
  `session/tests/refresh_errors.rs`.
- Register these modules in `session/tests/mod.rs`, and add
  `FailableSource::with_values`.
- Add the behavioural suite:
  `chutoro-core/tests/features/session_snapshot.feature` and
  `chutoro-core/tests/session_snapshot_bdd.rs`. Declare the target in
  `chutoro-core/Cargo.toml` with a `[[test]]` block naming
  `session_snapshot_bdd` and `required-features = ["cpu"]`, next to the existing
  `mst_edge_preparation_bdd` block (`D13`).
- Add the compile contracts:
  - the `pass` fixture `tests/trybuild/session_snapshot_reader.rs`;
  - the `compile_fail` fixture `tests/trybuild/snapshot_publisher_is_private.rs`
    with its `.stderr` file;
  - both registered in `tests/session_api_surface.rs`;
  - the no-`cpu` fixture's source and its assertions extended for the new
    types.

Green:

- In `snapshot.rs`, make `ClusteringSnapshot` public with
  `pub const fn version`, `pub fn labels` and
  `pub fn label_slice(&self) -> &[usize]`. Each has Rustdoc and an example, and
  the type documentation says that labels cover points `[0, len)`.
- Add
  `pub struct SnapshotReader { shared: Arc<RwLock<Arc<ClusteringSnapshot>>> }`.
  It derives `Clone` and has a handwritten `Debug` that shows the current
  version. It has two methods,
  `pub fn snapshot(&self) -> Arc<ClusteringSnapshot>` and
  `pub fn snapshot_version(&self) -> u64`. Each takes the read guard
  (recovering from poison with `into_inner`), clones one `Arc` or reads one
  `u64`, and releases the guard before returning.
- Add `SnapshotPublisher::reader(&self) -> SnapshotReader`.
- In `session/mod.rs`, or in a new `session/snapshot_impl.rs` if `mod.rs`
  would exceed 400 lines, add
  `pub fn snapshot(&self) -> Arc<ClusteringSnapshot>`, which returns
  `Arc::clone(self.published.latest())`, and
  `pub fn snapshot_reader(&self) -> SnapshotReader`. Each has Rustdoc. The
  `snapshot_reader` example uses `std::thread::scope` to show a reader thread
  running beside the writer.
- Rewrite the "Concurrency model" section of the `ClusteringSession` Rustdoc
  around `snapshot_reader`, and remove the stale `session/tests.rs` reference.
- Re-export `ClusteringSnapshot` and `SnapshotReader` from `session/mod.rs`
  and from `chutoro-core/src/lib.rs`, under the existing
  `#[cfg(feature = "cpu")]` line.
- Delete `session/tests/concurrency.rs` and its `mod` line. Its intent now
  lives in the contrast test.
- Extend the saturation test so that a reader created before seeding observes
  `u64::MAX`.

Negative controls: apply each mutant named in `Verification plan` in turn. Run
the model property and the behavioural suite, record which test rejected the
mutant, then revert it. Confirm with `git diff --stat` that no mutant remains,
and delete any regression file a mutant created.

Refactor: run the focused tests, run the concurrency test under
`--stress-count 50`, then the three gates. Commit.

### `EP-M3` Published example, documentation, ADR-0017, roadmap closure

Assigned: the task's documentation requirements. This milestone closes
`RM-11.2.2`.

- `chutoro-core/docs/session-refresh-example.md`: keep the example
  single-threaded (`D8`). Create a reader before `append`. After `refresh`,
  assert that `reader.snapshot().version() == 1`, that its `label_slice()`
  equals `&*session.labels()`, and that `session.snapshot()` and the reader's
  snapshot are the same allocation. Keep the marker unchanged. Run
  `cargo nextest run -p chutoro-core --test users_guide_session_refresh --test session_append_bdd`.
- New ADR, `docs/adrs/adr-0017-session-snapshot-publication.md`. It follows
  the style guide's required sections, and its status is `Accepted` with the
  approval date. Contents:
  - the options of `D1`, in a comparison table with a caption;
  - the Y-statement;
  - the refined meaning of "without blocking";
  - the axioms;
  - consequences: a reader outlives its session, a held or leaked snapshot
    retains about `8n` bytes, and versions are monotone from any initial
    snapshot;
  - a "Future options" subsection naming `arc-swap` 1.9.5 or later behind the
    same private type, once a contention measurement shows the need, and
    noting that a lock-free cell would need `loom` evidence.
- ADR-0010: add the `Amended by ADR-0017 (2026-11-28)` banner to its Status
  section, and an `## Amendments` section. The amendment records that 11.2.2
  refines "never blocks a writer" to the guarantee in ADR-0017. The original
  text is preserved.
- `docs/chutoro-design.md`:
  - §12.2: refine the "single writer, concurrent readers" bullet.
  - §12.3: update the "Reading" phase, and change the Figure 3 sketch so that
    `published: SnapshotPublisher` replaces `labels` and `snapshot_version`.
  - §12.5: update the "Early `labels()` accessor" paragraph to say that 11.2.2
    delivered the reader contract.
  - §12.6: rewrite the "Reader threads" bullet around `SnapshotReader`, the
    paired snapshot, the capability split, the exact critical sections, and the
    informal `L-MONO-COMPOSE` sketch, and reference ADR-0017.
  - §13.1: add a sentence saying 11.2.2 introduced `ClusteringSnapshot` with
    `version` and `labels`, and that 12.1.1 extends it.
- `docs/users-guide.md` "Refreshing labels": replace the claim that a reader
  can hold a snapshot "while the writer appends". Add a subsection, "Reading
  snapshots from other threads", covering:
  - `snapshot_reader` and `snapshot()`;
  - why to prefer one `snapshot()` over separate calls;
  - held-snapshot immutability;
  - indexing by snapshot length, not `point_count()`;
  - core distances not being part of the snapshot;
  - behaviour after a failed refresh and after the session is dropped;
  - memory retention.
- `docs/developers-guide.md` "Session public APIs": add the new signatures.
  Add a "Snapshot publication" convention stating the re-use policy:
  - `SnapshotPublisher` is the only publication path for session outputs.
  - It is created once, in the session constructor, and never replaced.
  - Every publication goes through `ClusteringSession::publish_refresh`. That
    includes the future count-triggered refresh (11.2.3) and `refresh_full`
    (11.2.4).
  - Sessions that start from a non-empty state (11.3.1 `from_source`, 12.2.3
    `restore`, 14.3.1 compaction) add a
    `SnapshotPublisher::with_initial(ClusteringSnapshot)` constructor rather
    than seeding by publishing.
  - Later published data (roadmap 12.1.x fields, and diagnostics in roadmap
    13.3) is added to `ClusteringSnapshot` rather than to a second cell, so
    readers keep one consistent value.
  - No lock guard may escape `snapshot.rs`, and no lock may be held across
    computation.
- `docs/repository-layout.md` "Core session module": add `snapshot.rs` (and
  `snapshot_impl.rs` if created).
- `docs/v0-1-0-migration-guide.md`: add the session snapshot reader to the
  "Use the new helpers and metrics" list. It notes that `snapshot_version()` is
  no longer `const` and that no dependency or error variant is added. (`main`
  removed the original `docs/migration-notes.md` before this branch landed.)
- `docs/contents.md`: add ADR-0017 and this ExecPlan.
- `docs/roadmap.md`:
  - mark 11.2.2 `[x]`, and add a sub-bullet stating the contract: readers
    synchronize with the writer only around a single `Arc` clone, and never
    wait for a refresh (see ADR-0017);
  - reword 11.4.4 so that concurrent readers use `snapshot_reader()`;
  - reword 12.1.1 from "Define" to "Extend the `ClusteringSnapshot`
    introduced by 11.2.2".
- Run `make fmt`, `make markdownlint` and `make nixie`, then the three gates.
  Afterwards, recount the footnote definitions in each edited file, because
  `make fmt` can merge wrapped `[^n]:` lines.

Stale-claim search, excluding historical plans:

```bash
rg -n "never block|without blocking|RwLock<ClusteringSession|session/tests.rs|labels\(\) accessor" \
  docs chutoro-core/src --glob '!docs/execplans/**'
```

Every remaining hit must either describe the refined guarantee or be ADR
history preserved under its amendment banner.

## Milestones and plateaus

- `EP-M1`: the session publishes through a private `SnapshotPublisher`, and
  nothing observable changes.
  - Requirements: `REQ-PRESERVE`, `L-SAT`, and the structure for
    `L-SINGLE-WRITER`.
  - Evidence: `next_snapshot_version_cases`, the adapted saturation test and
    the whole existing session suite pass, and so do all three gates.
  - Conformance check:
    - the preservation requirements are satisfied;
    - design §12.6 is followed;
    - no assumption is falsified;
    - there is no public interface change except the `const` removal, which is
      authorized;
    - no trust boundary or persisted format changes;
    - trace links are current.
  - Recovery: revert the milestone commit.
  - Remaining gaps: no public reader yet.
  - Compatibility decision: none. `snapshot_version` loses `const`; the crate
    is pre-1.0 and unreleased.
- `EP-M2`: the public reader surface works, and every new test passes.
  - Requirements: `REQ-LATEST`, `REQ-NONBLOCK`, `REQ-PAIR`, `REQ-SIGNATURE`
    and `REQ-EXTENSIBLE`. It closes `GAP-CROSS-THREAD`, `GAP-TORN-PAIR` and
    `GAP-UNTESTED`.
  - Evidence: these pass, together with all three gates:
    - `snapshot_reader.rs`, with stress-count 50;
    - `snapshot_reader_model.rs`, including its coverage assertion;
    - `refresh_errors.rs`;
    - `session_snapshot_bdd`;
    - `session_api_surface`.
  - Conformance check:
    - all-or-nothing publication is preserved;
    - the `labels()` signature is unchanged;
    - only the authorized interface was added;
    - no trust boundary changes;
    - trace links are current.
  - Recovery: revert to `EP-M1`.
  - Remaining gaps: the published example, documentation and roadmap.
  - Compatibility decision: none.
- `EP-M3`: the published example, design documents, ADRs, guides, migration
  notes and roadmap all match the shipped code.
  - Evidence: `users_guide_session_refresh` passes, and the Markdown gates and
    the three gates pass.
  - Conformance: reconcile design §12.2, §12.3, §12.5, §12.6 and §13.1,
    ADR-0010 and ADR-0017 with the code before marking the plan `COMPLETE`.
  - Recovery: a documentation-only revert.
  - Remaining gaps: 11.4.4 and 11.4.5 extend the tests.

## Concrete steps

Working directory: the repository root. Use `set -o pipefail` so a failing gate
cannot appear to pass through `tee`.

Before `EP-M1`, rebase onto the current `main`, which carries changes made
after this plan's base revision, and confirm the baseline:

```bash
git fetch origin
git rebase origin/main
cargo nextest run -p chutoro-core -E 'test(/session::/)'
```

Every session test must pass before any edit. If the rebase touches
`chutoro-core/src/session/`, re-read `Context and orientation` against the new
code first.

```plaintext
EP-M1 red:   cargo nextest run -p chutoro-core -E 'test(/session::snapshot::/)'
             -> error[E0425]: cannot find function `next_snapshot_version`
EP-M1 green: same command -> passes; then
             cargo nextest run -p chutoro-core -E 'test(/session::/)' -> all existing session tests pass
EP-M2 red:   cargo nextest run -p chutoro-core \
               -E 'test(/session::tests::snapshot_reader/) | test(failed_refresh_leaves_reader_snapshot_unchanged)'
             -> error[E0599]: no method named `snapshot_reader` found for struct `ClusteringSession`
             cargo nextest run -p chutoro-core --test session_snapshot_bdd -> same E0599
EP-M2 green: the commands above pass; then
             cargo nextest run -p chutoro-core --stress-count 50 \
               -E 'test(concurrent_readers_see_paired_monotone_snapshots)'
             cargo nextest run -p chutoro-compile-contracts
EP-M3:       cargo nextest run -p chutoro-core --test users_guide_session_refresh --test session_append_bdd
```

Gate sequence after each milestone. Run the gates one after another, or
delegate them to the `scrutineer` gate-runner agent, with logs under `/tmp`:

```bash
set -o pipefail
make check-fmt 2>&1 | tee /tmp/check-fmt-chutoro-11-2-2-clustering-session-labels.out
make lint 2>&1 | tee /tmp/lint-chutoro-11-2-2-clustering-session-labels.out
make test 2>&1 | tee /tmp/test-chutoro-11-2-2-clustering-session-labels.out
```

After documentation changes, also run `make markdownlint` and `make nixie`. A
`make test` global-timeout expiry under compile-admission contention is not a
test failure. Check that the summary reports zero failed tests before
re-running.

## Validation and acceptance

Behavioural acceptance:

- A reader created with `session.snapshot_reader()` before any refresh returns
  version 0 and no labels. After the writer runs `append(&[0, 1, 2, 3])` and
  `refresh()`, the same reader returns version 1 and four labels, on another
  thread, with no lock in the caller's code.
- While a reader thread holds a snapshot and does not release it, the writer's
  `refresh()` completes, and the held snapshot is unchanged afterwards.
- After a failed refresh, every reader still returns the previous snapshot.
- After `append` without `refresh`, readers still return the previous
  snapshot, whose length is below `point_count()`.
- `session.labels()` keeps its signature and returns the same allocation as
  the reader's snapshot.

Quality criteria:

- Tests: `make test` passes. Each new test named in `Verification plan` fails
  before its milestone and passes afterwards. The concurrency test passes
  `--stress-count 50`.
- Verification:
  - the named tests discharge `L-SAT`, `INV-LATEST`, `INV-MONO`, `INV-PAIR`,
    `INV-SAME-PUBLICATION`, `INV-IMMUTABLE`, `INV-LEN` and
    `INV-ATOMIC-PUBLISH`;
  - the structural argument and its regression guard discharge
    `INV-NONBLOCK`;
  - the `compile_fail` contract discharges `L-SINGLE-WRITER`;
  - each negative control is recorded as rejected.
- Lint and format: `make check-fmt` and `make lint` pass with no new
  suppressions.
- Documentation: `make markdownlint` and `make nixie` pass, and the
  stale-claim search is clean.
- Performance: there is no benchmark gate. `labels()` and `snapshot_version()`
  read the writer-local `Arc` and take no lock. A reader's `snapshot()` takes
  one uncontended read lock, which is negligible next to a refresh.

## Idempotence and recovery

All steps are re-runnable. Each milestone is one commit, so `git revert`
restores the previous plateau. Mutants used as negative controls are reverted
before committing; confirm with `git diff --stat` that only intended files
changed. Delete any `proptest` regression file created only by a mutant.

## Artefacts and notes

Reconnaissance at `028c976`. These are observations, not implementation
evidence:

```plaintext
$ cargo tree -i arc-swap -e normal,dev --workspace
arc-swap v1.9.2
└── i18n-embed v0.16.0
    └── rstest-bdd v0.6.0
        [dev-dependencies]
        └── chutoro-core v0.1.0
```

`arc-swap` changelog, read from the local registry copy of 1.9.5 on 2026-11-28:

```plaintext
# 1.9.5
* Fix `load` returning a value stored into a different instance (type confusion)
  after the address of a freed value is reused by another instance (#210).
# 1.9.4
* Fix use-after-free when strong and weak pointers to the same allocation are
  stored in different instances (#214).
# 1.9.0
* Promote certain orderings to SeqCst. Original proofs based on wrong reading of
  standard :-(.
```

Design review, 2026-11-28. Four independent reviewers covered:

- structure and contracts;
- failure modes and cost;
- verification and tests;
- alternatives and long-term fit.

The reviewers converged on these findings:

- `publish_next` must take `&mut self`.
- The reader's separate `labels()` and `snapshot_version()` calls re-created
  the torn read.
- The plan ignored §13.1's `ClusteringSnapshot`.
- The behavioural "failed refresh" scenario could not fail as written.
- The proptest non-vacuity mechanism did not exist.
- The ten-run shell loop could not fail.
- `arc-swap` 1.9.2 is unsafe to depend on.

All of these are resolved in this revision. The strongest alternative they
offered, std `RwLock<Arc<_>>`, was adopted.

## Interfaces and dependencies

No dependency is added or changed.

New public items in `chutoro_core`, all behind `cpu`:

```rust
/// An immutable, versioned record of one published clustering state.
/// Extended by roadmap 12.1.1 (design §13.1); all fields are private.
#[derive(Clone, PartialEq)]
pub struct ClusteringSnapshot { /* version: u64, labels: Arc<Vec<usize>> */ }

impl ClusteringSnapshot {
    pub const fn version(&self) -> u64;
    pub fn labels(&self) -> Arc<Vec<usize>>;
    pub fn label_slice(&self) -> &[usize];
}
impl fmt::Debug for ClusteringSnapshot { /* version and label count only */ }

/// Cloneable, `Send + Sync + 'static` handle that reads the latest snapshot.
#[derive(Clone)]
pub struct SnapshotReader { /* shared: Arc<RwLock<Arc<ClusteringSnapshot>>> */ }

impl SnapshotReader {
    pub fn snapshot(&self) -> Arc<ClusteringSnapshot>;
    pub fn snapshot_version(&self) -> u64; // a change check; use snapshot() for data
}
impl fmt::Debug for SnapshotReader { /* current version only */ }

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    pub fn labels(&self) -> Arc<Vec<usize>>;            // unchanged signature
    pub fn snapshot_version(&self) -> u64;              // no longer const
    pub fn snapshot(&self) -> Arc<ClusteringSnapshot>;  // new
    pub fn snapshot_reader(&self) -> SnapshotReader;    // new
}
```

Private items in `chutoro-core/src/session/snapshot.rs`:

```rust
const fn next_snapshot_version(current: u64) -> u64;

#[derive(Debug)]
pub(super) struct SnapshotPublisher {
    latest: Arc<ClusteringSnapshot>,
    shared: Arc<RwLock<Arc<ClusteringSnapshot>>>,
}

impl SnapshotPublisher {
    pub(super) fn new() -> Self;
    pub(super) fn latest(&self) -> &Arc<ClusteringSnapshot>;
    pub(super) fn publish_next(&mut self, labels: Vec<usize>);
    pub(super) fn reader(&self) -> SnapshotReader;
    #[cfg(test)]
    pub(super) fn seed_for_test(&mut self, snapshot: ClusteringSnapshot);
}
```

Test support:
`FailableSource::with_values(values: Vec<f32>, mode: FailureMode)` in
`chutoro-core/tests/support/failable_source.rs`.

Ownership and re-use: `ClusteringSession` owns the only `SnapshotPublisher`,
created in its constructor. `SnapshotReader` values are created only by
`ClusteringSession::snapshot_reader`, and they can be cloned freely. No error
type is involved, because every new function is infallible.

## Revision note

- 2026-11-28 (initial draft): written from Wyvern reconnaissance at `028c976`
  and an `arc-swap` prior-art check.
- 2026-11-28 (design-review revision): applied the four-reviewer
  community-of-experts review.
  - Changed:
    - `D1` now uses the std `RwLock<Arc<_>>` cell; `arc-swap` is rejected
      because of its 1.9.x memory-safety history.
    - The published type became §13.1's `ClusteringSnapshot`, and the handle
      became `SnapshotReader`.
    - The publisher takes `&mut self` and keeps a writer-local copy.
    - The reader no longer has a separate `labels()`.
    - The milestones were re-cut, so `EP-M1` is a behaviour-preserving rewire
      with no dead code.
    - The BDD scenarios were rebuilt on a working failure pattern and gained
      seven cases.
    - The proptest coverage mechanism now uses an explicit `TestRunner`, and
      the concurrency test uses barriers and deadlines.
    - The progress test gained a matching contrast harness, and a
      `compile_fail` privacy contract was added.
    - Documentation scope now includes migration notes, the ADR-0010
      amendment, §12.5, §13.1 and the 11.4.4 and 12.1.1 wording.
  - Effect on remaining work: the public API names changed, configuration is
    now zero lines, and the documentation budget rose by 100 lines. The plan
    needs user approval before `EP-M1`.
- 2026-11-30 (maintainer decisions and `main` reconciliation):
  - Changed:
    - Recorded the maintainer's ruling that "without blocking the writer"
      permits synchronization around a single `Arc` clone. `D1`, the first
      risk, the conformance refinement, `REQ-NONBLOCK` and `INV-NONBLOCK` now
      state the exact guarantee callers receive. That guarantee is that the
      writer waits only for a reader already inside its `Arc::clone`.
    - Recorded acceptance of the `const` removal (`D12`) and of the
      no-Verus, no-Kani, no-`loom` decision (`D10`).
    - Reconciled with `main` at `1950f5b`. The new suite gets a `[[test]]`
      block with `required-features = ["cpu"]` (`D13`), the configuration
      tolerance now admits exactly that block, and a rebase step precedes
      `EP-M1`.
    - The roadmap's 11.2.2 entry will carry the contract as a sub-bullet.
  - Effect on remaining work: no milestone order, obligation or public API
    changed. The re-planning blocker on `D1` is resolved by the maintainer's
    ruling, so the publication design stands. Implementation still waits for
    explicit approval.
