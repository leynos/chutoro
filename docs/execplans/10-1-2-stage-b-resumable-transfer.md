# Execution plan (ExecPlan): roadmap 10.1.2 Stage B — resumable transfer

This ExecPlan is a living document. The sections `Constraints`, `Tolerances`,
`Risks`, `Progress`, `Surprises & discoveries`, `Decision log`, and
`Outcomes & retrospective` must be kept up to date as work proceeds.

Status: APPROVED (2026-12-14 as part of the single 10.1.2 plan; not started)

Roadmap item: 10.1.2. Requires 10.1.1 (complete). Blocks 10.1.3, 10.1.4,
10.1.5, and the whole of §10.3.

Baseline: `main` at `832e7bfb` (rebased 2026-12-13; previously `f8b48922` on
2026-12-10). Since the plan was drafted, the follow-up issues it raised landed
on `main` independently, delivering Stage 0 and parts of Stages A and B.
`Progress` marks what is already done, and "Context and orientation" describes
the tree as it now stands. Every file and line reference below is against that
baseline unless it is explicitly pinned to an older commit as history.

## Scope and relationship to sibling plans

Roadmap item 10.1.2 is delivered as three sequential pull requests under one
roadmap checkbox, which the Decision log below records as a decision taken by
the plan author on 2026-08-16. The original single ExecPlan has been split into
one document per pull request so that each delivery is assessed against the
whole of its own plan:

- [Stage A — integrity domain and pin contract](
  10-1-2-stage-a-integrity-domain.md): milestones M2 to M5, delivered in the
  in-flight pull request.
- Stage B — this document — resumable transfer: milestones M6 to M11.
- [Stage C — archives, documentation, and final validation](
  10-1-2-stage-c-archives.md): milestones M12 to M16.

Stage B is not started. It begins only once Stage A's gates are green and its
pull request is open or merged, because it builds on Stage A's `verify_file`,
`DigestSink`, `IntegrityFailure::DigestMismatch`, `FailureClass`, and
`SourceSpec.integrity`. It delivers the streaming ports, the resume decision,
the retry schedule and its Verus proof, the `ureq` and cap-std adapters, the
`RecipeContext` wiring, and the scripted-server test suite. The archive formats
and extraction policy are Stage C. The milestone-wide documentation (M15) and
the final roadmap tick (M16) belong to Stage C, because the roadmap checkbox is
ticked only when all three pull requests have landed.

Some decisions recorded in this document were taken for the whole milestone.
Where that is so, the entry says so and the same entry appears in the sibling
plan it governs, because each plan must stand alone.

## Purpose / big picture

Roadmap item 10.1.2 makes a benchmark dataset recipe able to ask for a file
from the internet and get back bytes it is allowed to trust, without holding
the whole file in memory and without starting again from zero every time a
connection drops. Stage B delivers the second half of that promise: the
resumable, streaming transfer.

After Stage B, a recipe can download a multi-gigabyte artefact through a
streaming port that writes to disk as bytes arrive, resuming from where it
stopped if the transfer is interrupted. Today the only fetch path is
`Fetcher::fetch_bytes(&SourceUrl, max_bytes) -> Bytes`, which materializes the
entire response in memory. The largest dataset in the benchmark suite is DEEP1B
at 89 to 477 gibibytes, so an in-memory path is not merely slower; it is
impossible for the data the milestone exists to prepare.

Observable success for this stage: a novice runs `make test` and sees new
behavioural scenarios pass in which a scripted local HTTP server truncates a
response mid-body, the download resumes from the recorded offset on the next
attempt, and the assembled file matches its pinned digest. A recipe reaches the
new driver through `RecipeContext::transfer()` inside its `fetch` phase, so the
ports are demonstrably reachable rather than merely compiled. `make verus`
proves the jitter bound of the retry schedule, and `make kani` checks that the
resume decision is total.

Stage A's integrity types are the trust anchor this stage verifies against;
[Stage C](10-1-2-stage-c-archives.md) unpacks the resulting artefact when it is
an archive.

## Constraints

Hard invariants. Violation requires escalation, not a workaround.

- Keep every source file at or below 400 lines. Split modules before
  exceeding the limit.
- `size_of::<RecipeError>() <= 32` is asserted at compile time by the `const _`
  guard at the end of `chutoro-bench-datasets/src/error/mod.rs` and at test
  time by `recipe_error_size_budget_is_respected` in
  `chutoro-bench-datasets/tests/error.rs`. Both must survive. It is already
  fully consumed: `align = 8` means the tag takes 8 bytes and the payload
  budget is 24, which `PortFailure` and `FetchSizeExceeded` already occupy
  exactly. Stage A's `TransferFailure` is declared empty at exactly 8 bytes of
  payload, so Stage B spends no further budget by adding variants to it; keep
  it boxed behind one pointer.
- All filesystem access in this crate must go through `cap-std` /
  `cap_std::fs_utf8`. `chutoro_bench_datasets` appears in neither the
  `excluded_crates` nor the `excluded_paths` list for `no_std_fs_operations` in
  the root `dylint.toml` (verified: `excluded_crates` names only the four CI
  gate crates, and `excluded_paths` names specific modules in `chutoro_cli`,
  `chutoro_providers_dense`, and `chutoro_benches`). Whitaker will reject
  `std::fs` here. Do not add a new exclusion to escape this rule. Both
  `PartialStore` and the free-space preflight are filesystem access and fall
  under it.
- The workspace denies `float_arithmetic`, `integer_division`, and
  `integer_division_remainder_used`. Backoff and jitter arithmetic must use
  integer shifts and multiply-shift, never floating point, division, or the
  remainder operator.
- The workspace also denies `indexing_slicing`, `unwrap_used`, `expect_used`,
  `panic_in_result_fn`, `unreachable`, `missing_const_for_fn`,
  `must_use_candidate`, `shadow_reuse`, `shadow_same`, `shadow_unrelated`,
  `use_self`, `option_if_let_else`, `needless_pass_by_value`, and
  `result_large_err`. Parsing must use `.get()`, not `[..]`. `Content-Range`
  parsing and the retry arithmetic both fall under this.
- `clippy.toml` sets `too-many-lines-threshold = 70`,
  `cognitive-complexity-threshold = 9`, `too-many-arguments-threshold = 4`
  (which counts `&self`), and `excessive-nesting-threshold = 4`.
- `RecipeContext::new` is a `pub const fn` with three positional arguments and
  eight call sites, including two `trybuild` fixtures (now in
  `chutoro-compile-contracts/tests/trybuild/`) and several doctests. Its
  signature must not change. New capabilities arrive through a builder method,
  not through additional constructor parameters; M9 adds exactly such a method.
- The recipe lifecycle stays synchronous, per ADR-0004. Asynchronous code is
  permitted only if fully contained inside one adapter, and the 10.1.1
  Tolerances already pre-authorized that for this milestone. In practice no
  async is needed: `ureq` is natively blocking.
- Do not modify `chutoro-benches`, `chutoro-core`, `chutoro-cli`, or
  `chutoro-providers/*`.
- Do not define the serialized manifest file format. That is roadmap 10.1.3.
  This milestone ships in-memory pin types only, and adds no `serde` dependency.
- Do not build the cross-recipe cache index. That is roadmap 10.1.5.
- Follow guidance from `docs/chutoro-design.md`,
  `docs/benchmark-dataset-retrieval.md` §3.2, `docs/property-testing-design.md`,
  `docs/complexity-antipatterns-and-refactoring-strategies.md`,
  `docs/rust-testing-with-rstest-fixtures.md`, `docs/rust-doctest-dry-guide.md`,
  `docs/reliable-testing-in-rust-via-dependency-injection.md`, and
  `docs/documentation-style-guide.md`.

## Tolerances (exception triggers)

- Scope: if Stage B requires modifying more than 12 files outside
  `chutoro-bench-datasets/`, or more than 2,000 net lines, stop and escalate.
- Dependencies: the dependency set in `Interfaces and dependencies` is
  pre-authorized. Adding **any** crate not on that list requires stopping and
  escalating first.
- Interface: if `RecipeContext::new`, `DatasetRecipe`, `Fetcher`, `Storage`, or
  `Publisher` must change signature, stop and escalate. Additive builder
  methods and new trait definitions are fine.
- Error budget: if `size_of::<RecipeError>() <= 32` cannot be preserved, stop
  and escalate rather than raising the number.
- Iterations: if a gate still fails after 3 fix attempts, stop and escalate
  with the captured log path.
- Test wall clock: if any single test approaches 45 seconds under
  `make test` (the nextest slow-timeout is 60 seconds, `terminate-after = 1`),
  stop and either shrink the fixture or add a documented `.config/nextest.toml`
  override. Do not silently raise timeouts.
- Verus: if the single proof in Stage B is not discharged within 90 minutes of
  effort, stop and escalate. Do not add `assume` to close it.
- Network: no test may contact a host outside `127.0.0.1`. If a test appears
  to need real network access, stop and escalate.
- Ambiguity: if a design choice materially changes the public surface and this
  plan does not settle it, stop and present options with trade-offs.

## Risks

- Risk: a pin bump for a new upstream version at an unchanged URL causes every
  machine with a warm cache to resume new bytes onto an old prefix, fail the
  digest, and — under a naive "never retry a full-length mismatch" rule — wedge
  permanently and fleet-wide with an error that reads like tampering. Severity:
  high. Likelihood: high (one routine pull request triggers it). Mitigation:
  the staging sidecar records the expectation it was created for (`url`,
  `expected_digest`, `expected_size`, `validator`), and any difference yields
  `DiscardAndRestart(ExpectationChanged)`. The staging file is named by
  expected digest, so two incompatible partials cannot collide. A full-length
  mismatch on a *resumed* transfer earns exactly one clean restart before being
  declared fatal.
- Risk: a resumed transfer publishes bytes that do not match the pinned
  digest, because the digest was computed over what the process *wrote* rather
  than over what the staged file *contains*. Any design that carries hash state
  across an interruption — chunk digests or a persisted hasher midstate — only
  describes bytes hashed in the past; if the staged prefix changes afterwards
  (another writer, a buggy sweeper, storage corruption), the final digest can
  match while the published file differs. Severity: high. Likelihood: low, but
  silent. Mitigation: a single trust boundary. Bytes hashed in-process as they
  are written are trusted; any byte read back from disk across an interruption
  is not, so a transfer resumed from a non-zero durable offset re-hashes the
  complete staged file before publication; a restart that streams again from
  zero reads nothing back. Resume itself re-hashes no prefix: it needs only the
  sidecar's `durable_offset`, truncation of the staged file to that offset, and
  a validator check. The read-back is charged per verification attempt: a
  completed pass reads `expected_size` bytes, and an abandoned pass contributes
  only the bytes it read before stopping. Interruptions in the data-transfer
  phase add no passes, however many times it resumed, so the quadratic re-read
  that motivated chunked digests does not return. An interruption during
  verification abandons that pass and the next process starts a fresh pass from
  offset zero, because resuming verification would need the hash state this
  design rejects; the total is bounded by
  `verification_attempts * expected_size`, linear in verification attempts
  rather than resumes. At DEEP1B scale (about 512 GB) one full pass takes about
  0.3 h on NVMe or 1.2 h at EBS gp3 baseline throughput, against an 11-hour
  transfer and only when a resume actually happened. The ticket's alternative
  of repeated prefix re-reads totals about 2.8 TB, roughly 1.6 h on NVMe and
  6.3 h on EBS gp3, before counting the transfer itself.
- Risk: abandoned `.part` files and half-extracted temporary directories are
  invisible to a content-addressed cache scan and accumulate until a runner
  fills its disk, surfacing as `ENOSPC` in unrelated jobs. Severity: high.
  Likelihood: high once §10.3 lands large datasets. Mitigation: sidecar
  timestamps plus `PartialStore::sweep(max_age)`, invoked automatically at the
  start of every download rather than as an opt-in command.
- Risk: resume silently stops working (upstream moves behind a content-delivery
  network that adds `Content-Encoding`, or downgrades to weak validators),
  everything still succeeds, and the only symptom is that transfers get slower
  and more expensive. Severity: medium. Likelihood: medium. Mitigation: emit
  `dataset_download_resume_rejected_total{dataset, reason}` and
  `dataset_download_bytes_total{dataset, kind}` so the degradation is countable.
- Risk: the streaming ports ship but recipes cannot reach them, because
  `RecipeContext` exposes only `fetcher()`, `storage()`, and `publisher()`.
  Severity: high. Likelihood: high if not designed in. Mitigation: Stage B adds
  `RecipeContext::with_transfer` and `RecipeContext::transfer`, and a
  behavioural test drives the whole path through `run_recipe` rather than by
  calling the driver directly.
- Risk: putting HTTP response types in the domain layer forces roadmap 10.1.4's
  `object_store` adapter to fabricate fake HTTP status codes and
  `Content-Range` strings to satisfy a domain type. Severity: high. Likelihood:
  certain if not designed in. Mitigation: the adapter classifies the outcome
  into a transport-neutral `RangeOutcome`; the domain parses header *values*
  but never branches on a status code.
- Risk: the `ScriptedHttpServer` becomes a flaky test dependency. The project
  already carries per-test timeout overrides in `.config/nextest.toml` (sixteen
  per-test overrides at the time of writing), and the default profile runs
  eight test threads with no retries for unlisted tests. A blocking `accept()`
  after a panicked test is a guaranteed 60-second hang and a hard kill.
  Severity: medium. Likelihood: medium. Mitigation: non-blocking accept with an
  explicit deadline, an explicit `shutdown(Both)`, a shutdown signal wired into
  `Drop`, joined threads, and an explicit `ureq` read timeout.
- Risk: the crate goes from 6 dependencies to roughly 12 over the milestone, and
  Stage B adds `ureq` and `metrics` on top of Stage A's `sha2`. Severity:
  medium. Likelihood: high. Mitigation: in place. `main` gained a cargo-deny
  advisory, licence, and bans gate in #479 (issue #214): `deny.toml`,
  `make deny` (`Makefile:323-324`), and the `cargo-deny` job in
  `.github/workflows/ci.yml:493`. Every dependency this stage adds must pass it.

## Progress

Stage B's own milestones are unchecked; Stage 0 and Stage A are delivered and
are shown for context. The Stage A plan records their evidence in full.

- [x] M0 (planning): the ExecPlan reviewed and approved by the user, and
  ADR-0011 moved from Proposed to Accepted as part of that approval. Approved
  2026-12-14.
- [x] M1 (supply chain, Stage 0): delivered on `main` by #479 (issue #214,
  2026-12-03): `deny.toml` with advisories, licences, and bans; the
  `bzip2-1.0.6` allowance; a single-generation ban on `digest`; `make deny`;
  and the `cargo-deny` CI job.
- [x] Stage A (M2 to M5, integrity domain and pin contract): delivered in the
  in-flight Stage A pull request. It ships `DigestSink`, `verify_file`,
  `IntegrityFailure::DigestMismatch`, `FailureClass`, `RecipeError::class`,
  `SourceSpec.integrity`, and the empty `TransferFailure`/`ArchiveFailure`
  declarations this stage extends. See
  [Stage A](10-1-2-stage-a-integrity-domain.md).
- [ ] M6 (transfer domain, Stage B): `ResumeDecision`, `decide_resume`,
  `accept_response`, `ContentRange` value parsing, `RetrySchedule`,
  `RetryClass`.
- [ ] M7 (Verus, Stage B): the jitter-bound proof in
  `verus/download_backoff.rs`, registered in the Makefile's `VERUS_PROOF_FILES`.
- [ ] M8 (transfer adapters, Stage B): `ureq` `RangeFetcher`, cap-std
  `PartialStore`/`PartialSlot` with sidecar, re-hash of resumed partials before
  publication, sweep, and free-space preflight. The advisory lock itself is
  already delivered on `main` as `transfer::StagingLock` (#447, issue #211,
  ADR-0009); M8 wires it into `PartialSlot`.
- [ ] M9 (context wiring, Stage B): `RecipeContext::with_transfer` and
  `transfer()`; end-to-end scenario driven through `run_recipe`.
- [ ] M10 (Stage B tests): `ScriptedHttpServer`; resume sequence proptest; the
  `decide_resume` Kani harness; behavioural scenarios; observability.
- [ ] M11 (Stage B validation): gates green; `coderabbit review --agent`;
  commit, push, open Stage B pull request.

The milestone-wide documentation (M15) and final validation (M16) are tracked in
[Stage C](10-1-2-stage-c-archives.md).

## Surprises & discoveries

Recorded during planning; extend during implementation. Entries are history: an
entry that later work overtook is marked superseded rather than deleted, so
that the reasoning behind each decision stays traceable. The observations below
are those that bear on Stage B; the dependency, fixture, and error-layout
observations that bear on Stage A are recorded in
[its plan](10-1-2-stage-a-integrity-domain.md).

- Observation (2026-12-10, rebase onto `main` at `f8b48922`): every follow-up
  issue this plan filed has landed or closed on `main`, so the starting tree
  for implementation is substantially different from the one the plan was
  drafted against. Evidence:

  | Issue | Landed as            | What it delivered                                                                                                                                         | Effect on this plan                                                   |
  | ----- | -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
  | #208  | #439                 | Inhabited `Checksum`, `DigestAlgorithm`, real `Checksum::parse` (not `const`), boxed `IntegrityFailure` for parse failures, `ChecksumUnsupported` deleted | Stage A's foundation; `verify_file` compares against it               |
  | #210  | `328aacb7`, ADR-0011 | The resumable-download trust model, status **Proposed** at the time; **Accepted** at M0 (2026-12-14)                                                      | Stage B implements ADR-0011                                           |
  | #211  | #447, ADR-0009       | `transfer::StagingLock` and `LockPolicy` over `rustix::fs::flock`, behind the `http` feature                                                              | M8 reuses it; ADR-0009 lists three corrections this plan has absorbed |
  | #212  | #438                 | Range-request evidence recorded in `docs/benchmark-dataset-retrieval.md` §3.2.1                                                                           | None; the observation below stands                                    |
  | #213  | #437, ADR-0008       | GloVe comes from ANN-Benchmarks HDF5; `.zip` is excluded from 10.1.2 and 10.3.10                                                                          | The ZIP question is settled; see Stage C                              |
  | #214  | #479                 | `deny.toml`, `make deny`, CI `cargo-deny` job, `bzip2-1.0.6` allowance, `digest` single-generation ban                                                    | Every dependency added here must pass it                              |
  | #215  | #404                 | Proof-cost guidance for Verus and Kani                                                                                                                    | None                                                                  |
  | #216  | #442                 | `PartialState::orphaned_cache_key` removed                                                                                                                | Observation below resolved                                            |
  | #217  | #452                 | `CleanupFailure` retains the phase error; `src/error.rs` became `src/error/`                                                                              | Error paths moved; Stage A inherits it                                |
  | #394  | #498                 | `docs/formal-verification-ledger.md`, with a maintenance rule that every new proof gets a row in the same change                                          | M7 and M10 must add ledger rows                                       |
  | #396  | #474                 | `tools/kani/harnesses.toml` manifest, `kani-suite` checker, `kani-pr.yml` with no `paths` filter                                                          | Harness registration changed; `kani` is still not a required check    |

  Two facts did **not** change and still matter. The live
  `main-required-checks` ruleset requires only `build-test` and `verus-proofs`
  (checked through the rulesets API on 2026-12-10), so a Kani failure does not
  block a merge; the `kani-pr.yml` header records enforcement as pending an
  administrator action. And `SourceSpec.checksum` is still `Option<Checksum>`
  with both constructors setting `None`, so Stage A's M4 is untouched by the
  rebase. Impact: Stage 0 is complete; Stage B starts from an inhabited
  `Checksum`, a delivered `StagingLock`, and the Kani and ledger tooling the
  observations below describe.

- Observation (superseded 2026-11-11): the first draft found that
  `sha2 0.10` cannot serialize hasher midstate, and adopted chunked digests in
  response. Two things have since changed. First, `main` resolves `sha2 0.11.0`,
  `digest 0.11.3`, and `crypto-common 0.2.2`. The dependency path is
  `rstest-bdd -> rust-embed -> rust-embed-utils -> sha2`: `rstest-bdd 0.6.0`
  declares `rust-embed` directly, so the chain does not require `i18n-embed`.
  (`i18n-embed` is also a dependent of `rust-embed`, so both paths exist in the
  resolved graph, but neither is a production path for
  `chutoro-bench-datasets`; the current reachability is dev-only.)
  `sha2::Sha256` implements `SerializableState` there
  (`sha2-0.11.0/src/block_api.rs:103`, exposed on the buffered `Sha256` by
  `digest::buffer_fixed!`). Second, re-reading the chunked design exposed a
  latent flaw: per-chunk digests cannot be combined into the whole-artefact
  SHA-256 that a manifest pins, so under `sha2 0.10` the chunked design would
  still have needed a full prefix re-read on every cross-process resume.
  Impact: the 2026-11-11 revision replaced chunked digests with a persisted
  hasher midstate; the 2026-11-21 revision retired that too, in favour of
  re-hashing a resumed partial before publication. See the Decision log. Issue
  #210 records the original finding.
- Observation: the serialized state of the buffered `sha2::Sha256` is 104
  bytes under the locked dependencies, not 40. Evidence: `Sha256VarCore` has
  `SerializedStateSize = U40` (`sha2-0.11.0/src/block_api.rs:104`), but the
  public `Sha256` is a `digest::buffer_fixed!` wrapper whose size is the core
  state plus `block_buffer::SerializedBufferSize<U64, Eager>`
  (`digest-0.11.3/src/buffer_macros/fixed.rs:429-435`), and `Eager` adds
  `Overhead = U0` (`block-buffer-0.12.1/src/sealed.rs:36`): 40 + 64 = 104.
  Reported in review of #199. Impact: none now, because the checkpoint was
  retired; recorded so that any future reintroduction uses
  `SerializedState<Sha256>` from the trait rather than a hard-coded array
  length.
- Observation: `cap-std` has no file locking. Evidence: `cap-std 4.0.3`
  (the resolved version, re-checked 2026-11-11; `3.4.5` behaved identically)
  exposes only `into_std()` and `as_fd()` on `cap_std::fs::File`; there is no
  `lock` or `try_lock`. Impact: the obvious `std::fs::File::lock` route is
  unavailable, because `into_std()` returns the `std::fs::File` that Whitaker
  bans in this crate. Locking goes through `rustix::fs::flock` on the borrowed
  file descriptor. `rustix` was already in the lockfile via `cap-primitives`,
  so this adds no new package. Resolved 2026-12-10: #447 (issue #211)
  implemented exactly this as `transfer::StagingLock` under ADR-0009; the
  lockfile now resolves `rustix 1.1.6`.
- Observation: every upstream this project actually uses honours HTTP range
  requests, with strong validators and no content coding. Evidence: probes on
  2026-08-16 against `ann-benchmarks.com/sift-128-euclidean.hdf5`,
  `ann-benchmarks.com/glove-200-angular.hdf5`, and the in-repo MNIST mirror
  `storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz` all
  returned `206 Partial Content` with a correct `Content-Range`,
  `Accept-Ranges: bytes`, a strong `ETag` (no `W/` prefix), and no
  `Content-Encoding`. Impact: resume has a working primary path on real
  sources, not merely a fallback. The ANN-Benchmarks ETags carry an S3
  multipart suffix (`-63`, `-115`); they are still syntactically strong, so
  `If-Range` is valid, but they are not digests of content and must not be
  treated as such.
- Observation (superseded 2026-12-10, except for its last sentence: since
  #474 (issue #396) `kani-pr.yml` has no `paths` filter and runs on every pull
  request to `main`, harnesses are registered in `tools/kani/harnesses.toml`
  and the `tools/kani/kani.mk` selectors, and `verus-proofs` is at
  `.github/workflows/ci.yml:404`; the ruleset still requires only `build-test`
  and `verus-proofs`): `make verus` is a blocking pull-request gate on every
  pull request, while `make kani` gates only pull requests that touch a fixed
  path list. Evidence: `.github/workflows/ci.yml:255` defines a `verus-proofs`
  job running `make verus` with no path filter. Issue #202 is closed:
  `.github/workflows/kani-pr.yml` now runs `make kani` on pull requests, but its
  `paths` filter covers `chutoro-core` HNSW and MST code, the dense SIMD
  provider, `**/kani_*.rs`, the `Makefile`, and the root manifests — not
  `chutoro-bench-datasets/**`. `make kani-full` runs nightly on `ref: main`
  (`.github/workflows/nightly-kani.yml:77`) and names only the `chutoro-core`
  and `chutoro-providers-dense` packages. Impact: every Verus proof adds
  latency to every pull request, so the bar for adding one is higher than for a
  Kani harness. The Kani harnesses this plan adds run on no pull request unless
  the plan also widens the `Kani PR` path filter and the `kani-full` package
  list; Stage B does both (see Validation and acceptance). Even then they do
  not *gate* a merge: per issue #396, the live `main` ruleset requires only
  `build-test` and `verus-proofs`, not the `kani` job. See also issue #215.
- Observation (fixed on `main` by #442): `PartialState::orphaned_cache_key` was
  structurally always `None`. Evidence: `PartialState::new` hardcoded it
  (`src/newtypes/keys.rs:169-174` at `e4b1c6f`) and `cleanup_after_error` was
  its only production caller (`src/driver.rs:140`); two test call sites in
  `tests/recipe_lifecycle.rs` also went through `new`. Impact: it read as
  populated and was a trap. Issue #216 was fixed on `main`; this plan does not
  extend `PartialState`, and Stage B inherits the corrected type.

## Decision log

Entries that govern Stage B are recorded here, including those taken for the
whole milestone where they decide something Stage B ships. The Stage A entries
are recorded in [its plan](10-1-2-stage-a-integrity-domain.md); entries that
govern only the archive work are recorded in
[Stage C](10-1-2-stage-c-archives.md). The entries below are reproduced in the
sibling plans they also govern, so each plan can be read alone.

- Decision (2026-12-14, Stage A, binding on Stage B): `verify_file` returns
  `Result<(), RecipeError>`, not `Result<(), IntegrityFailure>`. Rationale:
  reading a staged partial can fail for reasons unrelated to integrity, and
  under Stage B's trust model a transient disk fault reported as a
  `DigestMismatch` would burn the single clean restart and then wedge. A read
  failure is `RecipeError::Port`; a true mismatch is
  `RecipeError::Integrity`/`DigestMismatch`. Date/Author: 2026-12-14,
  implementing agent. Stage B's clean-restart budget depends on this split; see
  [Stage A](10-1-2-stage-a-integrity-domain.md)
  for the full entry.

- Decision (2026-12-14, split): split the single 10.1.2 ExecPlan into three
  per-stage plan documents, one per pull request. Rationale: a downstream
  readiness contract assesses each pull request against the whole of its own
  plan, and an undivided three-stage plan gives the Stage A pull request no
  gap-free plan to be assessed against. Each stage is already independently
  reviewable and gated, as the 2026-08-16 three-pull-request decision records,
  so giving each its own document changes no delivery boundary. Date/Author:
  2026-12-14, documentation agent, on the plan author's instruction.

- Decision: add streaming ports rather than widen `Fetcher`.
  Rationale: `Fetcher::fetch_bytes` returns an owned `Bytes` capped by
  `max_bytes`. Widening it to stream would break every existing implementor and
  both `trybuild` fixtures, and `Fetcher` remains the right shape for small
  whole artefacts and for `file://` sources. `RangeFetcher` could subsume
  `Fetcher`; the reverse is false. They are kept apart on materialization
  strategy, not on ranges. Date/Author: 2026-08-16, plan author.
- Decision: keep `RangeFetcher` and `PartialStore` as separate ports rather
  than one `ResumableTransfer`. Rationale: the copy loop between them is the
  *tee* — it feeds the digest, the staging slot, and the budget meter in one
  pass. Folding the ports together moves that loop into infrastructure and
  takes the resume decision with it, at which point `decide_resume` becomes a
  pure function nothing is obliged to consult and the Kani harness proves
  things about code off the critical path. The split is what keeps the
  verification load-bearing. They also differ in failure class, feature gate,
  and test double. Date/Author: 2026-08-16, plan author, after design review.
- Decision: HTTP protocol types do not enter the domain layer. The adapter
  classifies a ranged read into a transport-neutral `RangeOutcome` (`Full`,
  `Partial`, `NotSatisfiable`, `Unmodified`); the domain parses header *values*
  such as `Content-Range` but never branches on a status code. Rationale:
  roadmap 10.1.4 adds `object_store` adapters. S3 has ETags and byte ranges but
  no `Accept-Ranges` header and no numeric `416`. With `status: u16` in the
  port contract, every non-HTTP adapter would fabricate a status code for the
  domain to branch on. Three reviewers reached this independently.
  `SourceUrl::parse` already accepts `s3://` and `file://`, so the crate has
  committed to non-HTTP sources at the type level already. Date/Author:
  2026-08-16, plan author, after design review.
- Decision: keep the 32-byte `RecipeError` budget and box one struct pointer
  per domain, rather than raising the assertion. Rationale:
  `clippy::result_large_err` defaults to a 128-byte threshold and `clippy.toml`
  does not override it, so the existing 32-byte assertion is a self-imposed
  constraint four times stricter than the denied lint. That makes keeping it a
  free choice. `TransferFailure` and `ArchiveFailure` are each one boxed
  pointer, so adding variants to either costs no `RecipeError` headroom, and
  second-tier `<= 128` assertions on each sub-enum bound the headroom rather
  than leaving it unmeasured. Date/Author: 2026-08-16, plan author, after
  design review.
- Decision (supersedes both the 2026-08-16 chunked-digest decision and the
  2026-11-11 checkpointed-midstate decision): no hash state crosses an
  interruption. An uninterrupted transfer streams every byte through a
  `DigestSink` as it is written and verifies the result on completion. A
  transfer that resumed from a non-zero durable offset — in this process or a
  later one — discards streaming continuity and, after the final fsync,
  re-hashes the complete staged file from offset zero through a fresh read
  handle, publishing only on a match. The advisory lock is held from that
  re-hash through the publishing rename, so nothing this crate controls can
  change the file between verification and publication. Rationale: review of
  #199 pointed out that a successfully deserialized midstate proves only what
  the process once hashed, not what the staged file now contains, and an
  advisory lock cannot enforce a boundary against other writers or storage
  faults. Once the re-hash exists, a persisted checkpoint saves nothing — the
  resumed path reads the file once either way — while adding a dependency on
  the unstable `crypto_common::hazmat` encoding and a sidecar field. Total
  extra I/O is one linear pass per resumed artefact, regardless of the number
  of resumes, so the quadratic cost that started this line of design is still
  avoided. The 104-byte state-size correction from the same review is recorded
  under Surprises & discoveries. The retrieval design's §7.13 "per-shard
  checksum manifests" and §9 sharded object keys concern sharded artefacts in
  object storage, owned by 10.1.3 and 10.1.4, and are not met or blocked by
  this choice. Date/Author: 2026-11-21, plan author, after review of #199.
- Decision: reject per-chunk staging digests, and close issue #210 as
  answered by the trust boundary above rather than by a chunked sidecar. #210's
  proposal descends from the 2026-08-16 chunked-digest decision committed in
  `cfb4354`, which used 8 MiB chunks; that design was superseded by the
  2026-11-11 checkpointed-midstate revision, which the 2026-11-21
  trust-boundary revision then superseded. The decision is recorded in
  [ADR 0011](../adrs/adr-0011-resumable-download-verification-trust-model.md).
  It is delivered with the main-line documentation for #210. Rationale: #210 is
  right that `sha2 0.10` cannot serialize hasher midstate, and right that the
  resulting quadratic re-read is unacceptable. Its premise about the lockfile
  is out of date (see the dependency observation under Surprises & discoveries)
  and its proposed fix does not buy what it claims. A locally generated chunk
  digest is computed from bytes this process wrote; it authenticates nothing
  against the pinned whole-file SHA-256, and cannot be combined into it, so it
  adds a second weaker trust root beside the pin without removing the need for
  a final whole-file verification. Final verification therefore still reads the
  whole file, and the chunk vector would only add sidecar state, locking
  granularity, and the risk that a truncated chunk vector is mistaken for a
  complete one. The bound that matters is already linear: uninterrupted
  transfers stream their digest and perform no read-back at all, and a resumed
  transfer reads back the bytes each verification attempt consumes — a full
  `expected_size` pass when the attempt completes, and only its partial read
  when an interruption abandons it — after the final byte is durable and before
  the publishing rename, independent of how many transfer resumes occurred. An
  interruption during verification abandons that pass and starts a fresh one.
  The one permitted clean restart after a mismatch adds one further transfer
  plus either one streaming hash, when the restart completes uninterrupted, or
  one full read-back pass of `expected_size` bytes, when the restart is itself
  interrupted and resumed. The spent restart is recorded as a `clean_restarts`
  counter in the staging sidecar so a downloader recreated after an interrupted
  restart cannot spend a second one. Large single-object retries are addressed
  where they belong, by separately pinned source shards and published per-shard
  manifests under 10.1.3 and 10.3.13, and by multipart object-store uploads
  under 10.1.4. Every assembled artefact is still verified against the pinned
  whole-file SHA-256 before use: per-shard pins cannot detect shards assembled
  in the wrong order, and suffice only when the shards are consumed as separate
  artefacts under a manifest that defines their order. Date/Author: 2026-11-23,
  plan author, after triage of #210.
- Alternatives deferred: `crypto_common::hazmat::SerializableState`. The
  locked `sha2 0.11.0` does provide it, so a persisted midstate is buildable
  today; it is deferred, not impossible. Three caveats keep it out of this
  milestone. First, trust: a deserialized midstate describes bytes hashed in
  the past, not the staged file's current contents, so it cannot replace the
  read-back unless the pinned prefix is treated as trusted cache input, which
  weakens the rule above. Second, sensitivity: the trait carries an explicit
  security warning that serialized state may contain sensitive data
  (`crypto-common 0.2.2`, `hazmat::SerializableState`), so a sidecar holding it
  inherits a data-handling obligation the rest of the sidecar does not. Third,
  compatibility: the documented stability guarantee is only across `0.x.y`
  patch releases of one minor line, so a `sha2` minor bump may invalidate every
  staged checkpoint and must be handled as a restart rather than a decode
  failure. Revisit only when both of the following hold: a material measured
  read-back cost is demonstrated on supported hardware, and an ADR accepts the
  weaker local-cache trust rule. Date/Author: 2026-11-23, plan author, after
  triage of #210.
- Decision (2026-12-10): reuse `main`'s integrity and locking code where it
  stands instead of re-creating the plan's original layout. `Checksum` and
  `DigestAlgorithm` stay in `src/newtypes/checksum.rs`, `IntegrityFailure`
  stays in `src/error/payloads.rs`, and the staging lock stays
  `transfer::StagingLock`. Rationale: moving merged public types would churn
  their compile-fail fixtures and doctests for no behavioural gain, and
  ADR-0009 is already the normative reference for the lock. Date/Author:
  2026-12-10, plan author.
- Decision: no `backon` dependency. The retry loop is written in-crate over the
  pure `RetrySchedule` plus the `Sleeper` and `JitterSource` ports. Rationale:
  with a property-tested pure schedule function and injected sleep and jitter
  already required for determinism, `backon` contributes a `for` loop while
  creating a seam where two scheduling vocabularies must be reconciled in
  review. Date/Author: 2026-08-16, plan author, after design review.
- Decision: one Verus proof, on the jitter arithmetic — not on the resume
  sequence, and not on entry-path containment. Rationale: AGENTS.md requires a
  proof be substantive rather than a restatement of the assumed property. An
  entry-path containment lemma would prove a theorem about a handwritten model
  of `Path::join`, which Verus does not model, having assumed the very
  sanitizer under test; and it aims at the wrong bug class, since the recent
  tar advisories are parser differentials that occur *before* a component
  sequence exists. A resume-sequence lemma would rigorously prove the easy
  induction step while *assuming* the `Content-Range` parser where all the risk
  lives, and the realistic bugs (append before offset check, sidecar and file
  disagreeing after a crash) live in an adapter Verus never sees. The jitter
  bound is different: `(sample as u128 * span as u128) >> 64 <= span` is
  nonlinear, unbounded in both operands, cannot be exhaustively sampled by
  proptest, and is infeasible for Kani over a 2^64 × 2^64 space. It exists only
  because the workspace denies `float_arithmetic` and
  `integer_division_remainder_used`, forcing an unusual implementation, and if
  it is wrong the delay exceeds `max_delay` or overflows. It is small, stable,
  and will not drift. Date/Author: 2026-08-16, plan author, after design review.
- Decision: replace the dropped resume Verus proof with a proptest state
  machine over attempt *sequences*. Rationale: it drives the real
  `decide_resume` and `accept_response` rather than a transcription, it shrinks
  failures, and it runs in `make test` on every pull request. Verus proofs under
  `verus/` are standalone transcriptions with no build-level tie to `src/`, so
  drift is invisible to continuous integration; the resume machine must absorb
  `object_store` in 10.1.4 and lockfiles in 10.1.5 and would desynchronize
  quickly. Date/Author: 2026-08-16, plan author, after design review.
- Decision: deliver 10.1.2 as three sequential pull requests under one roadmap
  checkbox. Rationale: roadmap 10.1.1 was roughly a third of this scope with no
  new dependencies, no network, and one property test, and it consumed nine
  milestones and eleven CodeRabbit rounds. A single 4,000-line pull request is
  not reviewable. There is precedent for staging inside one checkbox.
  Date/Author: 2026-08-16, plan author, after design review. This decision is
  the reason this plan is split per pull request; see the 2026-12-14 split
  entry above.
- Decision: leave the ad-hoc MNIST downloader in
  `chutoro-benches/src/source/mnist/mod.rs` alone. Rationale: roadmap 10.3.2
  already owns "MNIST digits: implement pinned IDX fetch + checksum
  validation". Migrating now would touch a crate with a divergent lint
  configuration that is excluded from `no_std_fs_operations`, and would perturb
  benchmark baselines inside a milestone that is already large. Recorded so the
  duplication is deliberate and visible. Date/Author: 2026-08-16, plan author.

## Outcomes & retrospective

To be completed at each stage boundary and at M16. Compare the delivered
surface against `Purpose / big picture`, and record what would be done
differently. Stage B's boundary is M11; the milestone-wide retrospective is
recorded at M16 in [Stage C](10-1-2-stage-c-archives.md).

## Context and orientation

You are working in a Rust workspace called `chutoro`, a clustering library. The
crate this plan changes is `chutoro-bench-datasets`, which prepares datasets
used to benchmark the clustering pipeline. It is `publish = false`. No other
crate depends on it in production; `chutoro-compile-contracts` takes it as a
dev-dependency for its `trybuild` fixtures.

Some vocabulary, defined before use.

A **port** is a Rust trait describing something the crate needs from the
outside world (reading bytes, writing files). An **adapter** is a concrete
implementation of a port. **Domain** code is pure logic that depends on
neither. This separation is called *hexagonal architecture*; the rule is that
dependencies point inward, so domain code never mentions an adapter.

A **recipe** is one dataset's preparation procedure. `DatasetRecipe`
(`chutoro-bench-datasets/src/recipe.rs`) has four ordered phases — `fetch`,
`validate`, `prepare`, `publish` — where each phase's output type is the next
phase's input, so a caller cannot publish unvalidated bytes. `run_recipe`
(`src/driver.rs`) executes them in order and calls `cleanup` on failure.

**Pinning** means recording, in the repository, exactly which bytes a URL is
expected to yield — here, a SHA-256 digest and a byte length. Stage A delivered
the pin type and the verification routine; Stage B supplies the network bytes
to verify.

**Resuming** means asking a server for only the part of a file you do not yet
have, using an HTTP range request. This stage is the resume implementation.

### What exists today

At `main` `832e7bfb`, `chutoro-bench-datasets/src/` contains: `lib.rs`
(re-exports), `recipe.rs` (the `DatasetRecipe` trait), `driver.rs`
(`run_recipe`), `context.rs` (`RecipeContext`, holding `&dyn Fetcher`,
`&dyn Storage`, `&dyn Publisher`), `error/` (`mod.rs` with `RecipeError` and
the 32-byte assertion, `payloads.rs` with `IntegrityFailure` and the other
boxed payloads, `cleanup_failure.rs` with `CleanupFailure`), `info.rs`
(`DatasetInfo`), `published.rs` (the sealed `PublishedArtefact` trait),
`newtypes/` (`RecipeId`, `RecipeVersion`, `SourceUrl`, `SourceSpec`, the opaque
`CacheKey` and `ObjectKey`, `ManifestDigest`, `Phase`, `PortName`,
`PartialState`, and `checksum.rs` with `DigestAlgorithm` and `Checksum`),
`ports/` (the three port traits), `testing/` (in-memory and filesystem test
doubles, behind the `testing` feature), and `transfer/` (`StagingLock`,
`LockPolicy`, and the platform `flock` shim, behind the `http` feature).

The crate's features on `main` are `http = ["dep:cap-std", "dep:rustix"]` and
`testing = ["dep:cap-std"]`. Its dependencies are `bytes`, `camino`, `cap-std`
(optional), `thiserror`, `tracing`, and `rustix` (optional, scoped to
`cfg(not(windows))`). There is no `sha2` on `main`; Stage A added it, along with
`src/integrity/` and the `Integrity` newtype. Stage B adds `ureq` to the
`http` feature and `metrics` behind its own feature, and adds `src/transfer/`
domain, adapter, and driver modules beside the existing `lock.rs`.

What 10.1.1 deliberately left for this milestone, and what of it Stage B
delivers: there is no streaming fetch path, so `Fetcher::fetch_bytes` remains
the only way to get bytes and it materializes the whole response in memory.
There is no staging slot, no sidecar, no sweep, no free-space preflight, and no
metrics. The one piece of Stage B already delivered is `transfer::StagingLock`
(#447), whose wiring into `PartialSlot` is M8. ADR-0004 still records that
archive extraction is deferred; Stage C amends that ADR.

### Relevant documentation to consult while implementing

- `docs/benchmark-dataset-retrieval.md`, especially §3.2 (this item's source of
  truth), §3.2.1 (the upstream range-support evidence), §3.2.2 (the
  resume-safety requirements), §5 (the cost model), §7.13 (DEEP1B), and §9 (key
  risks).
- `docs/adrs/adr-0009-staging-lock-via-rustix-flock.md` (the staging lock and
  its corrections to this plan) and
  `docs/adrs/adr-0011-resumable-download-verification-trust-model.md` (the
  resume and verification trust model Stage B implements).
- `docs/formal-verification-ledger.md` and its maintenance rule, and
  `tools/kani/harnesses.toml`, before adding any Kani harness or Verus root.
- `docs/chutoro-design.md` for project-wide design conventions.
- `docs/property-testing-design.md` §6.2 for property-test layout conventions,
  and Appendix A for how Verus candidates are framed here.
- `docs/rust-testing-with-rstest-fixtures.md` and
  `docs/rust-doctest-dry-guide.md` for test and doctest conventions.
- `docs/reliable-testing-in-rust-via-dependency-injection.md` for the injected
  clock and environment pattern that `Sleeper` and `JitterSource` follow.
- `docs/complexity-antipatterns-and-refactoring-strategies.md` before
  extracting helpers.
- `docs/developers-guide.md` §"Benchmark dataset recipes" and §"Verus proofs".
- `docs/documentation-style-guide.md` for the ADR template and Markdown rules.
- `AGENTS.md` for code style, the abstraction and port policy, error handling,
  and observability.

### Relevant skills to keep loaded while implementing

- `leta` for code navigation; prefer it to grep for symbol lookup.
- `rust-router` to route to the narrower Rust skills.
- `rust-types-and-apis` for the ports, the sealed and unforgeable types, and
  trait object safety.
- `rust-errors` for the boxed sub-enum design and failure classification.
- `rust-unit-testing` for rstest fixtures and assertion shape.
- `hexagonal-architecture` for the port and adapter boundaries.
- `proptest` for the property suites and the resume sequence state machine.
- `kani` for the `decide_resume` harness.
- `verus` for the single arithmetic proof.
- `nextest` when a test approaches the slow-timeout.
- `execplans` for this document's envelope.
- `commit-message` and `pr-creation` at the stage boundary.

## Plan of work

The milestone is delivered in four stages; this document is the second. Stage 0
(M1) and Stage A are delivered, and Stage C follows in
[its plan](10-1-2-stage-c-archives.md). Each stage ends with `make check-fmt`,
`make lint`, `make test`, then `coderabbit review --agent`, then a commit, then
a pull request. Do not begin a stage until the previous stage's gates are green.

### Stage B: transfer (M6, M7, M8, M9, M10, M11)

The risky stage. Domain first, adapters second, wiring third.

#### Domain

`src/transfer/`, all pure and all property-testable:

`resume.rs` holds `ResumeContext`, `ResumeDecision`, and `decide_resume`. The
rules, each traceable to RFC 9110 and each stated in the module's `//!` comment
with its section number, because a reader without the citation will delete them
as missed optimizations:

- `Accept-Ranges` is advisory (§14.3, "A client MUST NOT assume…"), so resume
  is never gated on it and the whole-representation fallback is always handled.
- No strong validator means `StartFresh`, always. §13.1.5 forbids a weak
  validator in `If-Range`. Resuming without a validator is how a corrupt file
  gets built silently.
- A `Full` outcome in reply to a ranged read means the server ignored the range
  or the representation changed (§14.2, §13.1.5): truncate to zero and rewrite.
  **This is the normal path, not an error** — it reads like a bug to anyone who
  has not read the RFC, so say so in the comment. It does **not** consume
  `clean_restarts`, which is reserved for a full-length digest mismatch. Its
  durable order is the reverse of the clean restart's: atomically set the
  sidecar to `durable_offset = 0` and the current representation's validator
  (or clear it when the response carries none) and fsync it, then truncate and
  fsync the data, then stream from zero. Resetting the offset first means the
  data file is never shorter than the recorded offset, so a crash between the
  steps recovers as a zero-offset transfer rather than as a truncated slot. A
  later mismatch after a completed fallback still earns the one clean restart.
- `NotSatisfiable` carries a remote total; if it equals the staged length the
  artefact is already whole, otherwise discard and restart (§15.5.17).
- Any content coding disables resume for that URL, because §14.1.2 makes range
  offsets refer to the *encoded* octet stream and on-the-fly compression is not
  byte-stable across requests.
- Any difference between the sidecar's recorded expectation and the current pin
  yields `DiscardAndRestart(ExpectationChanged)`.
- After K attempts adding zero bytes, `DiscardAndRestart(NoProgress)`; if a
  fresh attempt also stalls, terminal.

`response.rs` parses `Content-Range` *values* and enforces §14.4's invalidity
rules (last < first, or complete-length <= last, is invalid and must never be
recombined). It never sees a status code.

`backoff.rs` holds `RetryPolicy` and
`delay_for_attempt(policy, attempt, sample) -> Duration`. Exponential growth is
`base_millis << min(attempt, shift_cap)`, saturating, clamped to `max_delay`.
Jitter is multiply-shift, `(sample as u128 * span as u128) >> 64`, because
`integer_division_remainder_used` forbids the usual modulo and
`float_arithmetic` forbids the usual float. The retry budget counts **attempts
since forward progress**, not total attempts: an 11-hour transfer expects
roughly 11 drops, and a flat 5-attempt budget would kill it at hour 5.

`classify.rs` maps failures to `RetryClass`. `ENOSPC`, permission denied, and
TLS certificate expiry are terminal — retrying an expired certificate burns the
whole schedule waiting for time to run backwards.

#### Verus

M7 contributes `verus/download_backoff.rs`, which proves the jitter bound and
the saturation property. Register it in `VERUS_PROOF_FILES` in the `Makefile`
(at `832e7bfb`, `Makefile:146-148` lists `verus/edge_harvest_proofs.rs`,
`verus/session_core_distance.rs`, and `verus/session_refresh.rs`; Verus accepts
one root file per invocation and `rust-prover-tools` runs them in order) — note
that `edge_harvest_extract.rs` and `edge_harvest_ordering.rs` are *not* listed
there because they are pulled in as `mod` declarations, so getting this wrong
means the proof silently never runs. Use `by(nonlinear_arith)` for the
multiply-shift bound; start with `#![auto]` triggers and read the note Verus
prints, per the developers' guide.

A standalone Verus proof cannot fail when production code drifts (issue #394).
Tie it to the shipped function in two ways. First, keep the production
`jitter_offset(sample: u64, span: u64) -> u64` a single expression,
`((u128::from(sample) * u128::from(span)) >> 64)` narrowed to `u64`, with a doc
comment naming `verus/download_backoff.rs` as its proof. Second, add an rstest
case table that calls the production function at the proof's boundary points
(`sample` and `span` each in `{0, 1, u64::MAX}`) and a proptest over arbitrary
pairs, both asserting `jitter_offset(sample, span) <= span`. #394 is closed:
`docs/formal-verification-ledger.md` exists, and its maintenance rule requires
a row for every new default Verus root **in the same change**. Add the row to
its "Verus proofs" section, recording the production symbol, the model symbol,
the representation relation, the assumptions, the domain, the CI route, the
connecting test, and the evidence class. The ledger contract test fails on a
missing row.

#### Adapters

`src/transfer/adapters/`, not a top-level `adapters/` directory — AGENTS.md
says group by feature, not layer, and nothing here is shared between features:

`http.rs` implements `RangeFetcher` over `ureq`. Build it
`default-features = false, features = ["rustls", "platform-verifier"]`: the
`gzip` feature decodes based on the response's content coding *regardless* of
what was requested, which would silently corrupt a resumed file. Configure
`.http_status_as_error(false)` so `416` and the whole-representation fallback
arrive as inspectable responses. Set an explicit read timeout and connect
timeout — all `ureq` timeouts default to `None`, and a missing read timeout is
how the truncation test becomes a 60-second hang. Pin this configuration with a
test against the scripted server, not a comment.

`staging.rs` implements `PartialStore` and the RAII `PartialSlot`. The staging
file is named by **expected digest**, so two incompatible partials cannot
collide. The sidecar records
`{url, expected_digest, expected_size, validator, durable_offset,
clean_restarts, transition, created_at, last_progress_at}`.
It deliberately carries no hash state: see the trust boundary below. The
`clean_restarts` counter and the `transition` marker (`None` or `CleanRestart`)
are durable and survive downloader recreation, so the one-restart limit holds
across processes without mistaking an unrelated short file for an interrupted
restart.

Three durability invariants, all load-bearing:

1. Write ordering is data, then fsync data, then sidecar via atomic
   temp-and-rename, then fsync the directory. The sidecar records the last
   **durable** offset and deliberately lags the file.
2. Because the sidecar lags, the staged file's length is greater than or equal
   to the recorded offset. Resume must `set_len(recorded_offset)` **before**
   appending, or a partially written tail is silently incorporated. This is the
   single most important line in the feature.
3. The clean restart records intent **first**: atomically set the sidecar's
   `transition` to `CleanRestart` and fsync it. Then truncate and fsync the
   staged data. Then atomically set `durable_offset = 0`, `clean_restarts + 1`,
   the current validator, and `transition = None`, and continue from zero.
   Recording intent before the data shrinks is what lets a recreated downloader
   distinguish an interrupted restart from an unrelated short file. Recovery
   applies step 3 in full when it sees `transition = CleanRestart`, spending
   the restart even if no byte had been rewritten. When it sees
   `transition = None` and `staged_len < durable_offset`, the slot was
   shortened without recorded intent: that is local corruption or tampering, so
   it discards the prefix without spending the budget and streams fresh. A
   later full-length mismatch can still use the one clean restart. Recording
   the validator is load-bearing, because a restart is usually earned by an
   expectation change that includes a validator change; a stale value would
   make a later non-zero resume reject a prefix written under the current
   representation. A mismatch with the counter already at one is fatal even
   when the restart was interrupted.

The trust boundary: bytes hashed in-process as they are written are trusted;
bytes read back from disk after an interruption are not. A transfer that starts
from `durable_offset > 0` therefore never verifies with its streaming digest.
Resume itself re-hashes no prefix: it truncates the staged file to
`durable_offset` and validates the sidecar's recorded validator. After the
final data fsync the transfer re-hashes the whole staged file with
`verify_file`, under the advisory lock held by the current attempt. That lock
spans one attempt on **both** paths: it is acquired before the attempt inspects
or modifies the slot, held from before the first staged byte, and released when
the attempt ends — after the publishing rename, after the discard, or on a
transient error that returns control to a retry loop. The next attempt
reacquires it; the operating system releases it if the process dies. Holding it
from the first write is what stops another cooperating writer from interleaving
between an uninterrupted transfer's streamed digest and its rename, a gap no
read-back would expose. A transfer resumed from a non-zero durable offset
therefore reads back the bytes its verification attempt consumes:
`expected_size` for a completed pass, and only the partial read for a pass
abandoned by an interruption. An uninterrupted transfer, and a restart that
streams again from offset zero and never later resumes from a non-zero offset,
read back nothing because their streaming digest is the verification. An
interruption before any non-zero offset becomes durable does not change that.
An interruption that lands during verification abandons that pass; the next
process starts a fresh pass from zero. A pass that completes its read and then
stops before the publishing rename is charged the same way: the staged file it
leaves is untrusted, so the replacement reads the whole file. The window the
budget refers to therefore runs from the first verification read to the
publishing rename, and a stop anywhere inside it costs at most one further
pass. A mismatch on a resumed transfer earns the existing single clean restart,
which adds one further transfer plus either one streaming hash, when the
restart completes uninterrupted, or one full read-back pass of `expected_size`
bytes, when the restart is itself interrupted and resumed from a non-zero
offset. The restart increments the durable `clean_restarts` counter; a mismatch
on that restart is fatal, even if the restart itself was interrupted and the
downloader recreated. Behavioural tests must cover: interrupt, corrupt one byte
in the staged prefix, resume — publication is refused with `IntegrityFailure`
and the clean restart then succeeds; a clean restart that streams from zero,
completes, and never later resumes — no read-back, asserted through the read
counter; a clean restart interrupted after some bytes become durable and then
resumed from that offset — `expected_size` read-back bytes on completion; a
crash after the `CleanRestart` marker is recorded but before truncation,
followed by recreation — the restart is spent, the offset resets to zero, the
current validator is recorded, and the transfer streams from zero; a crash
after truncation but before the closing sidecar update — step 3 is applied in
full and the transfer streams from zero; a verification pass that completes its
read but stops before the rename, followed by recreation — the next process
reads the whole staged file again and the total is charged as two passes; a
short staged file with no `transition` marker — the prefix is discarded, the
restart budget is not spent, and a later mismatch can still use the one clean
restart; a transient error inside a live process, followed by a retry — the
attempt releases the lock, the retry reacquires it, and a resumed retry still
pays exactly one read-back; an interrupted clean restart followed by recreation
and a further mismatch — publication is refused and no second restart is
granted; an interruption during verification followed by recreation — the next
attempt reads the whole staged file again; an uninterrupted transfer performs
no read-back; and at least two interruptions with the downloader recreated
between attempts, which must still produce one verification pass and one
read-back of `expected_size` bytes.

Locking reuses `transfer::StagingLock` (`src/transfer/lock.rs`), which #447
delivered under ADR-0009. It wraps non-blocking `rustix::fs::flock` with a
clock-free `LockPolicy`, a bounded retry, a contention warning, and a
process-wide registry against intra-process double acquisition. Do not write a
second lock. ADR-0009's "ExecPlan corrections" section binds this stage to
three rules, the first of which ADR-0011 amends:

- Lock lifetime. ADR-0009's correction says `PartialSlot` owns the
  `StagingLockGuard` for the slot's whole lifetime, dropping it only when the
  slot operation completes. ADR-0011, which M0 accepts, narrows that to one
  transfer attempt, and this plan follows ADR-0011: the attempt acquires the
  guard before it inspects or modifies the slot and holds it through resume,
  verification, and the publishing rename or the discard. When a transient
  error returns control to the retry loop, the attempt releases the guard, and
  the next attempt reacquires it before touching the slot. The trust boundary
  above and the retry tests already assume this lifetime. Stage C's
  documentation milestone (M15) amends ADR-0009's correction to match, so the
  two records stop disagreeing.
- `PartialStore::sweep` uses the same non-blocking policy and **skips** any
  slot whose lock it cannot take. It must never wait for a live writer, because
  the sweep runs automatically at the start of every download.
- The cache root must be a local filesystem, because advisory locks are
  unreliable on NFS and overlay mounts. The retrieval reference and the
  developers' guide already say so.

Free-space preflight uses `rustix::fs::fstatvfs` before a byte moves, failing
fast with a typed error instead of `ENOSPC` at hour six. `rustix` is already a
dependency of the `http` feature, so `fstatvfs` adds no package. The amount it
requires depends on the attempt: a resumed attempt needs
`size_bytes - staged_len` (the bytes still to fetch), while a fresh start or a
restart from zero needs the full `size_bytes`, because it discards any staged
bytes before writing. Checking the full size on a resume would spuriously fail
a download that is nearly complete on a nearly full disk.

`PartialStore::sweep(max_age)` removes aged staging pairs, orphaned sidecars,
and stale extraction temporaries, and is called **automatically at the start of
every download**, not as an opt-in command.

#### Wiring

M9 adds `RecipeContext::with_transfer(self, &TransferPorts) -> Self` and
`RecipeContext::transfer(&self) -> Option<&TransferPorts>`.
`RecipeContext::new` keeps its exact three-argument `const fn` signature, so
all eight existing call sites survive untouched. Without this step the ports
ship unreachable from `DatasetRecipe::fetch`, and both existing exemplar
recipes would continue to show new authors the in-memory path.

#### Tests

M10 adds `ScriptedHttpServer` under the `testing` feature in
`src/testing/http_server.rs`, on `std::net::TcpListener` with no new
dependency. Scriptable: honour range, ignore range, `416`, change the validator
mid-transfer, truncate the body mid-flight, and fail then succeed. Bind
`127.0.0.1:0`. Non-blocking accept with an explicit deadline, explicit
`shutdown(Both)`, a shutdown signal in `Drop`, and joined threads.

The resume sequence proptest drives a *sequence* of scripted outcomes through
the real `decide_resume` and `accept_response` against a model of the written
byte range, asserting the written set is exactly `[0, final_len)`. It also
counts every staged-file read, including reads the data-transfer path performs,
and asserts that resuming a transfer adds none. It asserts `0` for an
uninterrupted transfer and for a transfer that restarts from zero and never
later resumes, and, for a transfer resumed from a non-zero durable offset, the
sum of the bytes each verification attempt actually reads. It also asserts the
sum never exceeds `verification_attempts * expected_size`, and includes a stop
after a completed pass but before the rename, which must charge that pass plus
its replacement. An interruption inside the verification window restarts the
pass rather than resuming it, so the property bounds read-back by verification
attempts, not transfer resumes. This is what replaces the dropped Verus resume
proof, and unlike a proof it runs against the shipped code.

`chutoro-bench-datasets` is outside the `property-tests` workflow's `paths`
filter and suite matrix, so these properties run through `make test` only.
Adding the crate to `.github/workflows/property-tests.yml` belongs to this
stage's implementation, not the planning ticket.

The `decide_resume` Kani harness needs `ResumeContext` to be fixed-width plain
data: model the validator as `[u8; 32]` (a digest of the entity tag), never a
`String`, or the harness needs a bounded symbolic string and will time out.

No test may construct the production schedule with real sleeps: five attempts
at a 1-second base sleeps 31 seconds, one retry from the 60-second kill.
`JitterSource` must be deterministic in tests.

Observability: `metrics` is already in the lockfile and `chutoro-core` already
has the house pattern — an optional `metrics` feature, no global recorder,
`metrics-util`'s debugging recorder in dev-dependencies. Mirror it exactly.
Ship at minimum `dataset_download_resume_rejected_total{dataset, reason}` and
`dataset_download_bytes_total{dataset, kind}`; without them, a resume that
silently stops working is undetectable by construction. Labels must be closed
enums — never a URL, never an error string.

Stage B validation: gates green; the truncate-and-resume scenario passes; the
end-to-end scenario runs through `run_recipe`, not by calling the driver
directly.

## Concrete steps

Run everything from the repository root, on branch
`10-1-2-shared-download-primitives`. Capture every gate to a log, because the
terminal truncates long output:

```bash
LOG=/tmp/$ACTION-chutoro-$(git branch --show-current).out
```

Per-stage loop:

```bash
# Red: write the failing test first, then observe the failure.
cargo nextest run -p chutoro-bench-datasets --all-features \
  2>&1 | tee /tmp/red-chutoro-10-1-2-shared-download-primitives.out

# Green: minimal implementation, then the focused test.
cargo nextest run -p chutoro-bench-datasets --all-features \
  2>&1 | tee /tmp/green-chutoro-10-1-2-shared-download-primitives.out

# Gates, sequentially — never in parallel, the build cache depends on it.
# `set -o pipefail` (with `set -e`) is required so a failing gate's non-zero
# exit propagates through `tee` and stops the sequence instead of running on.
set -euo pipefail
make check-fmt 2>&1 | tee /tmp/check-fmt-chutoro-10-1-2-shared-download-primitives.out
make lint      2>&1 | tee /tmp/lint-chutoro-10-1-2-shared-download-primitives.out
make test      2>&1 | tee /tmp/test-chutoro-10-1-2-shared-download-primitives.out

# Architecture fitness: the domain must compile with no infrastructure. The
# archives feature belongs to Stage C; here only the features that exist.
cargo check -p chutoro-bench-datasets --no-default-features --lib
cargo check -p chutoro-bench-datasets --no-default-features --features http
cargo check -p chutoro-bench-datasets --no-default-features --features metrics

# Supply chain and docs.
make deny
make markdownlint
make nixie
mbake validate Makefile

coderabbit review --agent
```

Kani and Verus run outside `make test`:

```bash
make verus
cargo kani -p chutoro-bench-datasets --default-unwind 4 \
  --harness verify_decide_resume_is_total
```

Since #474 (issue #396), a Kani harness is registered in three places, all in
the same change as the `#[kani::proof]` declaration. The workflow-contract
suite fails on a partial edit.

1. `tools/kani/harnesses.toml`: one `[[harness]]` entry with
   `package = "chutoro-bench-datasets"`, the fully qualified `pretty_name` Kani
   prints, and an explicit `tier`. The harness here is small and bounded, so
   classify it `fast`.
2. `tools/kani/kani.mk`: a `kani` target line in the existing pattern,
   `$(KANI_SUITE) --manifest "$(KANI_MANIFEST)" --package
   chutoro-bench-datasets --scope fast -- $(KANI_ENV) $(CARGO) kani -p
   chutoro-bench-datasets --lib --default-unwind N --exact --harness <path>`,
   and a `kani-full` package line for `chutoro-bench-datasets`, because that
   target enumerates packages. The `kani_suite` checker requires a run to
   complete exactly the harnesses the manifest lists, so an empty or reduced
   run fails rather than passing.
3. `docs/formal-verification-ledger.md` "Kani harness ledger": one row per
   harness, under the maintenance rule quoted above.

The harness needs the `http` feature where its code lives behind it. Check that
the `kani -p chutoro-bench-datasets --lib` invocation enables it, or put the
pure domain module it verifies outside the feature gates, which the
no-default-features fitness function prefers anyway.

`.github/workflows/kani-pr.yml` now has no `paths` filter, so `make kani` runs
on every pull request to `main` and needs no path widening. It is still **not**
a merge gate: the live `main-required-checks` ruleset requires only
`build-test` and `verus-proofs`, and the workflow header records `kani`
enforcement as pending an administrator action. Until that changes, read the
`Kani PR` job result itself at each stage boundary rather than the overall
pull-request status, and record it in `Progress`.

Expected transcript shape at the Stage B boundary:

```plaintext
$ make test
    Starting NNN tests across MM binaries
        PASS [   0.030s] chutoro-bench-datasets transfer::resume_after_truncated_body
        PASS [   0.412s] chutoro-bench-datasets transfer::decide_resume_rejects_weak_validator
     Summary [   NN.NNNs] NNN tests run: NNN passed, 0 skipped
```

## Validation and acceptance

Acceptance is behavioural, not structural.

**Resume.** With the scripted server configured to send 4 KiB of an 8 KiB body
and then close the connection, the first attempt fails; the staging file holds
4 KiB; the sidecar records offset 4096 and the validator; the second attempt
issues a range request from 4096 with `If-Range`, receives the remainder, and
the assembled 8 KiB matches its pinned digest. With the server configured to
ignore the range and return the whole representation, the staged file is
truncated to zero and rewritten, and the result still verifies. With the server
configured to change its validator between attempts, the partial is discarded
and a fresh transfer starts.

**Reachability.** A recipe implemented in the test suite reaches
`download_verified` through `RecipeContext::transfer()` inside its `fetch`
phase, and the whole thing runs through `run_recipe`. This is the test that
proves the ports are not stranded.

**Fitness.**
`cargo check -p chutoro-bench-datasets --no-default-features --lib` succeeds,
and each single-feature check succeeds, proving no `#[cfg(feature = "http")]`
item references a type from a feature this stage has not enabled.

Quality criteria:

- Tests: `make test` passes with zero failures and zero warnings.
- Lint: `make check-fmt` and `make lint` exit 0. Clippy warnings are denied.
- Proofs: `make verus` exits 0; the `decide_resume` Kani harness passes under
  `make kani`.
- Mutation check: deliberately break one production rule — for example, make
  `decide_resume` return `ResumeFrom` when the validator did not match — and
  confirm a test fails with a meaningful message. Restore. A harness that
  survives a deliberate mutation is not testing what it claims.
- Supply chain: `make deny` exits 0.
- Docs: `make markdownlint` and `make nixie` exit 0.
- Network: no test contacts anything outside `127.0.0.1`.

## Idempotence and recovery

Every step is re-runnable. Gates are read-only except `make fmt`, which
rewrites formatting.

If Stage B goes wrong, `git restore` the affected files; nothing outside the
repository is mutated. The scripted server binds an ephemeral port and is torn
down in `Drop`, so a failed run leaves no listener. Tests write only to
`tempfile` directories.

If the Verus proof will not close, do **not** insert `assume` — a stray
`assume(false)` proves anything and is a soundness hole. Stop and escalate per
Tolerances.

If a property test fails, the minimal case is written to
`proptest-regressions/`; commit that file so the case is guarded against
regression.

Stage boundaries are the rollback points. Because each stage is its own pull
request, reverting Stage B does not disturb Stage A or Stage C.

## Artefacts and notes

Evidence captured during planning, retained because it settles design questions
that would otherwise be guesses.

Upstream range support, probed 2026-08-16:

```plaintext
### ANN-Benchmarks SIFT1M (hdf5)
  ranged GET status : 206
  content-range: bytes 100-199/525128288
  accept-ranges: bytes
  etag: "2bf1ef4c0c3e17031bd64980774eea09-63"
  content-encoding: <absent>
```

All three probed hosts (ANN-Benchmarks SIFT1M and GloVe-200, and the in-repo
MNIST mirror) returned the same shape: `206`, a correct `Content-Range`,
`Accept-Ranges: bytes`, a strong entity tag, and no content coding.

## Interfaces and dependencies

Dependencies to add to `chutoro-bench-datasets/Cargo.toml` for this stage. The
milestone list is exhaustive and pre-authorized; anything else requires
escalation. Stage A added `sha2`; Stage C adds the archive codecs and `tar`.
The feature table and dependency block below show only the Stage B additions
against `main`'s current manifest.

```toml
[features]
http       = ["dep:cap-std", "dep:rustix", "dep:ureq"]  # extends main's feature
metrics    = ["dep:metrics"]

[dependencies]
ureq    = { version = "3.5", default-features = false,
            features = ["rustls", "platform-verifier"], optional = true }
# rustix stays as main declared it: target-scoped to cfg(not(windows)),
# version "1.1.4", features ["fs"], optional (ADR-0009).
metrics = { version = "0.24", optional = true }
cap-std = { version = "4.0.3", optional = true, features = ["fs_utf8"] }
```

The `http` feature and its `cap-std` and `rustix` dependencies already exist on
`main` (#447); Stage B adds `ureq` to that feature rather than defining a new
one, and keeps `rustix` exactly as ADR-0009 specifies. `ureq 3.5` (resolving
3.5.2) and `rustls 0.23` already resolve in the lockfile through
`chutoro-benches`, so the HTTP path adds a feature rather than a package.
`metrics` is already in the lockfile through `chutoro-core`, so the
observability feature likewise adds no package. `cap-std 4.0.3` matches the
existing testing-only requirement.

Signatures below are the Stage B contract. Stage A's `Checksum`, `DigestSink`,
`verify_file`, `Integrity`, `IntegrityFailure`, `FailureClass`, and
`RecipeError::{class,is_retryable}` are defined in
[its plan](10-1-2-stage-a-integrity-domain.md) and are not repeated here.

```rust
// src/transfer/ports.rs
#[non_exhaustive]
pub enum RangeOutcome { Full, Partial, NotSatisfiable, Unmodified }

pub trait RangeFetcher: Send + Sync {
    fn open_range(&self, request: &RangeRequest)
        -> Result<RangeResponse<'_>, RecipeError>;
}

pub trait PartialStore: Send + Sync {
    fn acquire(&self, key: &CacheKey)
        -> Result<Box<dyn PartialSlot + '_>, RecipeError>;
    fn sweep(&self, max_age: std::time::Duration) -> Result<u64, RecipeError>;
}

pub trait PartialSlot: Send {
    fn staged_len(&self) -> Result<u64, RecipeError>;
    fn expectation(&self) -> Result<Option<StagedExpectation>, RecipeError>;
    fn reset(&self, len: u64, expectation: &StagedExpectation)
        -> Result<(), RecipeError>;
    fn append(&self, chunk: &[u8]) -> Result<(), RecipeError>;
    fn open_read(&self) -> Result<Box<dyn std::io::Read + '_>, RecipeError>;
    fn commit(self: Box<Self>, destination: &ObjectKey) -> Result<(), RecipeError>;
    fn discard(self: Box<Self>) -> Result<(), RecipeError>;
}

pub trait JitterSource: Send + Sync { fn sample(&self) -> u64; }
pub trait Sleeper: Send + Sync { fn sleep(&self, duration: std::time::Duration); }

// src/transfer/download.rs
pub fn download_verified(
    ports: &TransferPorts<'_>,
    request: &DownloadRequest,
) -> Result<DownloadOutcome, RecipeError>;

// src/context.rs — additive only; `new` keeps its exact signature.
impl<'a> RecipeContext<'a> {
    #[must_use]
    pub const fn with_transfer(self, ports: &'a TransferPorts<'a>) -> Self;
    #[must_use]
    pub const fn transfer(&self) -> Option<&'a TransferPorts<'a>>;
}
```

`JitterSource::sample` takes `&self`, not `&mut self`: `RecipeContext` holds
`&dyn` ports, and a `&mut self` method would force `&mut dyn` into the context
and collapse the shared-borrow design. Test doubles use interior mutability.

## Revision note

2026-12-14 (split into per-stage plans): this document was extracted from
`docs/execplans/10-1-2-shared-download-primitives.md`, which remains as an
index, so that the Stage B pull request is assessed against a complete plan of
its own. It carries M6 to M11, the transfer-domain design, the Verus proof, the
adapters, the wiring, the test suite, and every Decision-log and
Surprises-entry that governs the transfer work; milestone-wide entries are
reproduced in the sibling plans they also govern. No requirement was summarized
away. The original plan called the documentation and final-validation work
"Stage D"; in this split it is folded into Stage C's M15 and M16.

The revision history of the undivided plan, from its first draft on 2026-08-16
through the ninth revision on 2026-12-13, is preserved in
[Stage A](10-1-2-stage-a-integrity-domain.md#revision-note). The entries that
bear on this stage are: the 2026-11-23 seventh revision, which re-verified the
hash dependency, adopted the read-back bound, rejected chunk digests, and
extended the resume state machine to count read-back bytes; the 2026-11-21
sixth revision, which retired the checkpointed midstate in favour of re-hashing
under the lock; the 2026-11-11 third revision, which replaced chunked digests
with a checkpoint after finding `sha2 0.11` persists midstate; and the
2026-08-16 first draft, which split the work into three pull requests and
replaced the two proposed Verus proofs with one jitter proof plus a proptest
state machine over attempt sequences.
