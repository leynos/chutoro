# Execution plan (ExecPlan): roadmap 10.1.2 shared download primitives

This ExecPlan is a living document. The sections `Constraints`, `Tolerances`,
`Risks`, `Progress`, `Surprises & discoveries`, `Decision log`, and
`Outcomes & retrospective` must be kept up to date as work proceeds.

Status: APPROVED (2026-12-14 by the user; M0 complete, implementation beginning)

Roadmap item: 10.1.2. Requires 10.1.1 (complete). Blocks 10.1.3, 10.1.4,
10.1.5, and the whole of §10.3.

Baseline: `main` at `832e7bfb` (rebased 2026-12-13; previously `f8b48922` on
2026-12-10). Since the plan was drafted, the follow-up issues it raised landed
on `main` independently, delivering Stage 0 and parts of Stages A and B.
`Progress` marks what is already done, and "Context and orientation" describes
the tree as it now stands. Every file and line reference below is against that
baseline unless it is explicitly pinned to an older commit as history.

## Purpose / big picture

After this change, a benchmark dataset recipe can ask for a file from the
internet and get back bytes it is allowed to trust, without holding the whole
file in memory and without starting again from zero every time a connection
drops.

Concretely, three things become possible that are impossible today.

A recipe can declare a source with a pinned SHA-256 digest and a pinned byte
length, and the crate will refuse to hand over bytes that do not match. Today
`Checksum::parse` produces a real, validated value, since issue #208 landed
through pull request #439, but `SourceSpec.checksum` is still an `Option` that
both constructors set to `None` (a caller can assign a parsed value), the crate
computes no digest anywhere, and nothing refuses mismatched bytes. A recipe can
therefore *name* a digest but cannot have it enforced.

A recipe can download a multi-gigabyte artefact through a streaming port that
writes to disk as bytes arrive, resuming from where it stopped if the transfer
is interrupted. Today the only fetch path is
`Fetcher::fetch_bytes(&SourceUrl, max_bytes) -> Bytes`, which materializes the
entire response in memory. The largest dataset in the benchmark suite is DEEP1B
at 89 to 477 gibibytes.

A recipe can unpack a `.tar`, `.gz`, `.bz2`, or `.xz` archive into a
destination directory, with entries that try to escape that directory refused
rather than silently skipped, and with a bound on how much data extraction may
produce.

Observable success: a novice runs `make test` and sees new behavioural
scenarios pass in which a scripted local HTTP server truncates a response
mid-body, the download resumes from the recorded offset on the next attempt,
and the assembled file matches its pinned digest. Running
`cargo check -p chutoro-bench-datasets --no-default-features` succeeds, proving
the domain layer compiles with no network, archive, or filesystem dependency.

## Constraints

Hard invariants. Violation requires escalation, not a workaround.

- Keep every source file at or below 400 lines. Split modules before
  exceeding the limit.
- `size_of::<RecipeError>() <= 32` is asserted at compile time in
  `chutoro-bench-datasets/src/error/mod.rs:332` and at test time by
  `recipe_error_size_budget_is_respected` (`tests/error.rs:152`). Both must
  survive. It is already fully consumed: `align = 8` means the tag takes 8
  bytes and the payload budget is 24, which `PortFailure` and
  `FetchSizeExceeded` already occupy exactly. A `Checksum` is 33 bytes on its
  own and cannot be stored inline under any arrangement.
- All filesystem access in this crate must go through `cap-std` /
  `cap_std::fs_utf8`. `chutoro_bench_datasets` appears in neither the
  `excluded_crates` nor the `excluded_paths` list for `no_std_fs_operations` in
  the root `dylint.toml` (verified: `excluded_crates` names only the four CI
  gate crates, and `excluded_paths` names specific modules in `chutoro_cli`,
  `chutoro_providers_dense`, and `chutoro_benches`). Whitaker will reject
  `std::fs` here. Do not add a new exclusion to escape this rule.
- The workspace denies `float_arithmetic`, `integer_division`, and
  `integer_division_remainder_used`. Backoff and jitter arithmetic must use
  integer shifts and multiply-shift, never floating point, division, or the
  remainder operator.
- The workspace also denies `indexing_slicing`, `unwrap_used`, `expect_used`,
  `panic_in_result_fn`, `unreachable`, `missing_const_for_fn`,
  `must_use_candidate`, `shadow_reuse`, `shadow_same`, `shadow_unrelated`,
  `use_self`, `option_if_let_else`, `needless_pass_by_value`, and
  `result_large_err`. Parsing must use `.get()`, not `[..]`.
- `clippy.toml` sets `too-many-lines-threshold = 70`,
  `cognitive-complexity-threshold = 9`, `too-many-arguments-threshold = 4`
  (which counts `&self`), and `excessive-nesting-threshold = 4`.
- `RecipeContext::new` is a `pub const fn` with three positional arguments and
  eight call sites, including two `trybuild` fixtures (now in
  `chutoro-compile-contracts/tests/trybuild/`) and several doctests. Its
  signature must not change. New capabilities arrive through a builder method,
  not through additional constructor parameters.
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

- Scope: if any single stage requires modifying more than 12 files outside
  `chutoro-bench-datasets/`, or more than 2,000 net lines within a stage, stop
  and escalate.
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
- Risk: the crate goes from 6 dependencies to roughly 12. Severity: medium.
  Likelihood: high. Mitigation: in place. `main` gained a cargo-deny advisory,
  licence, and bans gate in #479 (issue #214): `deny.toml`, `make deny`
  (`Makefile:323-324`), and the `cargo-deny` job in
  `.github/workflows/ci.yml:493`. Every dependency this plan adds must pass it.
- Risk: bzip2's pure-Rust backend `libbz2-rs-sys` ships under the non-SPDX
  `bzip2-1.0.6` licence and will be flagged by any downstream licence scanner.
  Severity: low. Likelihood: high. Mitigation: in place. #479 already records
  the allowance with a rationale (`deny.toml:62-64`), ahead of the crate
  entering the lockfile.

## Progress

- [x] M0 (planning): this ExecPlan reviewed and approved by the user, and
  ADR-0011 moved from Proposed to Accepted as part of that approval. Approved
  2026-12-14; implementation may begin. Implementation continues under this
  single roadmap checkbox.
- [x] M1 (supply chain, Stage 0): delivered on `main` by #479 (issue #214,
  2026-12-03): `deny.toml` with advisories, licences, and bans; the
  `bzip2-1.0.6` allowance; a single-generation ban on `digest`; `make deny`;
  and the `cargo-deny` CI job. No further Stage 0 work remains; see the
  Decision log for the one deliberate difference from the original Stage 0.
- [x] M2 (integrity domain, Stage A): delivered. #439 on `main` already
  provided `DigestAlgorithm`, the inhabited `Checksum`, and real hex parsing in
  `src/newtypes/checksum.rs`; this branch added the `sha2 = "0.11"` dependency
  (resolves 0.11.3, one `digest` generation), `src/integrity/{sink,verify}.rs`
  with `DigestSink`, `Sha256Sink`, `new_digest_sink`, and `verify_file`.
  `verify_file` returns `RecipeError` so a read failure stays distinguishable
  from a digest mismatch. Validated: 121 nextest cases and 87 doctests pass for
  the crate.
- [x] M3 (error redesign, Stage A): delivered. #439 deleted
  `ChecksumUnsupported` and boxed `IntegrityFailure`; #452 split `src/error.rs`
  into `src/error/` and added `CleanupFailure`. This branch added the
  `DigestMismatch` variant (`error/payloads.rs`), the declared-but-empty
  `TransferFailure` and `ArchiveFailure` (`error/failures.rs`), `FailureClass`
  (`error/failure_class.rs`), and `RecipeError::{class,is_retryable}` in a new
  `error/classification.rs` submodule (the split keeps `error/mod.rs` under
  Whitaker's 400-line `module_max_lines`). The `RecipeError` 32-byte budget and
  the digest single-generation ban both hold.
- [x] M4 (pin contract, Stage A): delivered. `src/newtypes/integrity.rs` adds
  `Integrity`/`SignatureSpec`; `SourceSpec.integrity` replaces
  `Option<Checksum>` with `with_pin`/`with_integrity` builders and the
  constructors unchanged; the `SignatureVerifier` port is added;
  `make audit-unpinned` lists unpinned declarations.
- [x] M5 (Stage A validation): gates green; `coderabbit review --agent`;
  commit and push; open Stage A pull request. Verified on this branch:
  `make check-fmt` passed; `make lint` passed (interrogate, cargo doc, Clippy
  -D warnings, Whitaker, yamllint, actionlint); a crate-targeted
  `cargo clippy --all-targets --all-features -D warnings` exit 0; focused
  `cargo nextest run -p chutoro-bench-datasets --all-features` 121/121 passed;
  crate doctests 87/87 passed; `make deny`, `make nixie`,
  `mbake validate Makefile`, the three `cargo check --no-default-features`
  feature-matrix checks (lib, `http`, `testing`), and the full
  workflow-contract suite (1949 passed, 2 skipped) all exit 0. The full
  workspace `make test` could not be observed locally: its
  `prepare-nested-builds` warm-ups starved for hours in the host-wide
  compile-admission queue (the pool stayed `capacity 4, held 4, healthy` with a
  queue of several hundred requests from other agents). That is an
  environmental stall, not a code failure; the focused crate run and doctests
  cover the whole change surface, and hosted CI runs the full `make test`.
  Hosted CI confirmed all required checks on the Stage A head — `build-test`
  (11m53s, the full `make test` and workflow-contract suite), `verus-proofs`,
  `package`, `cargo-deny`, and MSRV pass. Two non-required checks fail for
  reasons outside this change: `kani` on a Kani-installer archive SHA-256
  mismatch, and CodeScene's advisory "String Heavy Function Arguments" on
  `tests/integrity.rs`. Hosted CI also surfaced two real regressions in the
  workflow-contract suite — stale staging fixture lockfiles and a missing
  `COMPILE_CONTRACT_TESTS` entry — both fixed in c647603a. The CodeRabbit
  milestone review and the Stage A pull-request lifecycle remain for
  `pr-babysitting`.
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
- [ ] M12 (archive domain, Stage C): `ArchiveFormat` sniffing including
  `ArchiveFormat::None`, `ContainedEntryPath`, `EntryPolicy`, `ExpansionBudget`/
  `ExpansionMeter`.
- [ ] M13 (archive adapters, Stage C): tar walker, decoder dispatch, cap-std
  extraction sink, adopt-in-place fast path.
- [ ] M14 (Stage C tests): format and path proptests; the `ExpansionMeter` Kani
  harness; extraction behavioural scenarios.
- [ ] M15 (documentation): two new ADRs, ADR-0011 status, ADR-0004
  amendment, users' guide, developers' guide, `contents.md`,
  `repository-layout.md`, `benchmark-dataset-retrieval.md` §3.2.
- [ ] M16 (final validation): all gates; mark roadmap 10.1.2 `[x]`; final
  `coderabbit review --agent`; open Stage C pull request.

## Surprises & discoveries

Recorded during planning; extend during implementation. Entries are history: an
entry that later work overtook is marked superseded rather than deleted, so
that the reasoning behind each decision stays traceable.

- Observation (2026-12-14, Stage A): the plan's `verify_file` signature sketch
  shows `Result<(), IntegrityFailure>`, but the implementation returns
  `Result<(), RecipeError>`. Evidence: `src/integrity/verify.rs` calls
  `RecipeError::integrity(...)` for a mismatch and `RecipeError::port(...)` for
  a read failure. Impact: the caller can tell a corrupted artefact from a
  failing disk, which the Stage B clean-restart budget depends on; see the
  Decision log entry for the reasoning. This is a refinement of an interface
  sketch, not a change to a merged public type.

- Observation (2026-12-14, Stage A): the digest-agreement property test has a
  weaker oracle than "three independent SHA-256s agree". `Sha256Sink` and
  `new_digest_sink` both wrap `sha2::Sha256`, so agreement between them proves
  the crate's *streaming* logic is consistent, not that `sha2` is correct. The
  independent oracle is the pair of known-answer vectors in
  `tests/integrity.rs` (SHA-256 of the empty input and of `"abc"`), which pin
  `sha2` against externally published digests. The proptest then checks that
  arbitrary contents hashed in one pass, hashed with a split, and re-read by
  `verify_file` all agree. Impact: the rigour comes from the known-answer
  vectors plus the consistency property, not from a second independent hash
  implementation, which this milestone does not add.

- Observation (2026-12-14, Stage A): adding `RecipeError::class()` and its
  helper matches to `src/error/mod.rs` pushed that file to 485 lines, which
  Whitaker's `module_max_lines` (400) rejected at the `lint-whitaker` step.
  Evidence: the lint log reported
  `Module error spans 485 lines, exceeding the allowed 400` at `src/lib.rs:70`.
  `module_body_span` measures the `mod.rs` file's own span (an out-of-line
  `mod error;` has no inline body), not the directory total, so the fix is to
  move code into a submodule. Impact: the classification helpers and the
  `class` match now live in a new `src/error/classification.rs` (94 lines),
  leaving `error/mod.rs` at 395. `module_max_lines` therefore does not require
  the whole `error/` directory to fit in 400; each file is measured separately.

- Observation (2026-12-14, Stage A validation): the full workspace `make test`
  could not be completed locally on this host. Its `prepare-nested-builds`
  prerequisite (`prepare-benches-build`, `prepare-compile-contracts`,
  `prepare-criterion-fixture`) compiles each nested fixture's full dependency
  graph in a fresh target directory, and under the host's compile-admission
  saturation (pool `capacity 4, held 4, healthy`, queue several hundred deep
  from other agents' work for hours) the `prepare-compile-contracts` trybuild
  warm-up alone ran for over an hour without finishing. Evidence: `make test`
  reached 1h47m and was then terminated; the `lint` gate had already passed
  `cargo doc`, `cargo clippy`, and Whitaker. Impact: the change was validated
  instead with a filter-scoped
  `cargo nextest run -p chutoro-bench-datasets --all-features` (the profile's
  heavy setup scripts are filter-scoped to the benches and compile-contracts
  binaries, so this run only executes the fast `fetch-locked` script) and
  `cargo test --doc -p chutoro-bench-datasets`: 121/121 and 87/87 passed. The
  full `make test` should be re-run once the host is quiet; nothing in the
  change requires the workspace-wide warm-ups to validate it.

- Observation (2026-12-14, Stage A): adding `sha2` to
  `chutoro-bench-datasets` made the two committed fixture lockfiles stale under
  `cargo package --locked`. Evidence: hosted CI's `package / package` job
  failed with
  `Tracked Cargo.lock files are stale after manifest version changes` for
  `chutoro-compile-contracts/tests/fixtures/staging_lock_with_http` and
  `staging_lock_without_http`. Those fixtures have their own `[workspace]` and
  a committed `Cargo.lock`, taken as a dev-dependency on
  `chutoro-bench-datasets`, so any dependency change must be mirrored there.
  Impact: regenerated both by seeding each fixture's `Cargo.lock` from the
  workspace `Cargo.lock` and pruning with `cargo metadata --offline`, exactly as
  `tests/workflow_contracts/fixture_locks_test.py` documents. That test also
  enforces a second rule the first `cargo update` attempt broke: every fixture
  lockfile version must appear in the workspace lock, because the fixture
  checks build offline against a workspace-fetched registry cache. A plain
  `cargo update -p chutoro-bench-datasets --offline` had pulled newer
  transitives (`block-buffer 0.12.2`, `hybrid-array 0.4.16`,
  `cpufeatures 0.3.2`, `libc 0.2.191`) than the workspace locks, so the seeding
  procedure, not `cargo update`, is the correct one. These are the only two
  committed fixture lockfiles that depend on `chutoro-bench-datasets`.

- Observation (2026-12-14, Stage A): adding a trybuild fixture requires
  updating a pinned discovery set. Evidence: hosted CI's `build-test` ran
  `tests/workflow_contracts/trybuild_override_test.py`, whose
  `COMPILE_CONTRACT_TESTS` frozenset pins exactly which compile-contract tests
  spawn a nested build, and it failed because `integrity_api_surface_compiles`
  was missing. Impact: any new `cases.pass(...)`/`compile_fail(...)` test in
  `chutoro-compile-contracts/tests` must be added to that frozenset in the same
  change, or `build-test` fails on an otherwise-correct fixture. The discovery
  is filename-based and the frozen set is deliberate, so it cannot be derived.

- Observation (2026-12-10, rebase onto `main` at `f8b48922`): every follow-up
  issue this plan filed has landed or closed on `main`, so the starting tree
  for implementation is substantially different from the one the plan was
  drafted against. Evidence:

  | Issue | Landed as                      | What it delivered                                                                                                                                         | Effect on this plan                                                       |
  | ----- | ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
  | #208  | #439                           | Inhabited `Checksum`, `DigestAlgorithm`, real `Checksum::parse` (not `const`), boxed `IntegrityFailure` for parse failures, `ChecksumUnsupported` deleted | M2 and M3 partly done; the parser doctest and deletion sites are gone     |
  | #209  | #435 (merged into this branch) | The assertion-site catalogue below; still open on GitHub until this branch merges                                                                         | Catalogue retained as history; current sites are in the Stage A checklist |
  | #210  | `328aacb7`, ADR-0011           | The resumable-download trust model, status **Proposed** at the time; **Accepted** at M0 (2026-12-14)                                                      | Stage B implements ADR-0011; approval accepted it                         |
  | #211  | #447, ADR-0009                 | `transfer::StagingLock` and `LockPolicy` over `rustix::fs::flock`, behind the `http` feature                                                              | M8 reuses it; ADR-0009 lists three corrections this plan has absorbed     |
  | #212  | #438                           | Range-request evidence recorded in `docs/benchmark-dataset-retrieval.md` §3.2.1                                                                           | None; the observation below stands                                        |
  | #213  | #437, ADR-0008                 | GloVe comes from ANN-Benchmarks HDF5; `.zip` is excluded from 10.1.2 and 10.3.10                                                                          | The ZIP question is settled; no note against 10.3.10 is needed            |
  | #214  | #479                           | `deny.toml`, `make deny`, CI `cargo-deny` job, `bzip2-1.0.6` allowance, `digest` single-generation ban                                                    | M1 done                                                                   |
  | #215  | #404                           | Proof-cost guidance for Verus and Kani                                                                                                                    | None                                                                      |
  | #216  | #442                           | `PartialState::orphaned_cache_key` removed                                                                                                                | Observation below resolved                                                |
  | #217  | #452                           | `CleanupFailure` retains the phase error; `src/error.rs` became `src/error/`                                                                              | Observation below resolved; error paths moved                             |
  | #394  | #498                           | `docs/formal-verification-ledger.md`, with a maintenance rule that every new proof gets a row in the same change                                          | M7 and M10 must add ledger rows                                           |
  | #396  | #474                           | `tools/kani/harnesses.toml` manifest, `kani-suite` checker, `kani-pr.yml` with no `paths` filter                                                          | Harness registration changed; `kani` is still not a required check        |

  Two facts did **not** change and still matter. The live
  `main-required-checks` ruleset requires only `build-test` and `verus-proofs`
  (checked through the rulesets API on 2026-12-10), so a Kani failure does not
  block a merge; the `kani-pr.yml` header records enforcement as pending an
  administrator action. And `SourceSpec.checksum` is still `Option<Checksum>`
  with both constructors setting `None`, so M4 is untouched. Impact: Stage 0 is
  complete; Stages A and B shrink as `Progress` records; the ADR numbers
  proposed in Stage D are taken, so they are reallocated; and the Kani and
  ledger steps follow the new tooling.

- Observation (superseded 2026-12-10: #439 made `Checksum` inhabited; kept as
  history): `Checksum` was an **uninhabited** type. Its only variant `Sha256`
  is gated behind `#[cfg(any())]`, which is never true. Evidence:
  `chutoro-bench-datasets/src/newtypes/keys.rs:73-77`. Impact:
  `Option<Checksum>` is provably always `None`, so `SourceSpec.checksum` is a
  field the type system guarantees can never hold a value. Making it inhabited
  changes `size_of::<SourceSpec>()`. No production crate depends on
  `chutoro-bench-datasets`, so no deprecation dance is warranted. The blast
  radius is not entirely in-crate, however: since the 10.1.1 `trybuild`
  fixtures moved, `chutoro-compile-contracts` takes this crate as a
  dev-dependency, and
  `chutoro-compile-contracts/tests/trybuild/ordered_recipe_support.rs` calls
  `SourceSpec::primary(source)`. Any constructor change must update that
  fixture and re-bless the `.stderr` snapshots beside it.
- Observation (history, pinned to `e4b1c6f`; the parser-doctest and
  `ChecksumUnsupported` rows were resolved by #439, and the current sites are
  listed in the Stage A checklist): the tests that break when `Checksum`
  becomes real are **not** the ones an initial reading suggests, and making
  `Checksum` merely inhabited breaks none of the four sites recorded here. One
  integration test and three doctests are affected;
  `chutoro-bench-datasets/tests/error.rs` is not. Evidence: at `e4b1c6f`,
  `tests/error.rs` contained exactly one test,
  `recipe_error_other_wraps_arbitrary_source`, which never mentions checksums.
  `main`'s #439 (issue #208) later added
  `recipe_error_size_budget_is_respected` there; see the dedicated observation
  below. Since the rebase onto `main`, this branch's `tests/error.rs` carries
  that test and #439's others too. The conclusion is unchanged: no test in this
  file mentions checksums. The assertions below were re-derived from source and
  pinned to commit `e4b1c6f`, whose `chutoro-bench-datasets` tree is identical
  to `main` at `2222257`; the only difference on that branch is this ExecPlan
  and `docs/contents.md`. The ticket's line numbers are stale and are
  superseded by this table.

  | Item name                                                            | Site at `e4b1c6f`                                | Assertion                                                                                           | Stage A trigger                                               | Failure kind                                                                                                                                                      |
  | -------------------------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | `source_spec_with_role_sets_role_and_no_checksum` (integration test) | `chutoro-bench-datasets/tests/newtypes.rs:45`    | `assert!(spec.checksum.is_none());`                                                                 | M4 replaces `SourceSpec.checksum` with `integrity`            | Compile: no field `checksum`                                                                                                                                      |
  | `SourceSpec::primary` doctest                                        | `chutoro-bench-datasets/src/newtypes/mod.rs:207` | `assert!(source.checksum.is_none());`                                                               | M4 replaces `SourceSpec.checksum` with `integrity`            | Compile: no field `checksum`; doctest, so invisible to Nextest alone                                                                                              |
  | `SourceSpec::with_role` doctest                                      | `chutoro-bench-datasets/src/newtypes/mod.rs:231` | `assert!(source.checksum.is_none());`                                                               | M4 replaces `SourceSpec.checksum` with `integrity`            | Compile: no field `checksum`; doctest, so invisible to Nextest alone                                                                                              |
  | `Checksum::parse` doctest                                            | `chutoro-bench-datasets/src/newtypes/keys.rs:93` | `assert!(matches!(error, RecipeError::ChecksumUnsupported));` (paired with `expect_err` at line 92) | M3 deletes `ChecksumUnsupported`; M2 changes parser behaviour | Compile: no variant `ChecksumUnsupported`. Behaviour: `expect_err` panics if `"sha256:abc123"` is accepted; `matches!` fails if parsing returns a different error |

  *Table 1: Assertion sites before #439, pinned to `e4b1c6f`.*

  Historical (pre-#439): making `Checksum` inhabited alone — a hypothetical
  change, not a standalone milestone — broke none of these sites: the field
  remained `Option<Checksum>`, both constructors still set `None`, and the
  placeholder `Checksum::parse` still returned `ChecksumUnsupported`. The
  breakage belonged to the M2 change as then planned, which inhabited
  `Checksum` **and** replaced the placeholder parser, and to M3 (error-variant
  deletion) and M4 (field replacement). Keep that distinction when reading the
  historical estimate: the parser doctest's behaviour failure came from M2's
  then-planned parser change, not from inhabitation by itself. Treat the parser
  doctest as one unit: keep its `expect_err` and `matches!` calls together.

  The three production `ChecksumUnsupported` deletion targets are
  `chutoro-bench-datasets/src/error.rs:19-21` (variant definition and display
  message), `chutoro-bench-datasets/src/newtypes/keys.rs:84` (the `# Errors`
  documentation reference) and `chutoro-bench-datasets/src/newtypes/keys.rs:97`
  (the construction in `parse`). The doctest assertion at `keys.rs:93` is the
  fourth row of the table, not a fourth production site.

  **Compile-only impacts if constructor signatures change.** Verified at
  `e4b1c6f`:

  - `chutoro-bench-datasets/src/testing/stub_recipe.rs:48` passes
    `SourceSpec::primary` as a function value to `Iterator::map`, so adding a
    parameter to `primary` breaks this call even though it is not an ordinary
    function call.
  - `chutoro-bench-datasets/tests/recipe_lifecycle.rs:215` calls
    `SourceSpec::primary(source.clone())` inside `FailingRecipe::new`.
  - `chutoro-compile-contracts/tests/trybuild/ordered_recipe_support.rs:30`
    calls `SourceSpec::primary(source)`. Both `dataset_recipe_phase_order.rs`
    and `dataset_recipe_skip_phase.rs` `include!` this support file, so one
    fixture edit covers both cases.

  `dataset_recipe_skip_phase.stderr` must still report E0308 with
  ``expected `Validated`, found `Fetched` `` after the migration. Do not bless
  a constructor-argument error as the new snapshot: that would silently replace
  the phase-order proof with a test of the constructor signature. Review every
  `TRYBUILD=overwrite` diff against this requirement.

  `make test` runs the doctests because it invokes `make test-doc` after
  Nextest, and CI runs `make test-doc` directly (`.github/workflows/ci.yml:257`
  at `832e7bfb`; line 175 when catalogued). Nextest alone and `make dev-test`
  do **not** run doctests, so a green Nextest run does not prove these rows
  compile. Validate them with `make test`, or with
  `cargo test --doc -p chutoro-bench-datasets --all-features`.

  Impact: Stage A must budget for two `SourceSpec` doctest edits, both still
  present on `main`, and keep the post-#439 parser doctest green rather than
  editing it. Scope the red/green loop to `make test`, not Nextest alone. Stage
  A's red-test list covers `recipe_error_size_budget_is_respected`; it arrives
  with the `main` merge, so do not write a duplicate. The Stage A checklist
  below names every assertion site.
- Observation (current state at `main` `b73b35b6`, 2026-12-05; re-verified
  unchanged at `832e7bfb` on 2026-12-13): #439 has landed the checksum change,
  so the four-row catalogue above is now a historical record of the pre-#439
  tree, not a list of live sites. Re-derived from source at `b73b35b6`:

  | Item name                                                            | Site at `b73b35b6`                                        | Assertion                                                                                                                                                                       | Stage A trigger                                           | Failure kind                                                           |
  | -------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- | ---------------------------------------------------------------------- |
  | `source_spec_with_role_sets_role_and_no_checksum` (integration test) | `chutoro-bench-datasets/tests/newtypes.rs:47`             | `assert!(spec.checksum.is_none());`                                                                                                                                             | M4 replaces `SourceSpec.checksum` with `integrity`        | Compile: no field `checksum`                                           |
  | `source_spec_checksum_accepts_a_parsed_checksum` (integration test)  | `chutoro-bench-datasets/tests/newtypes.rs:59-61`          | `assert!(spec.checksum.is_none());` then `spec.checksum = Some(checksum.clone());` and an equality assertion                                                                    | M4 replaces `SourceSpec.checksum` with `integrity`        | Compile: no field `checksum`                                           |
  | `SourceSpec::primary` doctest                                        | `chutoro-bench-datasets/src/newtypes/mod.rs:213`          | `assert!(source.checksum.is_none());`                                                                                                                                           | M4 replaces `SourceSpec.checksum` with `integrity`        | Compile: no field `checksum`; doctest, so invisible to Nextest alone   |
  | `SourceSpec::with_role` doctest                                      | `chutoro-bench-datasets/src/newtypes/mod.rs:237`          | `assert!(source.checksum.is_none());`                                                                                                                                           | M4 replaces `SourceSpec.checksum` with `integrity`        | Compile: no field `checksum`; doctest, so invisible to Nextest alone   |
  | `Checksum::parse` doctest (post-#439 replacement)                    | `chutoro-bench-datasets/src/newtypes/checksum.rs:176-188` | `assert!(matches!(error, RecipeError::Integrity(failure) if matches!(failure.as_ref(), IntegrityFailure::InvalidDigestLength { .. })));` (paired with `expect_err` at line 182) | None: the checksum parser and integrity error have landed | Behaviour guard only; it must stay green, but no Stage A compile break |

  *Table 2: Live assertion sites at `main` `b73b35b6`.*

  `source_spec_checksum_accepts_a_parsed_checksum` is the newer
  `SourceSpec.checksum` test this plan previously omitted. It proves the field
  is now populatable by assigning `Some(checksum)` after asserting the default
  is `None`; it is the direct regression guard for the "can never hold a value"
  finding. The `Checksum::parse` row is the post-#439 form of the old
  `ChecksumUnsupported` doctest: `src/newtypes/keys.rs` no longer defines
  `Checksum::parse`, the parser lives in `src/newtypes/checksum.rs:196`, and
  its doctest now asserts the typed `IntegrityFailure` that replaced the
  placeholder variant.

  `RecipeError::ChecksumUnsupported` has no production references on `main`. It
  survives only in the compile-fail fixture
  `checksum_unsupported_variant_removed.rs` under
  `chutoro-compile-contracts/tests/trybuild/`, and its `.stderr`, included by
  `chutoro-compile-contracts/tests/checksum_api_surface.rs`, where the E0599
  "no variant" diagnostic is the asserted contract. The three historical
  deletion targets from the paragraph above are therefore closed on `main`; do
  not delete anything further. M4 is now the only Stage A change that breaks
  any row. Impact: after merging `main`, Stage A's red list shrinks to the
  `Integrity` field replacement plus the new `DigestSink`/`verify_file` work.
  Do not rewrite #439's parser or error variants. Leave its other tests alone
  too; the four `checksum`-field assertions in the table, including
  `source_spec_checksum_accepts_a_parsed_checksum`, are the exceptions that M4
  must update.
- Observation (resolved 2026-12-10 by the rebase onto `f8b48922`): the
  branch now carries `main`'s `recipe_error_size_budget_is_respected` and
  `integrity_failure_boxed_payload_preserves_source` (`tests/error.rs:130` and
  `:146`). The comment the branch had placed beside the `const _` guard, saying
  that guard was the only size check, was rewritten during the rebase conflict
  resolution to point at the test instead. Original entry:
  `recipe_error_size_budget_is_respected` already exists on `main`, so this
  layer must not define it again. Evidence: `main`'s #439 (issue #208) added
  the test to `chutoro-bench-datasets/tests/error.rs`. Issue #209 and #439 were
  developed in parallel, so both trees gained a function of the same name from
  the same base, and a plain Git merge of the two reports a conflict in that
  file even though the intent is identical. This branch therefore drops its own
  definition and keeps only the catalogue work; its `tests/error.rs` has no
  size-budget test. The compile-time guard
  `const _: () = assert!(std::mem::size_of::<RecipeError>() <= 32);` in
  `chutoro-bench-datasets/src/error.rs` remains the only size check on this
  branch, and a comment beside it says so. Stage A lands after #439 merges, so
  it inherits both `recipe_error_size_budget_is_respected` and
  `integrity_failure_boxed_payload_preserves_source` from `main` rather than
  writing them.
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
- Observation: the locked dependency graph contains exactly one generation of
  each hash crate, so requiring `sha2` directly adds no second `digest`
  generation. Evidence, measured on 2026-11-23 with
  `cargo tree -i sha2 -e all --workspace` and `cargo tree -d --workspace`
  against the lockfile at `main`'s `c23348e` (re-confirmed at `f8b48922`: still
  exactly one generation of each, and `deny.toml:97-102` now enforces it for
  `digest`): `sha2 0.11.0`, `digest 0.11.3`, and `crypto-common 0.2.2` are the
  only versions present; `cargo tree -d` lists neither `digest` nor `sha2` as
  duplicated, and `sha2 0.10.x` and `crypto-common 0.1.x` appear nowhere.
  `sha2 0.11.0` requires Rust 1.85 (`sha2-0.11.0/Cargo.toml`). Since `20777aab`
  the workspace declares no `rust-version` at all (only `chutoro-cli` keeps
  `1.89.0`), and `chutoro-bench-datasets/Cargo.toml` declares none; the pinned
  toolchain is `nightly-2026-12-03` (ADR-0018), whose stable MSRV check covers
  only the published crates, and this crate is `publish = false`. None of these
  constrains `sha2`. Impact: the ticket's premise that moving to `sha2 0.11`
  compiles two incompatible `digest` generations is false for this lockfile,
  and the dependency rule below is safe.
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
- Observation (the `.zip` half resolved 2026-11-23 by ADR-0008, #437: GloVe
  comes from the ANN-Benchmarks `glove-{25,50,100,200}-angular.hdf5` files
  through `ArchiveFormat::None`, and `.zip` is excluded from both 10.1.2 and
  10.3.10; the `.bz2`/`.xz` half stands): no roadmap dataset ships `.bz2` or
  `.xz`, and one needs a format that is out of scope. Evidence: ANN-Benchmarks
  publishes bare `.hdf5`; SNAP com-Amazon, CIFAR-10, and 20 Newsgroups are
  `.gz`/`.tar.gz`; canonical GloVe is `glove.6B.zip` (862 MB,
  `Accept-Ranges: bytes`). Impact: `.bz2` and `.xz` are implemented because the
  roadmap requires them, but each sits behind its own off-by-default feature so
  neither is on the default build path. The `.zip` gap is raised as a note
  against roadmap 10.3.10 rather than silently absorbed here.
- Observation (resolved 2026-12-03 by #479, issue #214): the repository had no
  supply-chain gate at all. Evidence: no `deny.toml`, no `audit.toml`, and none
  of the eight workflows in `.github/workflows/` runs `cargo-deny`,
  `cargo-audit`, or any advisory check. Impact: Stage 0 exists.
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
  extend `PartialState`, and Stage A inherits the corrected type.
- Observation (fixed on `main` by #452): `RecipeError::Cleanup` discarded the
  original error. Evidence: `src/driver.rs:141-152` returned
  `RecipeError::cleanup(...)` built only from the cleanup failure, with the
  original surviving solely in a `warn!` field. Impact: issue #217 was fixed on
  `main`; the driver now retains the phase error through
  `RecipeError::cleanup_with_phase_error`, and Stage A inherits that behaviour.

## Decision log

- Decision (2026-12-14, Stage A): `verify_file` returns
  `Result<(), RecipeError>`, not `Result<(), IntegrityFailure>` as the
  interface sketch shows. Rationale: reading a staged partial is a filesystem
  operation that can fail for reasons unrelated to integrity. If a read error
  became a `DigestMismatch`, it would be indistinguishable from tampering,
  which is dangerous under the Stage B trust model: a full-length mismatch on a
  resumed transfer earns the single clean restart and a second mismatch is
  fatal, so a transient disk fault reported as a mismatch would burn the
  restart and then wedge. Returning `RecipeError::Port` for a read failure and
  `RecipeError::Integrity`/`DigestMismatch` for a true mismatch keeps the two
  apart at the one boundary where the distinction changes behaviour. The
  `IntegrityFailure::DigestMismatch` variant keeps inline `Checksum` fields,
  because the whole failure is boxed inside `RecipeError::Integrity`.
  Date/Author: 2026-12-14, implementing agent, with the plan author's Stage A
  scope. This is a refinement of the sketch, not a public-surface change to a
  type the sketch fixed.

- Decision (2026-12-10): treat Stage 0 as delivered by #479 and drop the
  `make check-dependency-generations` target and the version-floor bans from
  the plan. Rationale: `deny.toml`'s `[[bans.deny]]` entry for `digest` with
  `deny-multiple-versions = true` fails CI on exactly the condition both were
  meant to catch. A second `sha2` or `crypto-common` generation implies a second
  `digest`, and a `cargo tree -d` target would only duplicate the ban with a
  weaker failure mode, because it must be run by hand. Date/Author: 2026-12-10,
  plan author, during the rebase onto `main` at `f8b48922`.
- Decision (2026-12-10): reuse `main`'s integrity and locking code where it
  stands instead of re-creating the plan's original layout. `Checksum` and
  `DigestAlgorithm` stay in `src/newtypes/checksum.rs`, `IntegrityFailure`
  stays in `src/error/payloads.rs`, and the staging lock stays
  `transfer::StagingLock`. Only new code (`DigestSink`, `verify_file`) goes in
  a new `src/integrity/` module. Rationale: moving merged public types would
  churn their compile-fail fixtures and doctests for no behavioural gain, and
  ADR-0009 is already the normative reference for the lock. Date/Author:
  2026-12-10, plan author.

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
- Decision: `SourceSpec` gains a mandatory `Integrity` field, replacing
  `Option<Checksum>`. `Integrity::Unpinned { justification: &'static str }` is
  the escape hatch. Rationale: `Option::None` is unsearchable, and both current
  constructors hardcode it, so "unverified" is not merely the default but the
  only reachable state. A greppable `Integrity::Unpinned` makes an audit
  complete. A parallel `PinnedSource` type was rejected because
  `DatasetRecipe::sources` returns `&[SourceSpec]`, so a second type forks that
  contract across thirteen downstream recipes with no compile-time check that
  each chose correctly. Putting `size_bytes` in the same variant as `checksum`
  makes the length-before-digest retry rule true by construction. Date/Author:
  2026-08-16, plan author, after design review.
- Decision: keep the 32-byte `RecipeError` budget and box one struct pointer
  per domain, rather than raising the assertion. Rationale:
  `clippy::result_large_err` defaults to a 128-byte threshold and `clippy.toml`
  does not override it, so the existing 32-byte assertion is a self-imposed
  constraint four times stricter than the denied lint. That makes keeping it a
  free choice. Three new variants each costing 8 bytes of payload preserve the
  assertion, and second-tier `<= 128` assertions on each sub-enum bound the
  headroom rather than leaving it unmeasured. Date/Author: 2026-08-16, plan
  author, after design review.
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
- Decision (carried out on `main` by #439): delete
  `RecipeError::ChecksumUnsupported` rather than repurpose it. Rationale:
  repurposing keeps a name saying "unsupported" attached to a failure that is
  usually "malformed hex", and — decisively — any
  `matches!(e, ChecksumUnsupported)` would silently change meaning instead of
  failing to compile. Deletion is a hard compile error at all three sites.
  Date/Author: 2026-08-16, plan author, after design review.
- Decision: ship the `SignatureVerifier` port, the `SignatureSpec` type, and
  the `Integrity::Signed` variant, but **no** signature adapter in this
  milestone. This reverses an earlier planning decision to ship
  `minisign-verify`. Rationale: ANN-Benchmarks, the actual upstream for SIFT1M,
  GIST1M, MNIST, Fashion-MNIST, and GloVe, publishes neither checksums nor
  signatures — its entire download implementation is
  `if not os.path.exists(dest): urlretrieve(url, dest)`. No dataset in §10.3
  ships a signature, so an adapter would have zero producers and zero
  consumers. Verification stays *expressible*, satisfying the roadmap wording,
  and roadmap 10.1.6 owns provenance, trust roots, expiry, and revocation —
  which is where a keyring policy belongs. `minisign-verify` remains the
  recommended crate when that lands: MIT, 93 KB, zero runtime dependencies,
  with a streaming verifier. Date/Author: 2026-08-16, plan author, after design
  review.
- Decision: no `backon` dependency. The retry loop is written in-crate over the
  pure `RetrySchedule` plus the `Sleeper` and `JitterSource` ports. Rationale:
  with a property-tested pure schedule function and injected sleep and jitter
  already required for determinism, `backon` contributes a `for` loop while
  creating a seam where two scheduling vocabularies must be reconciled in
  review. Date/Author: 2026-08-16, plan author, after design review.
- Decision: no `subtle` dependency; `Checksum` keeps its derived `PartialEq`.
  Rationale: a derived `==` beside a constant-time-comparison dependency is a
  manifest that lies about the threat model, and the derived operator is what
  callers would actually invoke. There is no secret and no repeated-query
  oracle here: the expected digest comes from an in-repo manifest and the
  attacker supplies the artefact, not the expectation. Date/Author: 2026-08-16,
  plan author, after design review.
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
- Decision: leave the ad-hoc MNIST downloader in
  `chutoro-benches/src/source/mnist/mod.rs` alone. Rationale: roadmap 10.3.2
  already owns "MNIST digits: implement pinned IDX fetch + checksum
  validation". Migrating now would touch a crate with a divergent lint
  configuration that is excluded from `no_std_fs_operations`, and would perturb
  benchmark baselines inside a milestone that is already large. Recorded so the
  duplication is deliberate and visible. Date/Author: 2026-08-16, plan author.
- Decision: deliver 10.1.2 as three sequential pull requests under one roadmap
  checkbox. Rationale: roadmap 10.1.1 was roughly a third of this scope with no
  new dependencies, no network, and one property test, and it consumed nine
  milestones and eleven CodeRabbit rounds. A single 4,000-line pull request is
  not reviewable. There is precedent for staging inside one checkbox.
  Date/Author: 2026-08-16, plan author, after design review.
- Decision: `ArchiveFormat::None` is a first-class variant with an
  adopt-in-place path. Rationale: ANN-Benchmarks ships bare `.hdf5` and DEEP1B
  ships raw `.bvecs` and `.fbin`, so "not an archive" is the *common* case, not
  an edge case. Without it, preparing DEEP1B would copy roughly 450 gibibytes
  to produce a byte-identical file. Date/Author: 2026-08-16, plan author, after
  design review.

## Outcomes & retrospective

To be completed at each stage boundary and at M16. Compare the delivered
surface against `Purpose / big picture`, and record what would be done
differently.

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
expected to yield — here, a SHA-256 digest and a byte length.

**Resuming** means asking a server for only the part of a file you do not yet
have, using an HTTP range request.

A **decompression bomb** is a small archive that expands to an enormous amount
of data, exhausting disk or memory.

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

The crate's features are `http = ["dep:cap-std", "dep:rustix"]` and
`testing = ["dep:cap-std"]`. Its dependencies are `bytes`, `camino`, `cap-std`
(optional), `thiserror`, `tracing`, and `rustix` (optional, scoped to
`cfg(not(windows))`). There is no `sha2`, so no code computes a digest.

What 10.1.1 deliberately left for this milestone, and what of it remains:
`Checksum` is now inhabited and parses (#439), but `SourceSpec.checksum` is
still `Option<Checksum>`, documented as "Fetch-time verification remains part
of roadmap item `10.1.2`", and both constructors set it to `None`.
`IntegrityFailure` has four parse-failure variants and no digest-mismatch
variant. ADR-0004 still records that archive extraction is deferred and that
10.1.1 introduces no public `Extractor` port. Its 2026-11-22 and 2026-11-24
addenda record the `Checksum` and `PartialState` changes.

### Relevant documentation to consult while implementing

- `docs/benchmark-dataset-retrieval.md`, especially §3.2 (this item's source of
  truth), §5 (the cost model), §7.13 (DEEP1B), and §9 (key risks).
- `docs/adrs/adr-0004-bench-dataset-recipe-trait.md` for the existing port and
  phase decisions, which this milestone amends.
- `docs/adrs/adr-0008-glove-source-and-zip-scope.md` (GloVe source, `.zip`
  excluded), `docs/adrs/adr-0009-staging-lock-via-rustix-flock.md` (the staging
  lock and its corrections to this plan), and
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
- `docs/complexity-antipatterns-and-refactoring-strategies.md` before extracting
  helpers.
- `docs/developers-guide.md` §"Benchmark dataset recipes" and §"Verus proofs".
- `docs/documentation-style-guide.md` for the ADR template and Markdown rules.
- `AGENTS.md` for code style, the abstraction and port policy, error handling,
  and observability.

### Relevant skills to keep loaded while implementing

- `leta` for code navigation; prefer it to grep for symbol lookup.
- `rust-router` to route to the narrower Rust skills.
- `rust-types-and-apis` for the newtypes, the sealed and unforgeable types, and
  trait object safety.
- `rust-errors` for the boxed sub-enum design and failure classification.
- `rust-unit-testing` for rstest fixtures and assertion shape.
- `hexagonal-architecture` for the port and adapter boundaries.
- `proptest` for the property suites and the resume sequence state machine.
- `kani` for the two harnesses.
- `verus` for the single arithmetic proof.
- `arch-supply-chain` for Stage 0's `deny.toml`.
- `nextest` when a test approaches the slow-timeout.
- `execplans` for this document's envelope.
- `commit-message` and `pr-creation` at each stage boundary.

## Plan of work

Four stages. Each ends with `make check-fmt`, `make lint`, `make test`, then
`coderabbit review --agent`, then a commit. Stages A, B, and C each end with a
pull request. Do not begin a stage until the previous stage's gates are green.

### Stage 0: supply chain (M1) — delivered on `main`

Stage 0 needs no work on this branch. #479 (issue #214) delivered it on `main`
on 2026-12-03:

- `deny.toml` at the workspace root with `[advisories]`, `[licenses]`, and
  `[bans]`, including the `bzip2-1.0.6` exception for `libbz2-rs-sys`
  (`deny.toml:62-64`) ahead of that crate entering the lockfile.
- A `[[bans.deny]]` entry for `digest` with `deny-multiple-versions = true`
  (`deny.toml:97-102`), with `multiple-versions-include-dev = true` so the
  dev-only `sha2` edge is seen.
- `make deny` (`Makefile:323-324`) and the `cargo-deny` job in
  `.github/workflows/ci.yml:493`.

Two pieces of the original Stage 0 were not built, deliberately: the
version-floor bans (`digest < 0.11`, `sha2 < 0.11`, `crypto-common < 0.2`) and
the `make check-dependency-generations` target. The single-generation ban on
`digest` enforces the invariant both were meant to protect: `sha2` and
`crypto-common` cannot form a second generation without a second `digest`, and
the ban fails in CI rather than relying on a reviewer to run a target. The
Decision log records this. Every dependency added in Stages A to C must pass
`make deny`. Run it from a clean environment: an agent session that routes Git
through a credential shim cannot fetch the RustSec advisory database.

### Stage A: integrity domain (M2, M3, M4, M5)

Everything here is pure. No network, no filesystem, no archives. Only one new
dependency, `sha2`. This stage should pass every gate first time. #439 already
delivered the parsing half of M2 and M3 on `main`, so Stage A starts from an
inhabited `Checksum` and extends rather than creates the integrity tests.

Start by merging `main` (see "What exists today"). The checksum half of the
stage is already there: `DigestAlgorithm`, the inhabited `Checksum`, its parser,
`IntegrityFailure`, and `RecipeError::Integrity` landed in #439. Do not
re-implement them.

**Red first.** Before touching production code, write the failing tests. Derive
the current tree before writing anything, because #439 already added
`tests/integrity.rs`, `tests/integrity_proptest.rs`,
`integrity_failure_boxed_payload_preserves_source`, and
`recipe_error_size_budget_is_respected`:

- Extend `tests/integrity.rs` and `tests/integrity_proptest.rs` rather than
  duplicating them: add rstest cases for `DigestSink` against known SHA-256
  vectors (the empty input and `"abc"`), and for `verify_file` returning the
  new digest-mismatch variant. Property-test that streaming bytes in one pass
  through `DigestSink`, `verify_file` over the assembled bytes, and a reference
  SHA-256 all agree over arbitrary contents and interruption points.
- Extend `tests/newtypes.rs` for the `Integrity` field: `Pinned` carries both
  checksum and size, `Unpinned` requires a justification, and both constructors
  choose the documented default.
- `tests/error.rs` already holds
  `integrity_failure_boxed_payload_preserves_source` (line 130) and
  `recipe_error_size_budget_is_respected` (line 152). Reuse both. Add a case
  for the digest-mismatch variant's boxed payload, and a `FailureClass` table
  test once M3 lands. Adding the `TransferFailure` and `ArchiveFailure`
  variants must not grow `RecipeError` past 32 bytes; keep the `const _` guard
  in `src/error/mod.rs` as the compile-time enforcement.

Run them; confirm they fail to compile or fail for the intended reason; capture
the log.

**Then implement.** `DigestAlgorithm` and the inhabited `Checksum` already
exist in `src/newtypes/checksum.rs` (#439). `Checksum::parse` is not `const`,
and the `checksum_parse_in_const` compile-fail fixture guards that. Do not move
them; the new integrity code depends on them where they are. Do not add
`Blake3` or a `blake3` dependency in this milestone.

In `src/integrity/sink.rs`, define `DigestSink`. **`sha2::Digest` is not
object-safe** — `update<B: AsRef<[u8]>>` is generic and `new() -> Self` requires
`Sized`, so `Box<dyn Digest>` will not compile. `DigestSink` is the required
façade: `fn update(&mut self, chunk: &[u8])` and
`fn finish(self: Box<Self>) -> Checksum`.

In `src/integrity/verify.rs`, define
`verify_file(reader: impl Read, expected: &Checksum) -> Result<(), IntegrityFailure>`,
which streams the reader through a fresh `DigestSink` in fixed-size buffers
and compares the result with `expected`. It is the only path by which a resumed
partial reaches publication, so it must not trust any state other than the
bytes it reads. Property-test that, over arbitrary contents and arbitrary
interruption points, the digest from streaming the bytes in one pass, the
digest from `verify_file` over the assembled bytes, and the reference SHA-256
all agree. Add a mutation case: flip one byte anywhere in the input, and
`verify_file` must return a digest mismatch.

In `src/error/payloads.rs`, add a `DigestMismatch { expected, actual }` variant
to the `#[non_exhaustive]` `IntegrityFailure`. The
`integrity_failure_exhaustive` compile-fail fixture in
`chutoro-compile-contracts` matches the four existing variants; re-run it and
confirm its `.stderr` still reports E0004 for the missing wildcard rather than
blessing a different error. In `src/error/mod.rs`, add the boxed
`TransferFailure` and `ArchiveFailure` variants alongside the existing
`Integrity` variant, and add the second-tier size assertions. Add
`FailureClass` (deliberately **not** `#[non_exhaustive]`, so a new class is a
compile error at every dispatch site) and `RecipeError::class()`. Classify
`Other` as `Contract`, not `Transient`: an unclassified failure must never be
retried by default. Classify the four staging-lock variants that #447 added
(`src/error/mod.rs:43-62`) by cause. `StagingLockContended` is `Transient`.
`StagingLockInvalidName` and `StagingLockUnsupportedPlatform` are `Contract`.
`StagingLockIo` goes through the same `io::ErrorKind` mapping as every other
I/O failure; a lock path that is not a regular file arrives this way.

In `src/newtypes/mod.rs`, add `Integrity` and change
`SourceSpec.checksum: Option<Checksum>` to `SourceSpec.integrity: Integrity`.
Update both constructors, both doctests, and the new
`source_spec_checksum_accepts_a_parsed_checksum` test. Declare
`TransferFailure` and `ArchiveFailure` as empty-but-declared enums so Stages B
and C only add variants.

Add a `make audit-unpinned` target that greps for `Integrity::Unpinned` and
prints each occurrence with its justification.

The historical catalogue in "Surprises & discoveries" is pinned to `e4b1c6f`,
and pull request #439 has since resolved its `ChecksumUnsupported` and
parser-doctest rows; the `checksum_unsupported_variant_removed` compile-fail
fixture now guards the deletion. At `832e7bfb` the sites M4 must change are:
`tests/newtypes.rs:47` (`source_spec_with_role_sets_role_and_no_checksum`),
`tests/newtypes.rs:59-61` (a test #439 added that asserts the field starts
`None`, then assigns `Some(checksum)` and reads it back), and the
`SourceSpec::primary` and `SourceSpec::with_role` doctests at
`src/newtypes/mod.rs:213` and `:237`, whose constructors set `checksum: None` at
`:221` and `:245`. Keep the post-#439 parser doctest at
`src/newtypes/checksum.rs:176-188` green, with its `expect_err` and `matches!`
calls together. If either `SourceSpec` constructor changes signature, also
update `chutoro-compile-contracts/tests/trybuild/ordered_recipe_support.rs` and
re-bless `dataset_recipe_skip_phase.stderr` in the same directory with
`TRYBUILD=overwrite`, reviewing the snapshot diff before committing it. The
snapshot must still show the phase-order E0308 (`Validated` expected, `Fetched`
found), not a constructor-argument error.

**Assertion-site catalogue checklist.** Each item maps to one row of the
current-state table in "Surprises & discoveries":

- [ ] M2/M3: after merging `main`, confirm #439's checksum types, parser,
  `IntegrityFailure`, and `ChecksumUnsupported` deletion are present (satisfied
  on `main` at `b73b35b6`); do not redefine them.
- [ ] M4: update `source_spec_with_role_sets_role_and_no_checksum`
  (`tests/newtypes.rs:47`).
- [ ] M4: rewrite `source_spec_checksum_accepts_a_parsed_checksum`
  (`tests/newtypes.rs:59-61`) for `integrity`, keeping its intent: a
  default-constructed spec is not pinned, and a pin, once set, reads back
  unchanged.
- [ ] M4: update the `SourceSpec::primary` doctest
  (`src/newtypes/mod.rs:213`).
- [ ] M4: update the `SourceSpec::with_role` doctest
  (`src/newtypes/mod.rs:237`).
- [ ] M4: keep the `Checksum::parse` doctest
  (`src/newtypes/checksum.rs:176-188`) green as one unit, keeping `expect_err`
  and `matches!` together.
- [x] M3: replace the `Checksum::parse` doctest. Done on `main` by #439; the
  doctest now lives in `src/newtypes/checksum.rs`.
- [x] M3: delete the production `ChecksumUnsupported` sites. Done on `main` by
  #439; guarded by `trybuild/checksum_unsupported_variant_removed.rs`.
- [ ] M4: if a constructor signature changes, update
  `src/testing/stub_recipe.rs:48`, `tests/recipe_lifecycle.rs:276` and
  `chutoro-compile-contracts/tests/trybuild/ordered_recipe_support.rs:30`, and
  confirm `dataset_recipe_skip_phase.stderr` still shows the phase-order E0308.
- [ ] M5: verify every row with `make test` (which runs `make test-doc`), not
  Nextest alone.

Stage A validation: the red tests now pass; `make check-fmt`, `make lint`,
`make test` all green; `coderabbit review --agent` clean or findings resolved.

### Stage B: transfer (M6, M7, M8, M9, M10, M11)

The risky stage. Domain first, adapters second, wiring third.

**Domain** (`src/transfer/`), all pure and all property-testable:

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

**Verus** (M7): `verus/download_backoff.rs` proves the jitter bound and the
saturation property. Register it in `VERUS_PROOF_FILES` in the `Makefile` (at
`832e7bfb`, `Makefile:146-148` lists `verus/edge_harvest_proofs.rs`,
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

**Adapters** (`src/transfer/adapters/`), not a top-level `adapters/` directory
— AGENTS.md says group by feature, not layer, and nothing here is shared
between features:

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
  above and the retry tests already assume this lifetime. Stage D amends
  ADR-0009's correction to match, so the two records stop disagreeing.
- `PartialStore::sweep` uses the same non-blocking policy and **skips** any
  slot whose lock it cannot take. It must never wait for a live writer, because
  the sweep runs automatically at the start of every download.
- The cache root must be a local filesystem, because advisory locks are
  unreliable on NFS and overlay mounts. The retrieval reference and the
  developers' guide already say so.

Free-space preflight uses `rustix::fs::fstatvfs` against the pinned
`size_bytes` before a byte moves, failing fast with a typed error instead of
`ENOSPC` at hour six. `rustix` is already a dependency of the `http` feature, so
`fstatvfs` adds no package.

`PartialStore::sweep(max_age)` removes aged staging pairs, orphaned sidecars,
and stale extraction temporaries, and is called **automatically at the start of
every download**, not as an opt-in command.

**Wiring** (M9): add
`RecipeContext::with_transfer(self, &TransferPorts) -> Self` and
`RecipeContext::transfer(&self) -> Option<&TransferPorts>`.
`RecipeContext::new` keeps its exact three-argument `const fn` signature, so
all eight existing call sites survive untouched. Without this step the ports
ship unreachable from `DatasetRecipe::fetch`, and both existing exemplar
recipes would continue to show new authors the in-memory path.

**Tests** (M10): `ScriptedHttpServer` under the `testing` feature in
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
Adding the crate to `.github/workflows/property-tests.yml` belongs to the
10.1.2 implementation stage, not this planning ticket.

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

### Stage C: archives (M12, M13, M14)

**Domain** (`src/archive/`): `format.rs` sniffs magic bytes, not extensions, in
two layers. The compression layer recognizes `1f 8b` gzip, `42 5a 68` bzip2, and
`fd 37 7a 58 5a 00` xz. The container layer then inspects the decompressed
stream (or the raw file, when no compression magic matched) for a tar header:
the POSIX `ustar\0` magic or the GNU `ustar  \0` magic at byte offset 257 of
the first 512-byte block. A tar container goes through the tar walker whether
or not it is compressed, so an uncompressed `.tar` is extracted, never adopted.
A compressed stream with no tar header decompresses to a single file, as the
MNIST IDX `.gz` sources need. Only a file with neither compression magic nor a
tar header yields `ArchiveFormat::None`, the common case for bare `.hdf5` and
raw `.bvecs`.

A pre-POSIX (V7) tar carries no magic, and this milestone does not detect it. A
header-checksum heuristic could misclassify a genuine bare binary dataset as an
archive, which is worse than the failure it would prevent, and no dataset in
§10.3 ships a V7 tar. Such an input takes the `None` path, and the recipe's
`validate` phase rejects it because its contents do not parse as the expected
dataset format. Record this limitation in the archive extraction ADR.

`entry_path.rs` holds `ContainedEntryPath`, constructible only through its
sanitizer. The name says containment, which is the invariant, rather than
"safe", which is an assertion. Four negative obligations: no public
constructor, no `From<Utf8PathBuf>`, no `Default`, and **no `Deserialize`** —
that last is the leak 10.1.3 will otherwise introduce, and if serde is ever
needed it must go via `TryFrom<String>`.

`policy.rs` rejects symlink, hardlink, device, and **sparse** entries outright.
Sparse entries matter because a GNU sparse header declares a huge logical size
while producing few observed bytes, defeating a meter that charges only what it
copies.

`budget.rs` holds `ExpansionBudget` and `ExpansionMeter`, charging the declared
logical size *before* writing and the observed bytes after, with all arithmetic
checked.

**Adapters** (`src/archive/adapters/`): the tar walker drives `entries()`
directly and never calls `Archive::unpack`. `Entry::unpack_in` returns
`Ok(false)` to mean "entry silently skipped for containing `..`", and
`Archive::unpack` discards that boolean — for a pinned dataset a dropped entry
must be a hard error. `tar >= 0.4.46` is the floor, not 0.4.45: the PAX header
scoping fix landed in 0.4.46 and 0.4.45 still carries that parser differential.

Wrap the decompressor — not the compressed reader — in `Read::take` before it
reaches `tar`, so a bomb surfaces as a tar error rather than a full disk. Say
this in a comment so nobody "simplifies" it later. Set `liblzma`'s memory limit
explicitly; it defaults to `u64::MAX`, and the dictionary is allocated up front
so a byte cap alone cannot catch it. Gzip and bzip2 have no equivalent exposure.

The `ArchiveFormat::None` path renames the already-verified staged file into
place with no copy and no extraction.

Extraction writes to a sibling temporary directory named deterministically
(`.extract-<digest>.tmp`), then renames. `rename(2)` on a directory fails when
the destination exists, so **`ENOTEMPTY` on the destination must be treated as
success** — that is the idempotence rule and it is easy to get wrong. Never
resume a half-extracted temporary directory; delete and re-extract.

### Stage D: documentation and final validation (M15, M16)

ADR records, following the template and the `docs/adrs/adr-nnnn-title-slug.md`
naming convention in `docs/documentation-style-guide.md`. ADR serials 0001 to
0018 are all taken at `main` `832e7bfb`, and ADR-0006, ADR-0007, and ADR-0008,
which earlier revisions of this plan proposed, now name unrelated decisions.
Allocate the next free serials when each record is written, and re-check them
then, because other work keeps allocating them. At the time of writing the new
records would be 0019 and 0020:

- New ADR (0019 at the time of writing): a streaming `RangeFetcher` port added
  *alongside* the byte-oriented `Fetcher` rather than replacing it, with the
  transport-neutral `RangeOutcome` seam and the reasoning about 10.1.4.
- New ADR (0020 at the time of writing): archive extraction policy. Reject
  symlinks, hardlinks, and sparse entries; never call `Archive::unpack`; apply
  the three-axis expansion budget.
- ADR-0011 (existing, now **Accepted** as of M0, 2026-12-14): it already
  records the integrity trust model this plan previously assigned to a new ADR.
  It covers the no-carried-hash-state rule, the read-back bound, the
  full-response fallback, and the single clean restart. Amend it, rather than
  writing a new record, with the in-repo pin as integrity root, the mandatory
  `Integrity` field with a greppable `Unpinned`, and the divergence from
  `pooch` on retry after a digest mismatch.

Amend `docs/adrs/adr-0004-bench-dataset-recipe-trait.md`: its "Archive
extraction is deferred… 10.1.1 does not introduce a public `Extractor` port"
clause is now superseded. Do not silently contradict a live ADR. For the same
reason, amend ADR-0009's "ExecPlan corrections" lock-lifetime rule
(`PartialSlot` holding the guard for the slot's whole lifetime) to point at
ADR-0011's per-attempt lifetime. ADR-0008's context still lists `.bz2` and
`.xz` as declared 10.1.2 formats; that remains true, so no amendment is needed
there.

Update `docs/users-guide.md` §"Preparing benchmark datasets" (feature flags,
the offline story, the fatal-versus-retryable taxonomy),
`docs/developers-guide.md` §"Benchmark dataset recipes" (the new ports, the
feature-flag table, the no-default-features fitness function, scripted-server
conventions), `docs/benchmark-dataset-retrieval.md` §3.2 (planned to delivered),
`docs/contents.md` and `docs/repository-layout.md` (new ADRs and new
subdirectories — the first thing forgotten), and `docs/roadmap.md` (tick 10.1.2
and replace its "draft, on branch" ExecPlan link with the merged path). The
GloVe and `.zip` question needs no roadmap note: ADR-0008 settled it, and the
10.1.2 and 10.3.10 entries already cite that record.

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
make check-fmt 2>&1 | tee /tmp/check-fmt-chutoro-10-1-2-shared-download-primitives.out
make lint      2>&1 | tee /tmp/lint-chutoro-10-1-2-shared-download-primitives.out
make test      2>&1 | tee /tmp/test-chutoro-10-1-2-shared-download-primitives.out

# Architecture fitness: the domain must compile with no infrastructure.
cargo check -p chutoro-bench-datasets --no-default-features --lib
cargo check -p chutoro-bench-datasets --no-default-features --features http
cargo check -p chutoro-bench-datasets --no-default-features --features archives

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
cargo kani -p chutoro-bench-datasets --default-unwind 6 \
  --harness verify_expansion_meter_respects_budget
cargo kani -p chutoro-bench-datasets --default-unwind 4 \
  --harness verify_decide_resume_is_total
```

Since #474 (issue #396), a Kani harness is registered in three places, all in
the same change as the `#[kani::proof]` declaration. The workflow-contract
suite fails on a partial edit.

1. `tools/kani/harnesses.toml`: one `[[harness]]` entry with
   `package = "chutoro-bench-datasets"`, the fully qualified `pretty_name` Kani
   prints, and an explicit `tier`. Both harnesses here are small and bounded,
   so classify them `fast`.
2. `tools/kani/kani.mk`: a `kani` target line in the existing pattern,
   `$(KANI_SUITE) --manifest "$(KANI_MANIFEST)" --package
   chutoro-bench-datasets --scope fast -- $(KANI_ENV) $(CARGO) kani -p
   chutoro-bench-datasets --lib --default-unwind N --exact --harness <path>`,
   and a `kani-full` package line for `chutoro-bench-datasets`, because that
   target enumerates packages. The `kani_suite` checker requires a run to
   complete exactly the harnesses the manifest lists, so an empty or reduced
   run fails rather than passing.
3. `docs/formal-verification-ledger.md` "Kani harness ledger": one row per
   harness, under the maintenance rule quoted in Stage B.

The harnesses need the `http` and `archives` features where their code lives
behind them. Check that the `kani -p chutoro-bench-datasets --lib` invocation
enables those features, or put the pure domain modules they verify outside the
feature gates, which the no-default-features fitness function prefers anyway.

`.github/workflows/kani-pr.yml` now has no `paths` filter, so `make kani` runs
on every pull request to `main` and needs no path widening. It is still **not**
a merge gate: the live `main-required-checks` ruleset requires only
`build-test` and `verus-proofs`, and the workflow header records `kani`
enforcement as pending an administrator action. Until that changes, read the
`Kani PR` job result itself at each stage boundary rather than the overall
pull-request status, and record it in `Progress`.

Expected transcript shape at a stage boundary:

```plaintext
$ make test
    Starting NNN tests across MM binaries
        PASS [   0.030s] chutoro-bench-datasets integrity::checksum_parse_round_trips
        PASS [   0.412s] chutoro-bench-datasets transfer::resume_after_truncated_body
     Summary [   NN.NNNs] NNN tests run: NNN passed, 0 skipped
```

## Validation and acceptance

Acceptance is behavioural, not structural.

**Integrity.** The parsing half is already delivered on `main` by #439 and must
keep passing: `Checksum::parse("sha256:" + 64 hex chars)` accepts either
hexadecimal case, and `Display` emits the canonical lowercase `sha256:<hex>`
form, which parses back to an equal value. A 63-character digest, a non-hex
character, an unknown algorithm prefix, and a bare digest with no prefix each
return `RecipeError::Integrity` carrying the matching `IntegrityFailure`
variant. Stage A adds `verify_file`: the same bytes, streamed in one pass or
read back from a resumed partial, produce the same digest, and a single flipped
byte is rejected. `size_of::<RecipeError>()` is still at most 32, asserted both
at compile time and in `recipe_error_size_budget_is_respected`.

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

**Extraction.** A `.tar.gz` fixture containing a `../escape` entry causes a
hard error naming the rejected entry, not a silent skip. A fixture containing a
symlink is refused. A fixture whose expansion exceeds a test-only 16 MiB budget
aborts with `ArchiveFailure::BudgetExceeded` naming which cap was hit. An
uncompressed `.tar` fixture is recognized by its `ustar` marker and extracted
through the same walker, with the same containment and budget checks; it is not
adopted in place. A bare uncompressed file with neither compression magic nor a
tar header, shaped like an `.hdf5` source, is adopted in place with no copy.

**Fitness.**
`cargo check -p chutoro-bench-datasets --no-default-features --lib` succeeds,
and each single-feature check succeeds, proving no `#[cfg(feature = "http")]`
item references an `archives`-only type.

Quality criteria:

- Tests: `make test` passes with zero failures and zero warnings.
- Lint: `make check-fmt` and `make lint` exit 0. Clippy warnings are denied.
- Proofs: `make verus` exits 0; both Kani harnesses pass under `make kani`.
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

If a stage goes wrong, `git restore` the affected files; nothing outside the
repository is mutated. The scripted server binds an ephemeral port and is torn
down in `Drop`, so a failed run leaves no listener. Tests write only to
`tempfile` directories.

If a Verus proof will not close, do **not** insert `assume` — a stray
`assume(false)` proves anything and is a soundness hole. Stop and escalate per
Tolerances.

If a property test fails, the minimal case is written to
`proptest-regressions/`; commit that file so the case is guarded against
regression.

Stage boundaries are the rollback points. Because each stage is its own pull
request, reverting one stage does not disturb the others.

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

Error layout measurements, which drive the boxing decision:

```plaintext
RecipeError                  size=32 align=8   <- budget fully consumed
PortFailure                  size=24           <- largest existing payload
Checksum{alg,[u8;32]}        size=33           <- over budget on its own
{expected,actual,alg}        size=65
```

## Interfaces and dependencies

Dependencies to add to `chutoro-bench-datasets/Cargo.toml`. This list is
exhaustive and pre-authorized; anything else requires escalation.

```toml
[features]
default    = []
http       = ["dep:cap-std", "dep:rustix", "dep:ureq"]  # extends main's feature
archives   = ["dep:cap-std", "dep:tar", "dep:flate2"]
bz2        = ["archives", "dep:bzip2"]
xz         = ["archives", "dep:liblzma"]
metrics    = ["dep:metrics"]
testing    = ["dep:cap-std"]

[dependencies]
sha2    = "0.11"
ureq    = { version = "3.5", default-features = false,
            features = ["rustls", "platform-verifier"], optional = true }
tar     = { version = "0.4.46", default-features = false, optional = true }
flate2  = { version = "1.1", default-features = false,
            features = ["zlib-rs"], optional = true }
bzip2   = { version = "0.6", optional = true }
liblzma = { version = "0.4", optional = true }
# rustix stays as main declared it: target-scoped to cfg(not(windows)),
# version "1.1.4", features ["fs"], optional (ADR-0009).
metrics = { version = "0.24", optional = true }
cap-std = { version = "4.0.3", optional = true, features = ["fs_utf8"] }
```

`sha2` is unconditional because integrity is domain, not infrastructure.
`sha2 0.11` unifies with the existing lockfile entry reached through
`rstest-bdd → rust-embed → rust-embed-utils` (`rstest-bdd` declares
`rust-embed` directly; `i18n-embed` is a parallel dependent of `rust-embed`,
not a required hop), so the crate adds no second `digest` generation to the
build. The `digest` single-generation ban in `deny.toml:97-102` keeps it that
way. `sha2 0.11.0` requires Rust 1.85; the workspace no longer declares a
`rust-version` (`20777aab`), the pinned toolchain is `nightly-2026-12-03`
(ADR-0018) with a stable MSRV check only for published crates, and
`chutoro-bench-datasets/Cargo.toml` declares none, so nothing constrains it. The
`http` feature and its `cap-std` and `rustix` dependencies already exist on
`main` (#447); Stage B adds `ureq` to that feature rather than defining a new
one, and keeps `rustix` exactly as ADR-0009 specifies. `ureq 3.5` (resolving
3.5.2) and `rustls 0.23` already resolve in the lockfile through
`chutoro-benches`, and `flate2 1.1` resolves there too, so the HTTP and gzip
paths add features rather than packages; `cap-std 4.0.3` matches the existing
testing-only requirement. `flate2` with `zlib-rs` matches cargo, rustup, and uv.
`bzip2 0.6` defaults to the pure-Rust `libbz2-rs-sys` backend, so no C
toolchain. `liblzma` replaces the stale `xz2` (last released 2022) and is the
heaviest item at 5.5 MB of vendored C, hence its own feature. `cap-std` is
already a real optional dependency of the `http` feature on `main`.

Signatures below are the contract each stage must produce.

```rust
// src/newtypes/checksum.rs — already on `main` (#439); unchanged by this plan.
pub enum DigestAlgorithm { Sha256 }
pub struct Checksum { /* private */ }
impl Checksum {
    pub const fn new(algorithm: DigestAlgorithm, bytes: [u8; 32]) -> Self;
    pub fn parse(value: &str) -> Result<Self, RecipeError>;
    pub const fn algorithm(&self) -> DigestAlgorithm;
    pub const fn as_bytes(&self) -> &[u8; 32];
}

// src/integrity/sink.rs — sha2::Digest is NOT object-safe; this is the façade.
pub trait DigestSink: Send {
    fn update(&mut self, chunk: &[u8]);
    fn finish(self: Box<Self>) -> Checksum;
}

// src/integrity/verify.rs — the only route from a resumed partial to publication.
// Returns `RecipeError`, not `IntegrityFailure`: a read failure is
// `RecipeError::Port`, a digest mismatch is `RecipeError::Integrity`. See the
// Decision log entry of 2026-12-14 for why the two must stay distinguishable.
pub fn verify_file(reader: impl std::io::Read, expected: &Checksum) -> Result<(), RecipeError>;

// src/newtypes/mod.rs
#[non_exhaustive]
pub enum Integrity {
    Pinned { checksum: Checksum, size_bytes: u64 },
    Signed { checksum: Checksum, size_bytes: u64, signature: SignatureSpec },
    Unpinned { justification: &'static str },
}

// src/error/payloads.rs — add one variant to the existing enum.
#[non_exhaustive]
pub enum IntegrityFailure {
    // ...the four parse-failure variants from #439...
    DigestMismatch { expected: Checksum, actual: Checksum },
}

// src/error/mod.rs
pub enum FailureClass { Transient, Local, Pin, Hostile, Contract }
impl RecipeError {
    pub fn class(&self) -> FailureClass;
    pub fn is_retryable(&self) -> bool;
}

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

// src/archive/ports.rs
pub trait ExtractionSink: Send + Sync {
    fn create_dir(&self, path: &ContainedEntryPath) -> Result<(), RecipeError>;
    fn write_file(
        &self,
        path: &ContainedEntryPath,
        meta: &EntryMetadata,
        contents: &mut dyn std::io::Read,
    ) -> Result<u64, RecipeError>;
    fn finish(self: Box<Self>) -> Result<(), RecipeError>;
}
```

`JitterSource::sample` takes `&self`, not `&mut self`: `RecipeContext` holds
`&dyn` ports, and a `&mut self` method would force `&mut dyn` into the context
and collapse the shared-borrow design. Test doubles use interior mutability.
`ExtractionSink::write_file` sits at exactly four arguments because `&self`
counts toward `too-many-arguments-threshold = 4`; any future per-entry datum
goes into `EntryMetadata`, never into the signature.

## Revision note

2026-12-13 (ninth revision, rebase onto `main` at `832e7bfb`): the branch
gained #499, a stacked reconciliation of this plan with `main` at `b73b35b6`
(issue #209). It was replayed with the rest of the branch onto `832e7bfb`, and
the eighth revision was then reconciled with it hunk by hunk. #499's live
assertion-site table, its `source_spec_checksum_accepts_a_parsed_checksum` row,
its post-#439 parser-doctest guidance, and its `Integrity`-field red tests were
kept and re-verified unchanged at `832e7bfb`. Its "58 commits behind" note and
its size-budget instructions were superseded, because the rebase carries
`main`'s test and the rewritten guard comment. Since `f8b48922`, ADR serials
0017 and 0018 have been taken, so the new records move to 0019 and
0020. The toolchain is now `nightly-2026-12-03` under ADR-0018, with a stable
MSRV check for published crates only, and the cited `ci.yml` and `Makefile`
lines were refreshed. #499 also brought a CI change (the coverage ratchet's
conditional `ratchet-floor` for pull requests into non-`main` bases, an
`edited` pull-request trigger, the `coverage_ratchet_floor_test.py` workflow
contract, and the developers' guide text describing them). The formal review of
pull request 199 found it out of scope for a plan pull request, so it was
removed from this branch and carried to `main` separately. The same review
round fixed three plan defects: the lock lifetime now follows ADR-0011's
per-attempt rule, and Stage D amends ADR-0009 to match; archive sniffing
recognizes an uncompressed tar by its `ustar` marker, with an acceptance
fixture; and the `archives` feature enables `cap-std` for its extraction sink.

2026-12-10 (eighth revision, rebase onto `main` at `f8b48922`): 72 commits
landed, and with them every follow-up issue this plan raised: #208 (#439), #210
(ADR-0011), #211 (#447, ADR-0009), #212 (#438), #213 (#437, ADR-0008), #214
(#479), #215 (#404), #216 (#442), #217 (#452), #394 (#498), and #396 (#474).
The plan now records Stage 0 as delivered and marks which parts of M2, M3, and
M8 already exist, and rewrites "What exists today". It retargets every live
file and line reference to `f8b48922`, including `src/error.rs` →
`src/error/mod.rs`. It marks the overtaken observations as superseded instead
of deleting them, and replaces the Stage A assertion-site checklist with the
current sites. It reallocates the proposed ADRs, because 0006 to 0016 are
taken, and makes ADR-0011's acceptance part of approval (M0). It folds in
ADR-0009's three corrections, rewrites the Kani steps for the harness manifest,
the `kani-suite` checker, and the unfiltered `kani-pr` workflow, and adds the
formal-verification-ledger rows that #498's maintenance rule now requires. The
rebase hit one conflict: this branch's comment beside the `RecipeError` size
guard met #452's move of `src/error.rs` to `src/error/mod.rs`. The resolution
keeps the comment above the guard and points it at `main`'s
`recipe_error_size_budget_is_respected` test instead of saying that test was
still to come. Revision labels were also corrected, as two entries were both
called "fifth".

2026-12-05 (issue #209 reconciliation with `main` at `b73b35b6`): PR #439,
which resolved issue #208, has landed the inhabited `Checksum`, its
`sha256:<hex>` parser, `IntegrityFailure`, and the deletion of
`RecipeError::ChecksumUnsupported`, so M2 and M3 as written had become partly
historical. M2 now covers only `DigestSink` and `verify_file`; M3 covers
`TransferFailure`, `ArchiveFailure`, `FailureClass`, and
`RecipeError::class()`. The four-row catalogue is retained as the historical
pre-#439 record, and a current-state table pins the live sites to `b73b35b6`;
it adds the newer `source_spec_checksum_accepts_a_parsed_checksum` test that
the plan omitted and re-keys the parser row to its post-#439 home in
`src/newtypes/checksum.rs`. `ChecksumUnsupported` now survives only in the
compile-fail fixtures, where its absence is the asserted contract. The
size-budget test is recorded at `tests/error.rs:145` and the compile-time guard
at `src/error/mod.rs:328`; the branch is 58 commits behind `main` and must
merge it before Stage A. Also recorded that #442, #447, and #452 post-date the
branch base, and that ADR serials 0009-0012 are now taken.

2026-11-23 (issue #209 test provenance):
`recipe_error_size_budget_is_respected` exists on `main`, added by #439 for
issue #208, and this branch originally added a duplicate. Because the native
stack merges into `main`, the duplicate produced a conflict in
`chutoro-bench-datasets/tests/error.rs`; this layer now keeps only the
catalogue work. Its `tests/error.rs` has no size-budget test, so the
compile-time guard in `src/error.rs` is the only size check on this branch, and
the comment beside it says exactly that. Stage A inherits both
`recipe_error_size_budget_is_respected` and
`integrity_failure_boxed_payload_preserves_source` from `main` once #439 has
merged.

2026-11-23 (seventh revision, issue #210): re-verified the hash dependency and
made the read-back bound testable. `cargo tree -i sha2 -e all --workspace` and
`cargo tree -d --workspace` show a single `sha2 0.11.0` / `digest 0.11.3` /
`crypto-common 0.2.2` generation, reached from `rstest-bdd` through
`rust-embed` (and also through `i18n-embed`, which is a parallel dependent, not
a required hop). The ticket's `sha2 0.10` premise is therefore stale, and
locally generated chunk digests are rejected because they cannot authenticate
the pinned whole-file SHA-256. The decision is recorded in ADR 0011. The
Decision log now states the read-back budget: zero bytes for an uninterrupted
transfer, and for a resumed transfer the sum of the bytes each verification
attempt actually reads, bounded above by
`verification_attempts * expected_size` (an interrupted attempt contributes
only its partial read and the next starts from zero), plus at most one
additional transfer and one streaming hash for the single permitted clean
restart. The spent restart is recorded as a durable `clean_restarts` sidecar
counter, so a downloader recreated after an interrupted restart cannot spend a
second one. The `proptest` resume state machine is extended to count read-back
bytes, and the behavioural suite gains an N ≥ 2 interruption scenario with
downloader recreation, an interrupted-restart scenario, and an
interruption-during-verification scenario. The DEEP1B cost example is rebased
on the ticket's figures (about 0.3 h on NVMe or 1.2 h on EBS gp3 for one
read-back, against about 2.8 TB of repeated prefix re-reads). The
`property-tests` exclusion of `chutoro-bench-datasets` is recorded, with
workflow inclusion assigned to the 10.1.2 implementation stage.
`crypto_common::hazmat::SerializableState` is recorded under Alternatives
deferred with its trust, sensitivity, and `0.x` minor-line compatibility
caveats. Later review rounds tightened the accounting: the restart counter is
durable and its recovery update includes the current validator; the advisory
lock spans one attempt rather than the whole slot; a short staged file is the
restart window only while the counter is zero; and the verification window runs
from the first verification read to the publishing rename, so a pass that
completes its read and then stops before the rename costs that pass and its
replacement.

2026-11-21 (issue #209 catalogue corrections): Stage A now inherits
`recipe_error_size_budget_is_respected` and
`integrity_failure_boxed_payload_preserves_source` from `main`'s #439 instead
of defining either again on this branch, and the claim that `tests/error.rs`
contains only one test is marked as historical. The catalogue also
distinguishes a hypothetical inhabitation-only change from the M2 change as
planned, which inhabits `Checksum` and replaces the placeholder parser together.

2026-11-21 (sixth revision, review of #199): retired the checkpointed hasher
midstate. Review raised two points. The serialized state of the buffered
`Sha256` is 104 bytes, not 40, which is now recorded under Surprises &
discoveries. More importantly, a successfully deserialized midstate does not
prove that the staged prefix still holds the bytes it describes. The plan now
draws an explicit trust boundary: bytes hashed in-process as written are
trusted, and a resumed partial is re-hashed in full, under the lock, before
publication. With that re-hash in place the checkpoint saved nothing, so it was
removed along with its `hazmat` dependency, its sidecar field, and the
`HashCheckpoint` interface. The resume cost stays linear: one extra read per
resumed artefact.

2026-11-19 (fifth revision, issue #209 catalogue): re-derived the four
assertion sites that break when `Checksum` becomes inhabited and pinned them to
`e4b1c6f`, correcting the ticket's stale line numbers. Added the Stage A
catalogue checklist, recorded the constructor call sites that change only if a
signature changes, and stated the `trybuild` snapshot requirement. Also
recorded that `make test` runs the doctests while Nextest alone and
`make dev-test` do not.

2026-11-16 (fourth revision, rebase onto `main` at `2222257`): 17 further
commits landed. None touched `chutoro-bench-datasets`, the resolved versions of
`sha2`, `cap-std`, `rustix`, or `ureq`, the `Kani PR` path filter, or the
Makefile's Kani and Verus registrations, so the design is unchanged. Prover
installation in CI now goes through the shared `install-prover-tools` action,
which shifted the cited workflow line numbers; those were refreshed. Two issues
filed since the last revision tightened the verification story: #396
established that `kani` is not a required check on `main`, so the plan no
longer calls the widened path filter a merge gate and names harness files so
the filename-based inventory discovers them; and #394, on proofs disconnected
from production code, added a production-tie test for the Verus jitter proof.
ADRs moved to `docs/adrs/` with four-digit serials and `adr-0005` was allocated
to the Cranelift route, so the three new ADRs are renumbered and the ADR-0004
path is corrected.

2026-11-11 (third revision, rebase onto `main` at `14f1829`): 114 commits had
landed under the plan. Re-verified every cited fact against the new tree and
corrected the drift. Material changes: the lockfile now resolves `sha2 0.11`,
which persists SHA-256 midstate, so chunked digests were replaced by a
checkpointed hasher in the sidecar — this also fixes a latent flaw, since the
chunked design could not have produced the pinned whole-artefact digest without
re-reading the prefix; `sha2` is now required at `0.11` and the Dependabot
ignore entry is dropped. Issue #202 has closed and `make kani` now gates pull
requests behind a path filter, so the plan widens that filter and the
`kani-full` package list rather than treating the harnesses as developer
tooling. The `trybuild` fixtures moved to `chutoro-compile-contracts`, which is
now a dev-dependent and in Stage A's blast radius. Verus proofs register in the
Makefile's `VERUS_PROOF_FILES` because `scripts/run-verus.sh` is gone.
`cap-std` is 4.0.3 (still no locking), `ureq` is 3.5, the `dylint.toml`
exclusion wording and nextest counts were updated, and every line reference was
refreshed.

2026-08-16 (second revision): corrected the Kani claim in two places. The first
draft said "Kani is nightly only"; issue #202 establishes that `make kani` runs
in no workflow at all and `make kani-full` runs post-merge on `main` and does
not currently complete. The verification story is unchanged, but the plan now
states that the two new harnesses are developer tooling rather than a merge
gate, and must be run by hand at each stage boundary. Findings from this plan
were also filed as issues #208 through #217.

2026-08-16: first draft, incorporating a six-expert design review and eight
empirical checks against the working tree and live upstreams. The review
changed the design materially in seven places: HTTP protocol types moved out of
the domain layer so roadmap 10.1.4's object-store adapter need not fabricate
status codes; `RecipeContext` gained a builder accessor so the streaming ports
are reachable from a recipe at all; flat digests became chunked digests after
confirming `sha2 0.10` cannot persist hasher state; the staging sidecar gained
the expectation it was created for, to prevent a pin bump wedging every warm
cache; `Option<Checksum>` became a mandatory `Integrity` field with a greppable
unpinned escape hatch; the two proposed Verus proofs were cut as restatements
and replaced by one proof on the jitter arithmetic plus a proptest state
machine over attempt sequences; and the signature adapter was deferred to
roadmap 10.1.6 after confirming no dataset in §10.3 ships a signature. A
supply-chain stage was added because the repository has no advisory or licence
gate at all, and the work was split into three pull requests after calibrating
against 10.1.1's actual delivery cost.
