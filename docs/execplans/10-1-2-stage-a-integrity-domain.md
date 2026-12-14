# Execution plan (ExecPlan): roadmap 10.1.2 Stage A — integrity domain and pin contract

This ExecPlan is a living document. The sections `Constraints`, `Tolerances`,
`Risks`, `Progress`, `Surprises & discoveries`, `Decision log`, and
`Outcomes & retrospective` must be kept up to date as work proceeds.

Status: APPROVED (2026-12-14 by the user; M0 complete, implementation
beginning); IN PROGRESS (M2 to M4 delivered, M5 in the Stage A pull request)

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

- Stage A — this document — integrity domain and pin contract: milestones M2,
  M3, M4, and M5.
- [Stage B — resumable transfer](10-1-2-stage-b-resumable-transfer.md):
  milestones M6 to M11.
- [Stage C — archives, documentation, and final validation](
  10-1-2-stage-c-archives.md): milestones M12 to M16.

Stage A is the in-flight pull request; the other two are approved but not
started. Stage A delivers no network, archive, or streaming-transfer code, and
no user-facing documentation. The streaming ports and adapters are Stage B; the
archive formats and extraction policy are Stage C; the milestone-wide
documentation (M15) and the final roadmap tick (M16) belong to Stage C, because
the roadmap checkbox is ticked only when all three pull requests have landed.
This stage nevertheless fixes the trust-boundary and pin types that Stage B
depends on, so a decision here that changes the shape of `verify_file` or
`Integrity` must be cross-referenced in Stage B.

Some decisions recorded in this document were taken for the whole milestone.
Where that is so, the entry says so and the same entry appears in the sibling
plan it governs, because each plan must stand alone.

## Purpose / big picture

Roadmap item 10.1.2 makes a benchmark dataset recipe able to ask for a file
from the internet and get back bytes it is allowed to trust, without holding
the whole file in memory and without starting again from zero every time a
connection drops. Stage A delivers the part of that which needs no network and
no filesystem: the *integrity* half.

After Stage A, a recipe can declare a source with a pinned SHA-256 digest and a
pinned byte length, and the crate can verify bytes against that pin. Before
issue #208 landed through pull request #439, `Checksum::parse` produced a
placeholder and `SourceSpec.checksum` was an `Option` that both constructors
set to `None`, so the crate computed no digest anywhere and nothing refused
mismatched bytes. #439 delivered the inhabited `Checksum`, `DigestAlgorithm`,
and real hex parsing; Stage A adds the streaming digest façade, the
verification routine, the digest-mismatch error, the failure classification,
and the mandatory `Integrity` field that replaces `Option<Checksum>`. A recipe
can now both *name* a digest and have it enforced.

Observable success for this stage:

- `verify_file` streams a reader through a fresh digest sink and rejects any
  byte sequence that does not match a pinned `Checksum`, distinguishing a
  corrupted artefact from a read failure.
- `SourceSpec` carries a mandatory `Integrity` value, with `Pinned` holding both
  digest and length, `Signed` holding a signature specification the milestone
  expresses but does not verify, and `Unpinned { justification }` as a
  greppable escape hatch.
- `RecipeError` classifies every failure into a `FailureClass`, so Stage B's
  retry decisions have a stable input, while `size_of::<RecipeError>() <= 32`
  still holds.
- Running `cargo check -p chutoro-bench-datasets --no-default-features`
  succeeds, proving the domain layer compiles with no network, archive, or
  filesystem dependency.

The resumable streaming port and the archive extraction that complete roadmap
10.1.2 are Stages B and C; this stage ships the domain types and pin contract
they build on. Stage B's trust model needs the `RecipeError`/`IntegrityFailure`
split this stage introduces, as the Decision log entry of 2026-12-14 explains.

## Constraints

Hard invariants. Violation requires escalation, not a workaround.

- Keep every source file at or below 400 lines. Split modules before
  exceeding the limit.
- `size_of::<RecipeError>() <= 32` is asserted at compile time by the
  `const _` guard at the end of `chutoro-bench-datasets/src/error/mod.rs` and at
  test time by `recipe_error_size_budget_is_respected` in
  `chutoro-bench-datasets/tests/error.rs`. Both must survive. It is already
  fully consumed: `align = 8` means the tag takes 8
  bytes and the payload budget is 24, which `PortFailure` and
  `FetchSizeExceeded` already occupy exactly. A `Checksum` is 33 bytes on its
  own and cannot be stored inline under any arrangement.
- All filesystem access in this crate must go through `cap-std` /
  `cap_std::fs_utf8`. `chutoro_bench_datasets` appears in neither the
  `excluded_crates` nor the `excluded_paths` list for `no_std_fs_operations` in
  the root `dylint.toml` (verified: `excluded_crates` names only the four CI
  gate crates, and `excluded_paths` names specific modules in `chutoro_cli`,
  `chutoro_providers_dense`, and `chutoro_benches`). Whitaker will reject
  `std::fs` here. Do not add a new exclusion to escape this rule. Stage A's
  `verify_file` takes `impl std::io::Read`, so it performs no filesystem access
  itself and this constraint does not bite here; it binds the caller that opens
  the staged file, which is Stage B.
- The workspace denies `float_arithmetic`, `integer_division`, and
  `integer_division_remainder_used`. Backoff and jitter arithmetic must use
  integer shifts and multiply-shift, never floating point, division, or the
  remainder operator. Stage A writes no such arithmetic.
- The workspace also denies `indexing_slicing`, `unwrap_used`, `expect_used`,
  `panic_in_result_fn`, `unreachable`, `missing_const_for_fn`,
  `must_use_candidate`, `shadow_reuse`, `shadow_same`, `shadow_unrelated`,
  `use_self`, `option_if_let_else`, `needless_pass_by_value`, and
  `result_large_err`. Parsing must use `.get()`, not `[..]`.
- `clippy.toml` sets `too-many-lines-threshold = 70`,
  `cognitive-complexity-threshold = 9`, `too-many-arguments-threshold = 4`
  (which counts `&self`), and `excessive-nesting-threshold = 4`.
- Whitaker's `module_max_lines` (400) measures each file separately, not a
  directory total, so a large `error/` can be split across `mod.rs` and
  submodules rather than flattened. M3 relies on this.
- `RecipeContext::new` is a `pub const fn` with three positional arguments and
  eight call sites, including two `trybuild` fixtures (now in
  `chutoro-compile-contracts/tests/trybuild/`) and several doctests. Its
  signature must not change. New capabilities arrive through a builder method,
  not through additional constructor parameters.
- The recipe lifecycle stays synchronous, per ADR-0004. Asynchronous code is
  permitted only if fully contained inside one adapter, and the 10.1.1
  Tolerances already pre-authorized that for this milestone. Nothing in Stage A
  is asynchronous.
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

- Scope: if Stage A requires modifying more than 12 files outside
  `chutoro-bench-datasets/`, or more than 2,000 net lines, stop and escalate.
- Dependencies: the dependency set in `Interfaces and dependencies` is
  pre-authorized. Stage A adds exactly one, `sha2`. Adding **any** other crate
  requires stopping and escalating first.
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
- Network: no test may contact a host outside `127.0.0.1`. Stage A has no
  network path, so any test that appears to need one is a design error; stop
  and escalate.
- Ambiguity: if a design choice materially changes the public surface and this
  plan does not settle it, stop and present options with trade-offs.

## Risks

Stage A is pure and low-risk; the risks that matter for it are the error-budget
and public-surface ones. The streaming, resume, and archive risks belong to the
sibling plans.

- Risk: a digest-agreement test that only compares the crate's own streaming
  digest with a second run of the same `sha2` code proves nothing about
  correctness, and would let a wrong constant pass. Severity: medium.
  Likelihood: high if not designed in. Mitigation: the independent oracle is
  the pair of known-answer vectors (SHA-256 of the empty input and of `"abc"`)
  in `tests/integrity.rs`, which pin `sha2` against externally published
  digests; the proptest then checks consistency across a one-pass stream, a
  split stream, and `verify_file`. See the Surprises & discoveries entry.
- Risk: adding `DigestMismatch { expected, actual }` and the new
  `TransferFailure`/`ArchiveFailure` variants grows `RecipeError` past its
  32-byte budget, and the natural fix is to raise the assertion. Severity:
  high. Likelihood: medium. Mitigation: box each new payload behind one pointer
  per domain and add second-tier `<= 128` assertions on each sub-enum, keeping
  the 32-byte assertion intact; the Decision log records why the budget is kept.
- Risk: adding `sha2` to the crate makes the two committed compile-contract
  fixture lockfiles stale, failing `cargo package --locked` in hosted CI.
  Severity: medium. Likelihood: high (it happened). Mitigation: regenerate both
  fixture lockfiles by seeding from the workspace `Cargo.lock` and pruning with
  `cargo metadata --offline`, not `cargo update`; see the Surprises &
  discoveries entry.
- Risk: a new `trybuild` fixture is added but not registered in the pinned
  discovery set, failing `build-test` on an otherwise-correct change. Severity:
  low. Likelihood: high if not known. Mitigation: add every new
  `cases.pass(...)`/`compile_fail(...)` test to `COMPILE_CONTRACT_TESTS` in
  `tests/workflow_contracts/trybuild_override_test.py` in the same change.
- Risk: moving `Checksum` or `IntegrityFailure` to a tidier module churns
  merged public types and their compile-fail fixtures for no behavioural gain.
  Severity: medium. Likelihood: medium. Mitigation: reuse `main`'s layout where
  it stands and put only new code in new modules; the Decision log records this.
- Risk: the additivity of `RecipeError` variants breaks an exhaustive match in
  a downstream fixture. Severity: low. Likelihood: low. Mitigation: the
  `integrity_failure_exhaustive` compile-fail fixture deliberately asserts
  E0004 for a missing wildcard; re-run it and confirm its `.stderr` is
  unchanged rather than re-blessing a different error.

## Progress

- [x] M0 (planning): this ExecPlan reviewed and approved by the user, and
  ADR-0011 moved from Proposed to Accepted as part of that approval. Approved
  2026-12-14; implementation may begin. Implementation continues under this
  single roadmap checkbox.
- [x] M1 (supply chain, Stage 0): delivered on `main` by #479 (issue #214,
  2026-12-03): `deny.toml` with advisories, licences, and bans; the
  `bzip2-1.0.6` allowance; a single-generation ban on `digest`; `make deny`;
  and the `cargo-deny` CI job. Stage 0 needs no work on this branch; see the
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

Stages B and C carry their own progress in their plans
([Stage B](10-1-2-stage-b-resumable-transfer.md), [Stage C](10-1-2-stage-c-archives.md));
milestone-wide documentation and the final roadmap tick (M15, M16) are tracked
in Stage C.

## Surprises & discoveries

Recorded during planning and Stage A implementation. Entries are history: an
entry that later work overtook is marked superseded rather than deleted, so
that the reasoning behind each decision stays traceable. The observations below
are those that bear on Stage A; the resume, upstream-range, and archive
observations are recorded in the sibling plans that act on them.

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
  `cargo doc`, `cargo clippy`, and Whitaker. Impact: a filter-scoped
  `cargo nextest run -p chutoro-bench-datasets --all-features` (the profile's
  heavy setup scripts are filter-scoped to the benches and compile-contracts
  binaries, so this run only executes the fast `fetch-locked` script) and
  `cargo test --doc -p chutoro-bench-datasets` were run as *supplemental*
  evidence: 121/121 and 87/87 passed. They do not replace the required
  workspace `make test` gate, which stays outstanding until it passes — here in
  hosted `build-test` CI, which the PR must show green before merge. The local
  full run should still be repeated once the host is quiet.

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
- Observation (resolved 2026-12-03 by #479, issue #214): the repository had no
  supply-chain gate at all. Evidence: no `deny.toml`, no `audit.toml`, and none
  of the eight workflows in `.github/workflows/` runs `cargo-deny`,
  `cargo-audit`, or any advisory check. Impact: Stage 0 exists.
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

Entries that govern Stage A are recorded here, including those taken for the
whole milestone where they decide something Stage A ships. Entries that govern
only the streaming, resume, or archive work are recorded in the sibling plans.
The entries below are reproduced in the sibling plans they also govern, so each
plan can be read alone.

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
  type the sketch fixed. Cross-reference: Stage B's clean-restart budget
  depends on this split; see [Stage B](10-1-2-stage-b-resumable-transfer.md).

- Decision (2026-12-14, split): split the single 10.1.2 ExecPlan into three
  per-stage plan documents, one per pull request. Rationale: a downstream
  readiness contract assesses each pull request against the whole of its own
  plan, and an undivided three-stage plan gives the Stage A pull request no
  gap-free plan to be assessed against. Each stage is already independently
  reviewable and gated, as the 2026-08-16 three-pull-request decision records,
  so giving each its own document changes no delivery boundary. The roadmap
  checkbox and milestone numbers are unchanged, and
  `docs/execplans/10-1-2-shared-download-primitives.md` remains as an index.
  Date/Author: 2026-12-14, documentation agent, on the plan author's
  instruction.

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
- Decision (carried out on `main` by #439): delete
  `RecipeError::ChecksumUnsupported` rather than repurpose it. Rationale:
  repurposing keeps a name saying "unsupported" attached to a failure that is
  usually "malformed hex", and — decisively — any
  `matches!(e, ChecksumUnsupported)` would silently change meaning instead of
  failing to compile. Deletion is a hard compile error at all three sites.
  Date/Author: 2026-08-16, plan author, after design review.
- Decision: `SourceSpec` gains a mandatory `Integrity` field, replacing
  `Option<Checksum>`. `Integrity::Unpinned { justification: &'static str }` is
  the escape hatch. Rationale: `Option::None` is unsearchable, and both current
  constructors hardcode it, so "unverified" is not merely the default but the
  only reachable state. A greppable `Integrity::Unpinned` makes an audit
  complete. A parallel `PinnedSource` type was rejected because
  `DatasetRecipe::sources` returns `&[SourceSpec]`, so a second type forks that
  contract across thirteen downstream recipes with no compile-time check that
  each chose correctly. Putting `size_bytes` in the same variant as `checksum`
  keeps the two facts together, but it does **not** by itself enforce ordering:
  `verify_file` takes a `Checksum` and never sees `size_bytes`, so a caller that
  wants the length-before-digest retry rule must check the pinned length first.
  Stage B is responsible for that pre-check on the transfer path, before calling
  `verify_file`; Stage A only documents the obligation. Date/Author: 2026-08-16,
  plan author, after design review; ordering caveat added 2026-12-14.
- Decision: keep the 32-byte `RecipeError` budget and box one struct pointer
  per domain, rather than raising the assertion. Rationale:
  `clippy::result_large_err` defaults to a 128-byte threshold and `clippy.toml`
  does not override it, so the existing 32-byte assertion is a self-imposed
  constraint four times stricter than the denied lint. That makes keeping it a
  free choice. Three new variants each costing 8 bytes of payload preserve the
  assertion, and second-tier `<= 128` assertions on each sub-enum bound the
  headroom rather than leaving it unmeasured. Date/Author: 2026-08-16, plan
  author, after design review.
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
- Decision: no `subtle` dependency; `Checksum` keeps its derived `PartialEq`.
  Rationale: a derived `==` beside a constant-time-comparison dependency is a
  manifest that lies about the threat model, and the derived operator is what
  callers would actually invoke. There is no secret and no repeated-query
  oracle here: the expected digest comes from an in-repo manifest and the
  attacker supplies the artefact, not the expectation. Date/Author: 2026-08-16,
  plan author, after design review.
- Decision: add `sha2 = "0.11"` as an unconditional dependency of
  `chutoro-bench-datasets`, because integrity is domain, not infrastructure.
  Rationale: `sha2 0.11` unifies with the existing lockfile entry reached
  through `rstest-bdd -> rust-embed -> rust-embed-utils` (`rstest-bdd` declares
  `rust-embed` directly; `i18n-embed` is a parallel dependent of `rust-embed`,
  not a required hop), so the crate adds no second `digest` generation to the
  build, and `deny.toml`'s single-generation ban keeps it that way.
  `sha2 0.11.0` requires Rust 1.85; the workspace no longer declares a
  `rust-version` (`20777aab`), the pinned toolchain is `nightly-2026-12-03`
  (ADR-0018) with a stable MSRV check only for published crates, and
  `chutoro-bench-datasets/Cargo.toml` declares none, so nothing constrains it.
  No `blake3` or other algorithm is added in this milestone. Date/Author:
  2026-08-16, plan author; rationale re-derived 2026-11-23 and recorded under
  Surprises & discoveries.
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
differently.

Stage A delivery note (2026-12-14): M2 to M4 are delivered and M5's local
validation is complete, with hosted CI green on every required check. The
retrospective proper is recorded at M16 in
[Stage C](10-1-2-stage-c-archives.md), but two Stage A lessons belong here.
First, the environment's compile-admission saturation, not the code, is now a
routine cause of an incomplete local `make test`; a focused crate run plus the
documented environment-stall diagnosis is the accepted substitute, and hosted
CI is the backstop. Second, three hosted-CI-only failures (two fixture
lockfiles and one pinned discovery set) show that a dependency or fixture
change has workspace-wide consequences that a crate-local run cannot reveal;
budget for a hosted round on any change that touches `Cargo.toml` or
`chutoro-compile-contracts`.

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
expected to yield — here, a SHA-256 digest and a byte length. Stage A is what
makes a pin exist and enforceable; a reader who wants the network behaviour
built on top of it should read [Stage B](10-1-2-stage-b-resumable-transfer.md).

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
`cfg(not(windows))`). There is no `sha2` on `main`, so no code computes a
digest; Stage A adds `sha2`.

What 10.1.1 deliberately left for this milestone, and what of it Stage A
delivers: `Checksum` is now inhabited and parses (#439), but on `main`
`SourceSpec.checksum` is still `Option<Checksum>`, documented as "Fetch-time
verification remains part of roadmap item `10.1.2`", and both constructors set
it to `None`. Stage A replaces that field with `SourceSpec.integrity`. On
`main`, `IntegrityFailure` has four parse-failure variants and no
digest-mismatch variant; Stage A adds `DigestMismatch`. ADR-0004 still records
that archive extraction is deferred and that 10.1.1 introduces no public
`Extractor` port; Stage C amends that ADR. Its 2026-11-22 and 2026-11-24
addenda record the `Checksum` and `PartialState` changes.

### Relevant documentation to consult while implementing

- `docs/benchmark-dataset-retrieval.md`, especially §3.2 (this item's source of
  truth), §3.1 (the integrity rules Stage A implements), and §5 (the cost
  model).
- `docs/adrs/adr-0004-bench-dataset-recipe-trait.md` for the existing port and
  phase decisions, which this milestone amends in Stage C.
- `docs/adrs/adr-0009-staging-lock-via-rustix-flock.md` for the staging lock,
  and `docs/adrs/adr-0011-resumable-download-verification-trust-model.md` for
  the resume and verification trust model that reads the split Stage A
  introduces.
- `docs/chutoro-design.md` for project-wide design conventions.
- `docs/property-testing-design.md` §6.2 for property-test layout conventions.
- `docs/rust-testing-with-rstest-fixtures.md` and
  `docs/rust-doctest-dry-guide.md` for test and doctest conventions.
- `docs/reliable-testing-in-rust-via-dependency-injection.md` for the injected
  clock and environment pattern.
- `docs/complexity-antipatterns-and-refactoring-strategies.md` before
  extracting helpers.
- `docs/developers-guide.md` §"Benchmark dataset recipes".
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
- `proptest` for the property suites.
- `arch-supply-chain` for the `deny.toml` gate that every added dependency must
  pass.
- `execplans` for this document's envelope.
- `commit-message` and `pr-creation` at the stage boundary.

## Plan of work

This document covers one of three stages in a four-stage delivery. Stage 0 (M1)
is already delivered on `main`. Stage A — this plan — is pure: no network, no
filesystem, no archives. It ends with `make check-fmt`, `make lint`,
`make test`, then `coderabbit review --agent`, then a commit, then the Stage A
pull request. Stages B and C follow in
[their own plans](10-1-2-stage-b-resumable-transfer.md); do not begin Stage B
until Stage A's gates are green and its pull request is open or merged.

### Stage 0: supply chain (M1) — delivered on `main`

Stage 0 needs no work here. #479 (issue #214) delivered it on `main` on
2026-12-03:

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
Decision log records this. Every dependency added in Stage A must pass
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
`verify_file(reader: impl Read, expected: &Checksum) -> Result<(), RecipeError>`
(implemented as `RecipeError`, not the `IntegrityFailure` in the original
sketch — see the Decision log), which streams the reader through a fresh
`DigestSink` in fixed-size buffers and compares the result with `expected`. It
is the only path by which a resumed partial reaches publication, so it must not
trust any state other than the bytes it reads. Property-test that, over
arbitrary contents and arbitrary interruption points, the digest from streaming
the bytes in one pass, the digest from `verify_file` over the assembled bytes,
and the reference SHA-256 all agree. Add a mutation case: flip one byte
anywhere in the input, and `verify_file` must return a digest mismatch.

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

- [x] M2/M3: after merging `main`, confirm #439's checksum types, parser,
  `IntegrityFailure`, and `ChecksumUnsupported` deletion are present (satisfied
  on `main` at `b73b35b6`); do not redefine them. Confirmed present; #439's
  parser and error types are unchanged by this branch.
- [x] M4: update `source_spec_with_role_sets_role_and_no_checksum`
  (`tests/newtypes.rs:47`). Renamed to
  `source_spec_with_role_sets_role_and_defaults_unpinned` and now asserts the
  `Integrity::unpinned` default.
- [x] M4: rewrite `source_spec_checksum_accepts_a_parsed_checksum`
  (`tests/newtypes.rs:59-61`) for `integrity`, keeping its intent: a
  default-constructed spec is not pinned, and a pin, once set, reads back
  unchanged. Rewritten as `source_spec_integrity_accepts_a_pin`.
- [x] M4: update the `SourceSpec::primary` doctest
  (`src/newtypes/mod.rs:213`). Now asserts the `Integrity::unpinned` default.
- [x] M4: update the `SourceSpec::with_role` doctest
  (`src/newtypes/mod.rs:237`). Now asserts the `Integrity::unpinned` default.
- [x] M4: keep the `Checksum::parse` doctest
  (`src/newtypes/checksum.rs:176-188`) green as one unit, keeping `expect_err`
  and `matches!` together. Left unchanged and green.
- [x] M3: replace the `Checksum::parse` doctest. Done on `main` by #439; the
  doctest now lives in `src/newtypes/checksum.rs`.
- [x] M3: delete the production `ChecksumUnsupported` sites. Done on `main` by
  #439; guarded by `trybuild/checksum_unsupported_variant_removed.rs`.
- [x] M4: if a constructor signature changes, update
  `src/testing/stub_recipe.rs:48`, `tests/recipe_lifecycle.rs:276` and
  `chutoro-compile-contracts/tests/trybuild/ordered_recipe_support.rs:30`, and
  confirm `dataset_recipe_skip_phase.stderr` still shows the phase-order E0308.
  The constructor signatures did not change (the new capability is the additive
  `with_pin`/`with_integrity` builders), so these call sites are untouched and
  the snapshot still shows the phase-order E0308.
- [x] M5: verify every row with `make test` (which runs `make test-doc`), not
  Nextest alone. Verified: hosted `build-test` passes the full `make test`
  including doctests and the trybuild fixtures.

Stage A validation: the red tests now pass; `make check-fmt`, `make lint`,
`make test` all green; `coderabbit review --agent` clean or findings resolved.

## Concrete steps

Run everything from the repository root, on branch
`10-1-2-shared-download-primitives`. Capture every gate to a log, because the
terminal truncates long output:

```bash
LOG=/tmp/$ACTION-chutoro-$(git branch --show-current).out
```

Per-stage loop. `set -o pipefail` (and `set -e`) is required: a bare
`make ... | tee` pipeline reports `tee`'s status, so a failing gate would look
green and the sequence would run on. With `pipefail`, the gate's non-zero exit
propagates and `set -e` stops the sequence at the first failure.

```bash
set -euo pipefail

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
```

# Architecture fitness: the domain must compile with no infrastructure. Stage A
# has no archives feature yet, so only the features that exist are checked.
cargo check -p chutoro-bench-datasets --no-default-features --lib
cargo check -p chutoro-bench-datasets --no-default-features --features http

# Supply chain and docs.
make deny
make markdownlint
make nixie
mbake validate Makefile

coderabbit review --agent
```

`make test` is the required gate and is not replaced by a focused run. When the
host's compile-admission queue makes the workspace-wide warm-ups impractical, a
filter-scoped `cargo nextest run -p chutoro-bench-datasets --all-features` plus
`cargo test --doc -p chutoro-bench-datasets --all-features` is *supplemental
evidence* only: it exercises the crate under change quickly, but the required
workspace gate stays outstanding until the full `make test` has run and passed,
either locally or in hosted `build-test` CI, which the PR must show green before
merge.

Expected transcript shape at the Stage A boundary:

```plaintext
$ make test
    Starting NNN tests across MM binaries
        PASS [   0.030s] chutoro-bench-datasets integrity::checksum_parse_round_trips
        PASS [   0.412s] chutoro-bench-datasets integrity::verify_file_rejects_a_flipped_byte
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
variant. Stage A adds `verify_file` as an available whole-file verifier: the
same bytes, streamed in one pass or read back from a resumed partial, produce
the same digest, and a single flipped byte is rejected. It does not yet route
publication through the check; Stage B wires it in. A read failure during
verification returns `RecipeError::PortIo`, and its class follows the
`std::io::ErrorKind` (`TimedOut`, `WouldBlock`, `Interrupted` are `Transient`;
other kinds are `Local`), so a disk fault is never reported as tampering.
`size_of::<RecipeError>()` is still at most 32, asserted both at compile time
and in `recipe_error_size_budget_is_respected`.

**Pin contract.** A `SourceSpec` constructed by either constructor carries
`Integrity::Unpinned` with the documented default justification; `with_pin` and
`with_integrity` set a `Pinned` value that reads back unchanged;
`make audit-unpinned` lists every unpinned declaration with its justification. A
`RecipeError` produced by a digest mismatch reports `class() == Pin` and
`is_retryable() == false`; a read failure reports the matching `Transient` or
`Local` class.

**Fitness.**
`cargo check -p chutoro-bench-datasets --no-default-features --lib` succeeds,
proving the domain layer compiles with no network or archive dependency.

Quality criteria:

- Tests: `make test` passes with zero failures and zero warnings.
- Lint: `make check-fmt` and `make lint` exit 0. Clippy warnings are denied.
- Mutation check: deliberately break one production rule — for example, make
  `verify_file` compare only the first byte of the digest — and confirm a test
  fails with a meaningful message. Restore. Done on 2026-12-14: replacing
  `verify_file`'s `if &actual == expected` with
  `if true || &actual == expected` made
  `verify_file_rejects_a_single_flipped_byte`,
  `verify_file_rejects_truncated_input`, and the
  `verify_file_rejects_any_single_byte_mutation` property all fail with clear
  assertions; the mutant was reverted (`git diff` clean) and the three pass
  again. The failed property run wrote a `proptest-regressions` seed; it was
  deleted rather than committed, because the seed reproduces a failure of the
  mutant build and guards nothing once the mutant is gone. A seed is committed
  only when it shrinks a failure of the shipping code.
- Supply chain: `make deny` exits 0.
- Docs: `make markdownlint` and `make nixie` exit 0.
- Network: no test contacts anything outside `127.0.0.1`. Stage A has no
  network path, so this holds trivially.

## Idempotence and recovery

Every step is re-runnable. Gates are read-only except `make fmt`, which
rewrites formatting.

If Stage A goes wrong, `git restore` the affected files; nothing outside the
repository is mutated. Tests write only to `tempfile` directories. Stage A's
pull request is its own rollback point: reverting it does not disturb Stages B
or C, which are later pull requests.

If a property test fails, the minimal case is written to
`proptest-regressions/`; commit that file so the case is guarded against
regression.

## Artefacts and notes

Error layout measurements, which drive the boxing decision:

```plaintext
RecipeError                  size=32 align=8   <- budget fully consumed
PortFailure                  size=24           <- largest existing payload
Checksum{alg,[u8;32]}        size=33           <- over budget on its own
{expected,actual,alg}        size=65
```

## Interfaces and dependencies

Dependencies to add to `chutoro-bench-datasets/Cargo.toml` for this stage. The
list is exhaustive and pre-authorized; anything else requires escalation. The
`ureq`, `tar`, `flate2`, `bzip2`, `liblzma`, and `metrics` dependencies belong
to the sibling plans; Stage A adds only `sha2`. `cap-std` and `rustix` already
exist on `main` for the `http` feature.

```toml
[dependencies]
sha2    = "0.11"
```

`sha2` is unconditional because integrity is domain, not infrastructure.
`sha2 0.11` unifies with the existing lockfile entry reached through
`rstest-bdd -> rust-embed -> rust-embed-utils` (`rstest-bdd` declares
`rust-embed` directly; `i18n-embed` is a parallel dependent of `rust-embed`,
not a required hop), so the crate adds no second `digest` generation to the
build. The `digest` single-generation ban in `deny.toml:97-102` keeps it that
way. `sha2 0.11.0` requires Rust 1.85; the workspace no longer declares a
`rust-version` (`20777aab`), the pinned toolchain is `nightly-2026-12-03`
(ADR-0018) with a stable MSRV check only for published crates, and
`chutoro-bench-datasets/Cargo.toml` declares none, so nothing constrains it.

Signatures below are the Stage A contract. The streaming ports, `RangeFetcher`,
`PartialStore`, `ExtractionSink`, and the `RecipeContext` transfer accessors
belong to the sibling plans.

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
```

## Revision note

2026-12-14 (split into per-stage plans): this document was extracted from
`docs/execplans/10-1-2-shared-download-primitives.md`, which remains as an
index, so that the Stage A pull request is assessed against a complete plan of
its own. It carries M2 to M5, the Stage A constraint and risk set, the
assertion-site catalogues, and every Decision-log entry that governs Stage A;
milestone-wide entries that also govern Stage B or C are reproduced in those
plans. No requirement was summarized away. The split entry is recorded in the
Decision log above.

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
file and line reference to `f8b48922`, including `src/error.rs` ->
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

2026-11-21 (issue #209 catalogue corrections): Stage A now inherits
`recipe_error_size_budget_is_respected` and
`integrity_failure_boxed_payload_preserves_source` from `main`'s #439 instead
of defining either again on this branch, and the claim that `tests/error.rs`
contains only one test is marked as historical. The catalogue also
distinguishes a hypothetical inhabitation-only change from the M2 change as
planned, which inhabits `Checksum` and replaces the placeholder parser together.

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
