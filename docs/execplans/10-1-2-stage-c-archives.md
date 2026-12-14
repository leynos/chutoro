# Execution plan (ExecPlan): roadmap 10.1.2 Stage C — archives, documentation, final validation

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
- [Stage B — resumable transfer](10-1-2-stage-b-resumable-transfer.md):
  milestones M6 to M11, not started.
- Stage C — this document — archives, documentation, and final validation:
  milestones M12 to M16.

Stage C is the last pull request, and it carries the milestone-wide work. Its
first half (M12 to M14) delivers archive format sniffing, entry-path
containment, the expansion budget, the tar walker and decoder adapters, the
cap-std extraction sink, and the adopt-in-place path. Its second half (M15) is
the documentation the whole milestone requires — the two new ADRs, the ADR-0011
status and amendment, the ADR-0004 and ADR-0009 amendments, the users' and
developers' guides, `docs/contents.md`, `docs/repository-layout.md`, and
`docs/benchmark-dataset-retrieval.md` §3.2. Its last milestone (M16) is the
final validation that ticks roadmap 10.1.2. **M15 and M16 belong to Stage C
because the roadmap checkbox is ticked only when all three pull requests have
landed.** They are not delivered with Stage A or B; those plans cross-reference
this one.

Stage C builds on both earlier stages: it extracts the artefacts Stage B stages
and verifies, and it documents both. Its archive domain reuses the
`FailureClass` and `ArchiveFailure` declarations Stage A ships.

Some decisions recorded in this document were taken for the whole milestone.
Where that is so, the entry says so and the same entry appears in the sibling
plan it governs, because each plan must stand alone.

## Purpose / big picture

Roadmap item 10.1.2 makes a benchmark dataset recipe able to ask for a file
from the internet and get back bytes it is allowed to trust, without holding
the whole file in memory and without starting again from zero every time a
connection drops. Stage C delivers the final two pieces: archive extraction and
the milestone's documentation.

After Stage C, a recipe can unpack a `.tar`, `.gz`, `.bz2`, or `.xz` archive
into a destination directory, with entries that try to escape that directory
refused rather than silently skipped, and with a bound on how much data
extraction may produce. A bare file that is neither compressed nor a tar — the
common case for ANN-Benchmarks `.hdf5` and DEEP1B `.bvecs` — is adopted in
place with no copy. And when the work is done, the users' guide, developers'
guide, ADRs, roadmap, and retrieval design all describe what shipped.

Observable success for this stage:

- A `.tar.gz` fixture containing a `../escape` entry causes a hard error naming
  the rejected entry, not a silent skip.
- A `.tar.gz` whose expansion exceeds a test-only budget aborts with
  `ArchiveFailure::BudgetExceeded` naming which cap was hit.
- A bare `.hdf5`-shaped file is adopted in place with no copy.
- Every milestone gate is green, the new ADRs are written, the users' and
  developers' guides are updated, and `docs/roadmap.md` ticks 10.1.2.

The archive formats are the last user-visible behaviour of the milestone; the
documentation and final validation close it out.

## Constraints

Hard invariants. Violation requires escalation, not a workaround.

- Keep every source file at or below 400 lines. Split modules before
  exceeding the limit.
- `size_of::<RecipeError>() <= 32` is asserted at compile time by the `const _`
  guard at the end of `chutoro-bench-datasets/src/error/mod.rs` and at test
  time by `recipe_error_size_budget_is_respected` in
  `chutoro-bench-datasets/tests/error.rs`. Both must survive. Stage A's
  `ArchiveFailure` is declared empty at exactly 8 bytes of payload, so Stage C
  spends no further budget by adding variants to it; keep it boxed behind one
  pointer.
- All filesystem access in this crate must go through `cap-std` /
  `cap_std::fs_utf8`. `chutoro_bench_datasets` appears in neither the
  `excluded_crates` nor the `excluded_paths` list for `no_std_fs_operations` in
  the root `dylint.toml` (verified: `excluded_crates` names only the four CI
  gate crates, and `excluded_paths` names specific modules in `chutoro_cli`,
  `chutoro_providers_dense`, and `chutoro_benches`). Whitaker will reject
  `std::fs` here. Do not add a new exclusion to escape this rule. The
  extraction sink and the entry-path sanitizer both fall under it.
- The workspace denies `float_arithmetic`, `integer_division`, and
  `integer_division_remainder_used`. The expansion budget's arithmetic must use
  integer shifts and checked operations, never floating point, division, or the
  remainder operator.
- The workspace also denies `indexing_slicing`, `unwrap_used`, `expect_used`,
  `panic_in_result_fn`, `unreachable`, `missing_const_for_fn`,
  `must_use_candidate`, `shadow_reuse`, `shadow_same`, `shadow_unrelated`,
  `use_self`, `option_if_let_else`, `needless_pass_by_value`, and
  `result_large_err`. Tar-header and path parsing must use `.get()`, not `[..]`.
- `clippy.toml` sets `too-many-lines-threshold = 70`,
  `cognitive-complexity-threshold = 9`, `too-many-arguments-threshold = 4`
  (which counts `&self`), and `excessive-nesting-threshold = 4`.
  `ExtractionSink::write_file` sits at exactly four arguments for this reason.
- The recipe lifecycle stays synchronous, per ADR-0004. Asynchronous code is
  permitted only if fully contained inside one adapter, and the 10.1.1
  Tolerances already pre-authorized that for this milestone. Nothing in Stage C
  is asynchronous.
- Do not modify `chutoro-benches`, `chutoro-core`, `chutoro-cli`, or
  `chutoro-providers/*`.
- Do not define the serialized manifest file format. That is roadmap 10.1.3.
  This milestone ships in-memory pin types only, and adds no `serde`
  dependency. The archive entry-path type deliberately has no `Deserialize` for
  this reason.
- Do not build the cross-recipe cache index. That is roadmap 10.1.5.
- Follow guidance from `docs/chutoro-design.md`,
  `docs/benchmark-dataset-retrieval.md` §3.2, `docs/property-testing-design.md`,
  `docs/complexity-antipatterns-and-refactoring-strategies.md`,
  `docs/rust-testing-with-rstest-fixtures.md`, `docs/rust-doctest-dry-guide.md`,
  `docs/reliable-testing-in-rust-via-dependency-injection.md`, and
  `docs/documentation-style-guide.md`.
- Documentation adheres to the
  [documentation style guide](../documentation-style-guide.md): ADRs follow its
  template and the `docs/adrs/adr-nnnn-title-slug.md` naming convention, and
  Markdown follows the repository's wrapping rules (`make fmt`,
  `make markdownlint`, `make nixie`).

## Tolerances (exception triggers)

- Scope: if any single stage requires modifying more than 12 files outside
  `chutoro-bench-datasets/`, or more than 2,000 net lines within a stage, stop
  and escalate. M15's documentation edits are counted per pull request, not per
  milestone.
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
- Network: no test may contact a host outside `127.0.0.1`. Stage C has no
  network path, so any test that appears to need one is a design error; stop
  and escalate.
- Ambiguity: if a design choice materially changes the public surface and this
  plan does not settle it, stop and present options with trade-offs.

## Risks

- Risk: the extraction path silently drops a malicious entry instead of
  refusing the archive, so a pinned dataset extracts to something different
  from what the pin describes while reporting success. Severity: high.
  Likelihood: high if `Archive::unpack` is used. Mitigation: the tar walker
  drives `entries()` directly and never calls `Archive::unpack`, and treats the
  `Entry::unpack_in` `Ok(false)` "silently skipped for containing `..`" signal
  as a hard error.
- Risk: a malicious archive escapes the destination directory, which is the
  classic tar-slip vulnerability. Severity: high. Likelihood: high if the entry
  path is not contained by construction. Mitigation: `ContainedEntryPath` is
  constructible only through its sanitizer, with no public constructor, no
  `From<Utf8PathBuf>`, no `Default`, and no `Deserialize`.
- Risk: a decompression bomb exhausts disk or memory. Severity: high.
  Likelihood: medium. Mitigation: wrap the decompressor — not the compressed
  reader — in `Read::take`, charge the declared logical size before writing and
  the observed bytes after, and set `liblzma`'s memory limit explicitly, since
  it defaults to `u64::MAX` and the dictionary is allocated up front.
- Risk: a sparse tar entry declares a huge logical size while producing few
  observed bytes, defeating a meter that charges only what it copies. Severity:
  high. Likelihood: medium. Mitigation: reject sparse entries outright,
  alongside symlink, hardlink, and device entries.
- Risk: a pre-POSIX (V7) tar is not detected and a bare binary dataset is
  misclassified as an archive, or vice versa. Severity: medium. Likelihood:
  low. Mitigation: sniff magic bytes, not extensions, in two layers, and treat
  a file with neither compression magic nor a `ustar` header as
  `ArchiveFormat::None`. Let the recipe override the sniff with a `Hint` for
  the two cases magic cannot decide: a `.bvecs` row that contains `ustar\0` at
  offset 257 by chance (`Hint::Bare`, keeping zero-filled or `ustar`-matching
  bare data out of the tar walker), and a zero-filled leading block
  (`Hint::Archive`, which reads it as a valid empty tar and extracts zero
  entries rather than adopting it as bare bytes). A V7 tar is not detected; a
  header-checksum heuristic would misclassify genuine bare datasets as
  archives, which is worse, so the limitation is documented rather than guessed
  at.
- Risk: a half-extracted temporary directory is reused after a crash, producing
  a destination that is neither the old nor the new contents. Severity: high.
  Likelihood: medium. Mitigation: never resume a half-extracted temporary
  directory; delete and re-extract.
- Risk: `rename(2)` on a directory fails with `ENOTEMPTY` when the destination
  exists, and treating every such failure as fatal makes re-extraction
  non-idempotent. Severity: medium. Likelihood: high if not known. Mitigation:
  treat `ENOTEMPTY` on the destination as success **only after confirming the
  destination matches the archive's expected contents**; a non-empty but wrong
  destination is an error, not idempotent success. Say so in a comment.
- Risk: bzip2's pure-Rust backend `libbz2-rs-sys` ships under the non-SPDX
  `bzip2-1.0.6` licence and will be flagged by any downstream licence scanner.
  Severity: low. Likelihood: high. Mitigation: in place. #479 already records
  the allowance with a rationale (`deny.toml:62-64`), ahead of the crate
  entering the lockfile, and every dependency this stage adds must pass
  `make deny`.
- Risk: the milestone's documentation drifts from the delivered surface, so the
  users' guide, developers' guide, roadmap, and retrieval design describe a
  plan rather than what shipped. Severity: medium. Likelihood: high if left to
  memory. Mitigation: M15 is a milestone of its own, delivered after M12 to
  M14, and its acceptance is that every listed document is updated and every
  gate is green.

## Progress

Stage C's own milestones are unchecked; Stage 0 and Stages A and B are shown
for context. The Stage A plan records its evidence in full; Stage B is not yet
implemented.

- [x] M0 (planning): the ExecPlan reviewed and approved by the user, and
  ADR-0011 moved from Proposed to Accepted as part of that approval. Approved
  2026-12-14.
- [x] M1 (supply chain, Stage 0): delivered on `main` by #479 (issue #214,
  2026-12-03): `deny.toml` with advisories, licences, and bans; the
  `bzip2-1.0.6` allowance; a single-generation ban on `digest`; `make deny`;
  and the `cargo-deny` CI job.
- [x] Stage A (M2 to M5, integrity domain and pin contract): delivered in the
  in-flight Stage A pull request; see
  [its plan](10-1-2-stage-a-integrity-domain.md).
- [ ] Stage B (M6 to M11, resumable transfer): not started; tracked in
  [its plan](10-1-2-stage-b-resumable-transfer.md). It delivers the streaming
  ports, resume decision, retry schedule and Verus proof, adapters, wiring, and
  test suite this stage's extraction runs after.
- [ ] M12 (archive domain, Stage C): `ArchiveFormat` sniffing including
  `ArchiveFormat::None` and the recipe-supplied `Hint` (Bare/Archive/Auto) that
  disambiguates bare binary from a tar header and empty tar from zero padding,
  `ContainedEntryPath`, `EntryPolicy`, `ExpansionBudget`/`ExpansionMeter`.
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
that the reasoning behind each decision stays traceable. The observations below
are those that bear on Stage C's archive and documentation work; the integrity,
dependency, and transfer observations are recorded in the sibling plans that
act on them.

- Observation (2026-12-10, rebase onto `main` at `f8b48922`): every follow-up
  issue this plan filed has landed or closed on `main`, so the starting tree
  for implementation is substantially different from the one the plan was
  drafted against. Evidence:

  | Issue | Landed as            | What it delivered                                                                                                                                         | Effect on this plan                                                |
  | ----- | -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
  | #208  | #439                 | Inhabited `Checksum`, `DigestAlgorithm`, real `Checksum::parse` (not `const`), boxed `IntegrityFailure` for parse failures, `ChecksumUnsupported` deleted | Stage A's foundation; not touched here                             |
  | #210  | `328aacb7`, ADR-0011 | The resumable-download trust model, status **Proposed** at the time; **Accepted** at M0 (2026-12-14)                                                      | M15 amends it with this milestone's additions                      |
  | #211  | #447, ADR-0009       | `transfer::StagingLock` and `LockPolicy` over `rustix::fs::flock`, behind the `http` feature                                                              | M15 amends ADR-0009's lock-lifetime correction                     |
  | #212  | #438                 | Range-request evidence recorded in `docs/benchmark-dataset-retrieval.md` §3.2.1                                                                           | M15 updates §3.2 from planned to delivered                         |
  | #213  | #437, ADR-0008       | GloVe comes from ANN-Benchmarks HDF5; `.zip` is excluded from 10.1.2 and 10.3.10                                                                          | The ZIP question is settled; no roadmap note is needed             |
  | #214  | #479                 | `deny.toml`, `make deny`, CI `cargo-deny` job, `bzip2-1.0.6` allowance, `digest` single-generation ban                                                    | Every dependency this stage adds must pass it                      |
  | #215  | #404                 | Proof-cost guidance for Verus and Kani                                                                                                                    | None                                                               |
  | #216  | #442                 | `PartialState::orphaned_cache_key` removed                                                                                                                | Not touched here                                                   |
  | #217  | #452                 | `CleanupFailure` retains the phase error; `src/error.rs` became `src/error/`                                                                              | Not touched here                                                   |
  | #394  | #498                 | `docs/formal-verification-ledger.md`, with a maintenance rule that every new proof gets a row in the same change                                          | M14 must add a ledger row                                          |
  | #396  | #474                 | `tools/kani/harnesses.toml` manifest, `kani-suite` checker, `kani-pr.yml` with no `paths` filter                                                          | Harness registration changed; `kani` is still not a required check |

  The live `main-required-checks` ruleset requires only `build-test` and
  `verus-proofs` (checked through the rulesets API on 2026-12-10), so a Kani
  failure does not block a merge; the `kani-pr.yml` header records enforcement
  as pending an administrator action. Impact: Stage 0 is complete; the ADR
  numbers proposed in the old "Stage D" are taken, so M15 reallocates them; and
  the Kani and ledger steps follow the new tooling.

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
  against roadmap 10.3.10 rather than silently absorbed here, and M15 needs no
  roadmap note for it because ADR-0008 settled the question.
- Observation (resolved 2026-12-03 by #479, issue #214): the repository had no
  supply-chain gate at all. Evidence: no `deny.toml`, no `audit.toml`, and none
  of the eight workflows in `.github/workflows/` runs `cargo-deny`,
  `cargo-audit`, or any advisory check. Impact: Stage 0 exists, and M15's
  documentation references `make deny` as a gate.
- Observation (fixed on `main` by #442): `PartialState::orphaned_cache_key` was
  structurally always `None`. Impact: resolved; this plan never extends
  `PartialState`.
- Observation (fixed on `main` by #452): `RecipeError::Cleanup` discarded the
  original error. Impact: resolved; the driver now retains the phase error
  through `RecipeError::cleanup_with_phase_error`, and this stage inherits it.

## Decision log

Entries that govern Stage C are recorded here, including those taken for the
whole milestone where they decide something Stage C ships. The integrity and
transfer entries are recorded in the sibling plans; the entries below are
reproduced in the sibling plans they also govern, so each plan can be read
alone.

- Decision (2026-12-14, split): split the single 10.1.2 ExecPlan into three
  per-stage plan documents, one per pull request. Rationale: a downstream
  readiness contract assesses each pull request against the whole of its own
  plan, and an undivided three-stage plan gives the Stage A pull request no
  gap-free plan to be assessed against. Each stage is already independently
  reviewable and gated, as the 2026-08-16 three-pull-request decision records,
  so giving each its own document changes no delivery boundary. The former
  "Stage D" documentation and final-validation milestones become this stage's
  M15 and M16. Date/Author: 2026-12-14, documentation agent, on the plan
  author's instruction.

- Decision: `ArchiveFormat::None` is a first-class variant with an
  adopt-in-place path. Rationale: ANN-Benchmarks ships bare `.hdf5` and DEEP1B
  ships raw `.bvecs` and `.fbin`, so "not an archive" is the *common* case, not
  an edge case. Without it, preparing DEEP1B would copy roughly 450 gibibytes
  to produce a byte-identical file. Date/Author: 2026-08-16, plan author, after
  design review.
- Decision: sniff magic bytes, not file extensions, in two layers — a
  compression layer and a container layer. Rationale: extensions are metadata a
  recipe author can mistype or a mirror can omit, whereas magic bytes are what
  the extraction code will actually encounter. A tar container is recognized by
  its `ustar` magic at byte offset 257 and extracted through the tar walker
  whether or not it is compressed, so an uncompressed `.tar` is never adopted
  in place. A pre-POSIX V7 tar carries no magic and is not detected; a
  header-checksum heuristic would misclassify genuine bare binary datasets as
  archives, which is worse than the failure it would prevent, and no dataset in
  §10.3 ships a V7 tar. Date/Author: 2026-08-16, plan author.
- Decision (2026-12-14, review of PR #199): let a recipe override the sniff with
  a `Hint` on its declared format, because magic bytes alone cannot decide two
  cases. A DEEP1B `.bvecs` row can contain `ustar\0` at offset 257 by chance
  (516-byte rows), so `Hint::Bare` forces `ArchiveFormat::None` and never sends
  such a source to the tar walker; and an empty tar or a leading zero-filled
  block has no `ustar` header. `Hint::Archive` therefore treats that zero block
  as a *valid empty tar* — the tar walker reads it as end-of-archive and yields
  zero entries, so extraction succeeds empty rather than failing. Only a first
  block that is neither `ustar`-headed nor zero-filled (and does not decompress
  to either) is a genuinely malformed archive. `Hint::Bare` keeps a zero-filled
  bare file out of the tar walker entirely, so it is never mistaken for an
  empty archive, and `Hint::Auto` (the default pure sniff) sends a headerless,
  uncompressed zero block to `ArchiveFormat::None`. The recipe, not the file,
  is authoritative about the dataset's true form; sniffing stays a convenience
  default. The hint is a field on the recipe's format declaration, so
  `archive/ports.rs` is unchanged. Rationale: CodeRabbit's PR #199 review
  raised both misclassifications, and a recipe-level hint resolves each without
  a checksum heuristic that is themselves spoofable. Date/Author: 2026-12-14,
  implementing agent, after review.
- Decision: reject symlink, hardlink, device, and sparse entries outright.
  Rationale: a pinned dataset is a fixed byte sequence, so any entry that
  refers to or fabricates other files is hostile by construction; sparse
  entries additionally declare a huge logical size while producing few observed
  bytes, defeating a meter that charges only what it copies. Date/Author:
  2026-08-16, plan author, after design review.
- Decision: `ContainedEntryPath` names containment rather than safety, and is
  constructible only through its sanitizer, with no public constructor, no
  `From<Utf8PathBuf>`, no `Default`, and no `Deserialize`. Rationale: "safe" is
  an assertion; "contained" is the invariant. The `Deserialize` prohibition is
  the leak roadmap 10.1.3 will otherwise introduce when it adds a manifest
  format; if serde is ever needed it must go via `TryFrom<String>`.
  Date/Author: 2026-08-16, plan author, after design review.
- Decision: the tar walker drives `entries()` directly and never calls
  `Archive::unpack`. Rationale: `Entry::unpack_in` returns `Ok(false)` to mean
  "entry silently skipped for containing `..`", and `Archive::unpack` discards
  that boolean. For a pinned dataset a dropped entry must be a hard error. The
  `tar >= 0.4.46` floor is not negotiable: the PAX header scoping fix landed in
  0.4.46 and 0.4.45 still carries that parser differential. Date/Author:
  2026-08-16, plan author, after design review.
- Decision: wrap the decompressor — not the compressed reader — in
  `Read::take` before it reaches `tar`, so a bomb surfaces as a tar error
  rather than a full disk. Rationale: the compressed reader's bytes are not the
  expansion the bomb produces; only the decompressor's output is. Say this in a
  comment so nobody "simplifies" it later. Set `liblzma`'s memory limit
  explicitly, since it defaults to `u64::MAX` and the dictionary is allocated
  up front, so a byte cap alone cannot catch it. Date/Author: 2026-08-16, plan
  author, after design review.
- Decision: extraction writes to a sibling temporary directory named
  deterministically (`.extract-<digest>.tmp`), then renames. Rationale:
  `rename(2)` on a directory fails when the destination exists, so an
  `ENOTEMPTY` (or `EEXIST`) may be treated as success — **but only after
  verifying the destination matches the archive's expected contents**, since a
  non-empty destination is not proof of a correct prior extraction. That is the
  idempotence rule and it is easy to get wrong. Never resume a half-extracted
  temporary directory; delete and re-extract. Date/Author: 2026-08-16, plan
  author, after design review; content-check requirement added 2026-12-14.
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
- Decision (2026-12-10): reuse `main`'s integrity and locking code where it
  stands instead of re-creating the plan's original layout. `Checksum` and
  `DigestAlgorithm` stay in `src/newtypes/checksum.rs`, `IntegrityFailure`
  stays in `src/error/payloads.rs`, and the staging lock stays
  `transfer::StagingLock`. Rationale: moving merged public types would churn
  their compile-fail fixtures and doctests for no behavioural gain, and
  ADR-0009 is already the normative reference for the lock. Date/Author:
  2026-12-10, plan author.
- Decision: deliver 10.1.2 as three sequential pull requests under one roadmap
  checkbox. Rationale: roadmap 10.1.1 was roughly a third of this scope with no
  new dependencies, no network, and one property test, and it consumed nine
  milestones and eleven CodeRabbit rounds. A single 4,000-line pull request is
  not reviewable. There is precedent for staging inside one checkbox.
  Date/Author: 2026-08-16, plan author, after design review. This decision is
  the reason this plan is split per pull request; see the 2026-12-14 split
  entry above.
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
  bound is different: it is nonlinear, unbounded in both operands, cannot be
  exhaustively sampled by proptest, and is infeasible for Kani over a 2^64 ×
  2^64 space. It exists only because the workspace denies `float_arithmetic` and
  `integer_division_remainder_used`, forcing an unusual implementation, and if
  it is wrong the delay exceeds `max_delay` or overflows. It is small, stable,
  and will not drift. Date/Author: 2026-08-16, plan author, after design
  review. The proof lives in Stage B; this entry is reproduced here because it
  also explains why M14 adds no Verus proof for the archive domain.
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
differently. **M16 is where the milestone-wide retrospective is written**,
because it is the last stage; the Stage A and Stage B boundaries record their
own partial notes in their plans.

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
expected to yield — here, a SHA-256 digest and a byte length. **Resuming**
means asking a server for only the part of a file you do not yet have, using an
HTTP range request. Both are delivered by the sibling plans; Stage C consumes
the verified, staged artefact they produce.

A **decompression bomb** is a small archive that expands to an enormous amount
of data, exhausting disk or memory. **Tar slip** is an archive entry whose path
escapes the extraction directory. Stage C defends against both.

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
`cfg(not(windows))`). There is no `sha2` on `main`; Stage A added it and the
`src/integrity/` module. Stage B adds `src/transfer/` and the `ureq` and
`metrics` dependencies. Stage C adds `src/archive/` and the archive codecs to a
new `archives` family of features.

What 10.1.1 deliberately left for this milestone, and what of it Stage C
delivers: there is no extractor port and no archive handling at all. ADR-0004
records that archive extraction is deferred and that 10.1.1 introduces no public
`Extractor` port; M15 amends that ADR because Stage C supersedes the clause.
The `.bz2` and `.xz` formats sit behind off-by-default features per ADR-0008
and the roadmap.

### Relevant documentation to consult while implementing

- `docs/benchmark-dataset-retrieval.md`, especially §3.2 (this item's source of
  truth), §5 (the cost model), §7.13 (DEEP1B), and §9 (key risks).
- `docs/adrs/adr-0004-bench-dataset-recipe-trait.md` for the existing port and
  phase decisions, which M15 amends.
- `docs/adrs/adr-0008-glove-source-and-zip-scope.md` (GloVe source, `.zip`
  excluded) and `docs/adrs/adr-0009-staging-lock-via-rustix-flock.md` (the
  staging lock, whose lock-lifetime correction M15 amends to match ADR-0011),
  with `docs/adrs/adr-0011-resumable-download-verification-trust-model.md` (the
  trust model Stage B implements, which M15 extends).
- `docs/formal-verification-ledger.md` and its maintenance rule, and
  `tools/kani/harnesses.toml`, before adding the M14 Kani harness.
- `docs/chutoro-design.md` for project-wide design conventions.
- `docs/property-testing-design.md` §6.2 for property-test layout conventions.
- `docs/rust-testing-with-rstest-fixtures.md` and
  `docs/rust-doctest-dry-guide.md` for test and doctest conventions.
- `docs/reliable-testing-in-rust-via-dependency-injection.md` for the injected
  clock and environment pattern.
- `docs/complexity-antipatterns-and-refactoring-strategies.md` before
  extracting helpers.
- `docs/developers-guide.md` §"Benchmark dataset recipes" and §"Verus proofs".
- `docs/documentation-style-guide.md` for the ADR template and Markdown rules.
- `AGENTS.md` for code style, the abstraction and port policy, error handling,
  and observability.

### Relevant skills to keep loaded while implementing

- `leta` for code navigation; prefer it to grep for symbol lookup.
- `rust-router` to route to the narrower Rust skills.
- `rust-types-and-apis` for the unforgeable `ContainedEntryPath` and trait
  object safety.
- `rust-errors` for the boxed `ArchiveFailure` sub-enum.
- `rust-unit-testing` for rstest fixtures and assertion shape.
- `hexagonal-architecture` for the port and adapter boundaries.
- `proptest` for the format and path property suites.
- `kani` for the `ExpansionMeter` harness.
- `nextest` when a test approaches the slow-timeout.
- `arch-supply-chain` for the `deny.toml` gate that every added codec must
  pass.
- `execplans` for this document's envelope.
- `commit-message` and `pr-creation` at the stage boundary.

## Plan of work

The milestone is delivered in four stages; this document is the third and last.
Stage 0 (M1) and Stage A are delivered, and Stage B is in
[its plan](10-1-2-stage-b-resumable-transfer.md). This stage ends with
`make check-fmt`, `make lint`, `make test`, all proofs, and the documentation
gates, then `coderabbit review --agent`, then the commit that ticks roadmap
10.1.2, then the Stage C pull request.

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

Two cases the magic-byte rule cannot decide on its own are disambiguated by a
recipe-supplied hint, not by more heuristics:

- **Bare binary that happens to contain the tar magic.** A DEEP1B `.bvecs` row
  is a little-endian dimension count followed by `dim` little-endian `f32`
  values; at 128 dimensions a row is 516 bytes, and the bytes at offset 257 of
  a file (and of every later row) can coincide with `ustar\0` by chance. A
  header-checksum heuristic would not remove that risk either, because a
  crafted or unlucky row can also satisfy the checksum. When a recipe declares
  that its source is not an archive (a `Hint::Bare` on the declared
  `ArchiveFormat`), sniffing treats it as `ArchiveFormat::None` and never sends
  it to the tar walker, even if the magic matches. The recipe knows its
  dataset's true form; the sniff is a convenience default, not an authority.
- **Empty or degenerate tar.** An empty tar is a sequence of zero-filled
  512-byte end blocks (two by convention) with no `ustar` header, and an
  archive whose first block is entirely zero bytes looks identical to padding.
  The two cases must be told apart by the recipe's hint, not by the bytes.
  - Under `Hint::Archive`, a leading zero-filled block is a *valid empty tar*:
    route it through the tar walker, which reads the zero block as end-of-
    archive and yields zero entries. Extraction succeeds with an empty result;
    it must **not** be reported as an `ArchiveFailure`. Do not assume the tar
    reader raises a parse error for a zero-filled block — the `tar` crate treats
    it as end-of-archive by default.
  - Under `Hint::Archive`, a first block that is neither `ustar`-headed nor
    zero-filled, and does not decompress to either, is a genuinely malformed
    archive and fails with an `ArchiveFailure`.
  - Under `Hint::Bare`, a zero-filled file is bare bytes and bypasses the tar
    walker entirely, so a genuinely bare zero-filled dataset is never misread
    as an empty archive.
  - Under `Hint::Auto` (the default), a leading zero-filled block with no
    compression or `ustar` magic sniffs as `ArchiveFormat::None`; only an
    explicit `Hint::Archive` opts into treating it as an empty tar.

The default hint (`Hint::Auto`) keeps the pure sniff: compression magic, then a
`ustar` header, then `None`. The hint is a field on `ArchiveFormat`'s
counterpart in the recipe, not a new parameter on the extraction ports, so
`archive/ports.rs` is unchanged.

A pre-POSIX (V7) tar carries no magic, and this milestone does not detect it. A
header-checksum heuristic could misclassify a genuine bare binary dataset as an
archive, which is worse than the failure it would prevent, and no dataset in
§10.3 ships a V7 tar. Such an input takes the `None` path, and the recipe's
`validate` phase rejects it because its contents do not parse as the expected
dataset format. Record this limitation in the archive extraction ADR, which M15
writes (schedule it at 0020 at the time of writing; allocate the next free
serial when it is written).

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

Reaching the decompression cap must fail *distinctly from genuine end-of-file*,
even when the cap falls exactly on an entry boundary. `Read::take` reports the
cap as a normal EOF, and `tar` treats a stream that ends cleanly at an entry
boundary as a complete archive — so a cap that lands there would masquerade as
a successful extraction. Distinguish the two explicitly: track whether the
meter was exhausted, and once the last capped read consumes the final permitted
byte, require the next read to prove the real stream is also at EOF; if it is
not, or if the meter is exhausted exactly at the boundary, return the
expansion-budget error. Add an acceptance test with a fixture whose
uncompressed size is exactly the cap (and one one byte over) and assert
extraction fails with the expansion-budget error rather than succeeding.

The `ArchiveFormat::None` path renames the already-verified staged file into
place with no copy and no extraction.

Extraction writes to a sibling temporary directory named deterministically
(`.extract-<digest>.tmp`), then renames. `rename(2)` on a directory fails when
the destination exists, so an `ENOTEMPTY` (or `EEXIST`) on the destination may
be treated as success **only after confirming the existing destination is the
intended result** — that is the idempotence rule and it is easy to get wrong. A
non-empty destination is not proof of a correct prior extraction: it may be a
partial, a corrupted tree, or content from a different archive. Before treating
it as success, verify the destination matches the archive's expected contents
(for example, re-walk the archive's entry list against the on-disk tree and
confirm every pinned file's digest). If the destination does not match, return
an error rather than reporting idempotent success; do not silently accept a
wrong tree. Never resume a half-extracted temporary directory; delete and
re-extract. Apply this check to every `ENOTEMPTY`-as-success path, not just the
first.

**Tests** (M14): format and path proptests; the `ExpansionMeter` Kani harness;
extraction behavioural scenarios. The `ExpansionMeter` Kani harness needs its
inputs fixed-width plain data, as Stage B's `decide_resume` harness does. No
test may construct real multi-gigabyte fixtures; the bomb scenario uses a
test-only 16 MiB budget. The behavioural scenarios must include the two
headerless fixtures the sniffing contract distinguishes:

- an *empty tar* (zero-filled end blocks, no `ustar` header) with
  `Hint::Archive`: extraction succeeds and yields zero entries;
- a *zero-filled bare file* with `Hint::Bare`: it is `ArchiveFormat::None` and
  bypasses the tar walker, rather than being read as an empty archive.

Add a third case for completeness: a zero-filled file with `Hint::Auto` sniffs
to `ArchiveFormat::None`, so the empty-tar success above holds only when the
recipe opts in with `Hint::Archive`.

Stage C validation: the extraction behavioural scenarios pass; `make kani`
passes the `ExpansionMeter` harness; gates green.

### Stage C: documentation and final validation (M15, M16)

ADR records, following the template and the `docs/adrs/adr-nnnn-title-slug.md`
naming convention in `docs/documentation-style-guide.md`. ADR serials 0001 to
0018 are all taken at `main` `832e7bfb`, and ADR-0006, ADR-0007, and ADR-0008,
which earlier revisions of this plan proposed, now name unrelated decisions.
Allocate the next free serials when each record is written, and re-check them
then, because other work keeps allocating them. At the time of writing the new
records would be 0019 and 0020:

- New ADR (0019 at the time of writing): a streaming `RangeFetcher` port added
  *alongside* the byte-oriented `Fetcher` rather than replacing it, with the
  transport-neutral `RangeOutcome` seam and the reasoning about 10.1.4. This
  documents Stage B's port decision.
- New ADR (0020 at the time of writing): archive extraction policy. Reject
  symlinks, hardlinks, and sparse entries; never call `Archive::unpack`; apply
  the three-axis expansion budget; record the undetected-V7-tar limitation.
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
`docs/contents.md` and `docs/repository-layout.md` (new ADRs, new
subdirectories, and the per-stage ExecPlan split — the first thing forgotten),
and `docs/roadmap.md` (tick 10.1.2 and replace its "draft, on branch" ExecPlan
link with the merged path). The GloVe and `.zip` question needs no roadmap
note: ADR-0008 settled it, and the 10.1.2 and 10.3.10 entries already cite that
record.

M16 is the final validation: run every gate, confirm the documentation matches
the delivered surface, mark roadmap 10.1.2 `[x]`, run the final
`coderabbit review --agent`, write the milestone retrospective under
`Outcomes & retrospective`, and open the Stage C pull request. Because the pull
request delivers the last of the three, it is the one that may tick the roadmap
checkbox.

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

# Architecture fitness: the domain must compile with no infrastructure.
cargo check -p chutoro-bench-datasets --no-default-features --lib
cargo check -p chutoro-bench-datasets --no-default-features --features http
cargo check -p chutoro-bench-datasets --no-default-features --features archives

# Supply chain and docs.
make deny
make markdownlint
make nixie
mbake validate Makefile
make spelling

coderabbit review --agent
```

Kani and Verus run outside `make test`:

```bash
make verus
cargo kani -p chutoro-bench-datasets --default-unwind 6 \
  --harness verify_expansion_meter_respects_budget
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
   harness, under the maintenance rule Stage B quotes.

The harness needs the `archives` feature where its code lives behind it. Check
that the `kani -p chutoro-bench-datasets --lib` invocation enables that
feature, or put the pure domain module it verifies outside the feature gates,
which the no-default-features fitness function prefers anyway.

`.github/workflows/kani-pr.yml` now has no `paths` filter, so `make kani` runs
on every pull request to `main` and needs no path widening. It is still **not**
a merge gate: the live `main-required-checks` ruleset requires only
`build-test` and `verus-proofs`, and the workflow header records `kani`
enforcement as pending an administrator action. Until that changes, read the
`Kani PR` job result itself at each stage boundary rather than the overall
pull-request status, and record it in `Progress`.

Expected transcript shape at the Stage C boundary:

```plaintext
$ make test
    Starting NNN tests across MM binaries
        PASS [   0.030s] chutoro-bench-datasets archive::sniff_recognizes_ustar_without_compression
        PASS [   0.412s] chutoro-bench-datasets archive::extraction_rejects_a_parent_traversal_entry
     Summary [   NN.NNNs] NNN tests run: NNN passed, 0 skipped
```

## Validation and acceptance

Acceptance is behavioural, not structural.

**Extraction.** A `.tar.gz` fixture containing a `../escape` entry causes a
hard error naming the rejected entry, not a silent skip. A fixture containing a
symlink is refused. A fixture whose expansion exceeds a test-only 16 MiB budget
aborts with `ArchiveFailure::BudgetExceeded` naming which cap was hit. An
uncompressed `.tar` fixture is recognized by its `ustar` marker and extracted
through the same walker, with the same containment and budget checks; it is not
adopted in place. A bare uncompressed file with neither compression magic nor a
tar header, shaped like an `.hdf5` source, is adopted in place with no copy.

**Documentation.** The two new ADRs exist under `docs/adrs/` with the next free
serials, ADR-0011 is amended with this milestone's additions, ADR-0004 and
ADR-0009 are amended so they no longer contradict the delivered behaviour, the
users' and developers' guides describe the shipped surface, `docs/contents.md`
and `docs/repository-layout.md` list the new ADRs and subdirectories, and
`docs/roadmap.md` ticks 10.1.2 with the merged ExecPlan path.

**Fitness.**
`cargo check -p chutoro-bench-datasets --no-default-features --lib` succeeds,
and each single-feature check succeeds, proving no `#[cfg(feature = "http")]`
item references an `archives`-only type and vice versa.

Quality criteria:

- Tests: `make test` passes with zero failures and zero warnings.
- Lint: `make check-fmt` and `make lint` exit 0. Clippy warnings are denied.
- Proofs: `make verus` exits 0; the `ExpansionMeter` Kani harness passes under
  `make kani`.
- Mutation check: deliberately break one production rule — for example, allow a
  sparse entry through `policy.rs`, or treat `ENOTEMPTY` as failure — and
  confirm a test fails with a meaningful message. Restore. A harness that
  survives a deliberate mutation is not testing what it claims.
- Supply chain: `make deny` exits 0.
- Docs: `make markdownlint`, `make nixie`, and `make spelling` exit 0.
- Network: no test contacts anything outside `127.0.0.1`.

## Idempotence and recovery

Every step is re-runnable. Gates are read-only except `make fmt`, which
rewrites formatting.

If Stage C goes wrong, `git restore` the affected files; nothing outside the
repository is mutated. Tests write only to `tempfile` directories. Extraction
itself is idempotent by the `ENOTEMPTY`-as-success rule and by never resuming a
half-extracted temporary directory.

If a property test fails, the minimal case is written to
`proptest-regressions/`; commit that file so the case is guarded against
regression.

Stage boundaries are the rollback points. Because each stage is its own pull
request, reverting Stage C does not disturb Stages A or B — but reverting it
before M16 reopens roadmap 10.1.2, because M16 is where the checkbox is ticked.

## Artefacts and notes

Format magic bytes, which drive the sniffing decision:

```plaintext
gzip    1f 8b
bzip2   42 5a 68              ("BZh")
xz      fd 37 7a 58 5a 00     (six bytes)
tar     "ustar\0" or "ustar  \0" at byte offset 257 of the first 512-byte block
```

A GNU sparse header declares a huge logical size while producing few observed
bytes, which is why sparse entries are rejected rather than metered.

## Interfaces and dependencies

Dependencies to add to `chutoro-bench-datasets/Cargo.toml` for this stage. The
milestone list is exhaustive and pre-authorized; anything else requires
escalation. Stage A added `sha2`; Stage B adds `ureq` and `metrics`.

```toml
[features]
archives   = ["dep:cap-std", "dep:tar", "dep:flate2"]  # activates cap-std directly, independent of http
bz2        = ["archives", "dep:bzip2"]
xz         = ["archives", "dep:liblzma"]

[dependencies]
tar     = { version = "0.4.46", default-features = false, optional = true }
flate2  = { version = "1.1", default-features = false,
            features = ["zlib-rs"], optional = true }
bzip2   = { version = "0.6", optional = true }
liblzma = { version = "0.4", optional = true }
cap-std = { version = "4.0.3", optional = true, features = ["fs_utf8"] }
```

`flate2 1.1` resolves in the lockfile through `chutoro-benches`, so the gzip
path adds a feature rather than a package. `flate2` with `zlib-rs` matches
cargo, rustup, and uv. `bzip2 0.6` defaults to the pure-Rust `libbz2-rs-sys`
backend, so no C toolchain, and #479 already records its `bzip2-1.0.6` licence
allowance in `deny.toml:62-64` ahead of the crate entering the lockfile.
`liblzma` replaces the stale `xz2` (last released 2022) and is the heaviest
item at 5.5 MB of vendored C, hence its own feature. `cap-std` is already a
real optional dependency of the `http` feature on `main`, and the `archives`
feature enables it for the extraction sink. `tar` is optional and reached only
through the `archives` feature.

Signatures below are the Stage C contract. Stage A's integrity types and Stage
B's transfer ports are defined in their plans
([Stage A](10-1-2-stage-a-integrity-domain.md), [Stage B](10-1-2-stage-b-resumable-transfer.md))
and are not repeated here.

```rust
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

`ExtractionSink::write_file` sits at exactly four arguments because `&self`
counts toward `too-many-arguments-threshold = 4`; any future per-entry datum
goes into `EntryMetadata`, never into the signature.

## Revision note

2026-12-14 (split into per-stage plans): this document was extracted from
`docs/execplans/10-1-2-shared-download-primitives.md`, which remains as an
index, so that the Stage C pull request is assessed against a complete plan of
its own. It carries M12 to M16, the archive domain, the adapters, the
extraction behavioural scenarios, the milestone-wide documentation (M15), and
the final validation (M16); every Decision-log and Surprises-entry that governs
the archive or documentation work is reproduced here, and the milestone-wide
entries are also reproduced in the sibling plans they govern. No requirement
was summarized away. The former plan called this work "Stage D"; in this split
it becomes Stage C's second half, because the documentation and the roadmap
tick belong to the last pull request.

The revision history of the undivided plan, from its first draft on 2026-08-16
through the ninth revision on 2026-12-13, is preserved in
[Stage A](10-1-2-stage-a-integrity-domain.md#revision-note). The entries that
bear on this stage are: the 2026-12-13 ninth revision, which made archive
sniffing recognize an uncompressed tar by its `ustar` marker with an acceptance
fixture, made the lock lifetime follow ADR-0011's per-attempt rule, and set
this stage's former "Stage D" to amend ADR-0009 to match; the 2026-12-10 eighth
revision, which reallocated the proposed ADR serials because 0006 to 0016 were
taken and made this stage's documentation reference the new tooling; the
2026-11-23 seventh revision, which recorded that ADR-0008 settled the `.zip`
question; and the 2026-08-16 first draft, which made `ArchiveFormat::None` a
first-class variant with an adopt-in-place path.
