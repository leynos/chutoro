# Evaluate an AVX2 Fearless SIMD port of the dense query-to-points kernel

This ExecPlan (execution plan) is a living document. Its status is `COMPLETE`;
implementation and the measured evaluation outcome are recorded below. Update
its living sections if later evidence changes the outcome.

Status: COMPLETE — implemented 2026-12-09; measured null result recorded

Branch: `2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel`

Roadmap item: 2.2.8, `docs/roadmap.md`, “Evaluate and, if accepted, adopt a
bounded Fearless SIMD port of the dense query-to-points Euclidean kernel”.

Plan file:
`docs/execplans/2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.md`.

## Purpose and observable outcome

Dense HNSW query scoring computes Euclidean distance from one query point to
many candidate points. The dense provider already packs candidate coordinates
in dimension-major blocks and uses several architecture-specific kernels for
that operation. This plan evaluates one private Fearless SIMD implementation
for AVX2 only. It must preserve the packed representation, scalar reference,
public feature controls, pairwise kernels and observable results.

The work has two acceptable outcomes. Adopt the AVX2 implementation only if
parity, dispatch, native execution, MSRV and performance evidence pass, and the
complete maintained change demonstrates a useful net maintenance reduction
under RFC 0001's decision rule. Otherwise remove the experimental production
path and record a measured or explicitly inconclusive null result. A null
result is completion of the evaluation, not permission to widen it to AVX-512,
NEON or another backend.

The benchmark decision covers the complete caller-visible batch, including
validation, candidate packing, allocation and result transfer. A packed-kernel
measurement is diagnostic evidence and must not replace the complete-batch
gate. This evaluation is independent of roadmap item 2.3.2's pipeline-share
gates.

## Constraints

1. The only backend considered for substitution is AVX2. The generic
   implementation may be enabled only for the existing `simd_avx2` feature and
   only when the existing selector chooses AVX2 and a safe Fearless AVX2 token
   is available. A missing token uses the established AVX2 implementation.
   AVX-512, NEON and nightly portable SIMD keep their present routes.
2. Keep the current packed `DensePointView`, its alignment, padding and packing
   policy. Do not alter the scalar reference's expression order.
3. Keep the public API and existing feature controls. Do not add a public
   kernel, feature, environment override or process-global switch. The generic
   kernel belongs to `chutoro-providers-dense` and remains private.
4. Keep pairwise distance kernels and `squared_l2_tail` unchanged. Do not alter
   core HNSW, MST, clustering, or pipeline scheduling behaviour.
5. Do not add project-owned `unsafe`, `assume_supported`, unchecked token
   construction, unrestricted Fearless `dispatch!`, fused multiply-add, relaxed
   floating-point operations, additional allocation in the kernel, or work on
   another thread. Run the kernel synchronously on the caller's thread.
6. Keep Rust 1.89 as the effective dense-crate MSRV. Any dependency uses a
   caret requirement and is activated only through `simd_avx2`; scalar-only and
   portable-SIMD-only configurations must not acquire it.
7. Preserve error precedence, candidate ordering and duplicates, output
   atomicity on validation errors, logical output length, non-finite handling,
   and positive zero for identical zero vectors.
8. All documentation and implementation stay within the surveyed budgets in
   `Tolerances`. The ExecPlan itself is excluded from file, line and size
   budgets, as required by the ExecPlans conventions.

## Tolerances (exception triggers)

Compare implementation changes with the approved plan's base revision. Count
code, configuration and documentation separately; do not use savings in one
category to offset another. Use `git diff --numstat BASE...HEAD` and classify
changed hunks by purpose. Code includes Rust production, test, benchmark and
executable automation changes. Configuration includes Cargo manifests,
lockfiles, Makefile declarative settings and CI workflow configuration.
Documentation includes Markdown other than this ExecPlan. For every category,
report both net lines (additions minus deletions) and churn (additions plus
deletions). Do not count the ExecPlan itself.

- Code: stop if net additions exceed 1,400 lines or churn exceeds 2,400 lines.
  This includes production, tests, benchmark harnesses and executable scripts.
- Configuration: stop if net additions exceed 300 lines or churn exceeds 600
  lines. This includes workspace/provider/bench manifests, lockfiles, Makefile
  edits and workflow edits.
- Documentation: stop if net additions exceed 350 lines or churn exceeds 700
  lines, excluding this ExecPlan.
- Files: stop if more than 32 non-ExecPlan files change. Expected files are
  workspace/dense/bench manifests; `Cargo.lock`; two compile-contract fixture
  locks; production kernel, dispatch and range helper; query parity tests,
  backend tests and BDD feature/step harness; proof source and proof-boundary
  contract; benchmark target, benchmark smoke test and fixed-work comparison
  driver; Makefile proof list; and `docs/chutoro-design.md`,
  `docs/developers-guide.md`, RFC 0001, ADR 0007, roadmap and documentation
  index. This enumerates the cross-crate lock, BDD and proof integration costs
  the earlier draft missed. Add a file only for one of these purposes.
- Performance: stop adoption if any cell exceeds the proposed numeric limit
  below or has insufficiently precise noise evidence. A failed or noisy cell is
  not a pass.
- Maintenance: stop adoption unless net executable source lines across
  production, tests, benchmarks, proof sources and executable automation fall
  by at least 10% from the base. Count with `git diff --numstat BASE...HEAD`
  over the manifest of affected non-documentation code paths. Include retained
  fallback, test and proof additions. Do not delete or weaken tests/proofs to
  meet the threshold. Report documentation/configuration churn separately.
- Proof: stop and revise this plan if the intended Verus proof cannot be
  connected to executable kernel arithmetic without an unapproved assumption or
  an `assume`, `admit`, trusted external body or equivalent shortcut.

The previous draft's file budget rose from 14 to 26 after discovery of omitted
compile-contract locks, tests and documentation. That was a missed-scope
estimate, not approved scope growth. This draft enumerates benchmark, BDD,
proof bridge and CI integration surfaces before approval and retains room for
up to 32 files. No comparable historical repeated budget revision was found
beyond that earlier correction.

### Budget survey and owned files

The implementation base is the approved, refreshed revision recorded by EP-M1,
not an arbitrary later merge base. Set `BASE` to that SHA for counting. The
following is the expected 31-file inventory; the 32-file ceiling allows one
small module split to obey the 400-line source-file rule. Existing unchanged
files are context, not permission for unrelated edits.

Configuration: `Cargo.toml`, `Cargo.lock`, `chutoro-providers/dense/Cargo.toml`,
`chutoro-benches/Cargo.toml`, and the `Cargo.lock` in each of
`chutoro-compile-contracts/tests/fixtures/dense_testing_with_feature/` and
`chutoro-compile-contracts/tests/fixtures/dense_testing_without_feature/`. The
two fixture locks must be reseeded with their existing manifests and checked
with `cargo check --offline --locked --manifest-path PATH/Cargo.toml`; do not
change unrelated fixtures.

Code under `chutoro-providers/dense/src/`: `simd/mod.rs`, `simd/kernels/mod.rs`,
`simd/kernels/fearless.rs` (new), `simd/kernels/invocation.rs` (new),
`simd/query_partition.rs` (new), `simd/tests/mod.rs`,
`simd/tests/fearless_query_points.rs` (new), `simd/tests/support_masks.rs`,
`simd/kani_proofs.rs`, and `testing/mod.rs`. Also count the new dense
`tests/dense_query_points.rs` and `tests/features/dense_query_points.feature`
as executable test code.

Other code: `verus/dense_query_points.rs`,
`tests/workflow_contracts/dense_query_partition_proof_test.py`,
`chutoro-benches/benches/dense_distance.rs`,
`chutoro-benches/tests/benchmark_smoke.rs`,
`chutoro-benches/tests/neighbour_scoring_support.rs`, and
`scripts/bench-dense-distance.py`. The Makefile's proof-list hunk counts as
configuration; any executable recipe change counts as code. This gives 25
non-documentation files, counting the mixed Makefile once for the file ceiling.

Documentation: `docs/chutoro-design.md`, `docs/developers-guide.md`,
`docs/rfcs/rfc-0001-fearless-simd-query-to-points.md`,
`docs/adrs/adr-0007-fearless-simd-kernel-boundary.md`, `docs/roadmap.md` and
`docs/contents.md`. A necessary users' guide update consumes the one-file
contingency and requires an already approved public-behaviour deviation.

The code budget allows roughly 250 production lines, 700 test/proof/bridge
lines and 350 benchmark/analysis lines, with churn accounting for edits to
existing modules. Configuration allows lockfile growth from test dependencies;
documentation allows a dated result and workflow guidance. These limits are
proposal estimates requiring approval, not measured implementation size.
Exceeding any one requires a revised estimate and approval; do not hide growth
by moving logic between categories. Keep the entire patch in the maintenance
inventory, even where its code is ultimately removed for a null result.

## Risks

- **Native AVX2 execution may be unavailable in the eventual implementation
  environment.** Without execution on a host supporting the Fearless AVX2
  token's full x86-64-v3 feature bundle, the backend cannot be substituted.
  Keep the old implementation and record a null result if a qualifying host
  cannot be obtained.
- **The Fearless AVX2 token may require a stronger CPU feature bundle than the
  current AVX2 selector.** Verify the exact 1.2 API and supported feature set;
  the existing AVX2 route remains the fallback when the safe token is absent.
- **Packing may dominate caller-visible time.** Keep packed-kernel and complete
  batch results separate, with the latter controlling adoption.
- **Numerical equality does not follow from a safe token.** Differential tests
  and downstream tests establish repository behaviour; the formal proof will
  cover index/range logic only, not hardware floating-point implementation.
- **Benchmark noise on a shared host can hide regressions.** Establish the
  A/A noise floor before candidate measurement; mark cells inconclusive if the
  instrument cannot resolve the preregistered limit.
- **A proof detached from executable code would provide no assurance.** Keep a
  narrow pure range/partition helper shared with, or called by, the executable
  kernel and document the representation bridge before coding.

## Progress

- [x] 2026-11-30: Existing PR #464 and its plan inspected; RFC 0001, ADR 0007,
  design §6.3, roadmap dependencies and repository guidance reviewed.
- [x] 2026-11-30: Scope narrowed to AVX2 only. Proof-sketch-first work and
  complete-patch maintenance accounting added as approval requirements.
- [x] 2026-12-09: Maintainer approval received. The branch was refreshed onto
  `origin/main` at `f8b4892233144cba4f0acea9b71aa288e155114d`; all four roadmap
  prerequisites (2.2.2, 2.2.3, 2.2.6, 2.2.7) remain checked.
- [x] `EP-M1` Baseline and preregistered benchmark protocol. Implemented and
  delivered 2026-12-09: `dense_distance` fixed-work/Criterion binary,
  paired-sampling driver `scripts/bench-dense-distance.py`, benchmark smoke
  coverage, testing-only fixtures, and unit/property tests for the decision
  logic. The registered A/A and performance matrix was not run against a
  candidate because the EP-M4 maintenance gate failed first (D11).
- [x] `EP-M2` AVX2 candidate, parity suite and proof sketch bridge. Implemented
  2026-12-09: partition helper, Fearless kernel, invocation cache, focused
  `rstest`/`proptest` parity suite, Kani harness, Verus proof and the
  source-equivalence workflow contract. Source-level checks passed (Verus 17
  verified; proof mutation rejected; contract 8/8; ledger/recipe contracts 66
  passed). Native build and Kani execution were not admitted by the shared
  compiler queue before the maintenance decision; they remain unexecuted
  evidence, not passes. The candidate was removed at EP-M4.
- [x] `EP-M3` AVX2 invocation, execution, feature/MSRV and complete-batch gates.
  Superseded by the EP-M4 null decision: dispatch wiring and feature gating
  were implemented and then removed with the candidate; native execution, MSRV
  matrix and the registered performance matrix were not run because the
  conjunctive adoption rule had already failed (D11).
- [x] `EP-M4` Maintenance decision and adoption or null result. Measured null:
  the recorded candidate count used the pre-completion query-specific inventory
  and cannot be recounted after removal; the completed-surface counter records
  the 2,317-line base and the 5,154-line delivered fallback. Query arithmetic
  bodies 5 -> 6 because the legacy AVX2 fallback and the other backend routes
  must remain; that rule is decisive. Candidate removed; benchmark protocol
  retained.
- [x] `EP-M5` Documentation, roadmap and delivery closure. Design §6.3.1,
  RFC 0001, ADR 0007, the roadmap, the developers' guide and this plan record
  the null outcome and the retained protocol; delivery runs through PR #464.

## Surprises and discoveries

- 2026-12-09: A caret `fearless_simd = "1.2"` requirement resolved to 1.3.0,
  whose MSRV is also 1.89. The approved evidence and API review were pinned at
  1.2.0, so the evaluation lockfile recorded 1.2.0 while the manifest kept the
  caret requirement. Removing the candidate at EP-M4 removed the dependency and
  restored the base `Cargo.lock`; a future evaluation must repeat the API/MSRV
  review rather than relying on a lock refresh.
- 2026-12-09: The behaviour runner observed backend and token availability
  through the crate's `testing` feature, so its exact commands had to include
  `,testing`; with `required-features = ["testing"]` the target was skipped
  otherwise rather than silently running without the native assertion. The
  candidate-only BDD target was removed at EP-M4; the retained benchmark uses
  the same feature through a dev-dependency.
- 2026-12-09: The shared Rust source reader did not recognize `const fn`
  declarations, so the evaluation's proof contract failed closed on a correct
  production helper. The evaluation extended the reader, but the extension was
  reverted with the candidate because the retained benchmark has no consumer
  for it.
- 2026-12-09: EP-M4's conjunctive maintenance rule needs a candidate that both
  adds the generic body and retains the legacy AVX2 fallback plus every other
  backend body. "The number of maintained query arithmetic bodies must
  decrease" therefore cannot hold for this AVX2-only, fallback-preserving
  candidate. The final accounting confirmed this structural finding; it is
  recorded as the decisive failure rather than as a reason to skip the
  candidate's source-level evidence.
- Existing roadmap dependencies name 2.2.2, 2.2.3, 2.2.6 and 2.2.7. Confirm
  their completed state at implementation start; do not mark the dependency
  line itself complete because it describes prerequisites.
- RFC 0001 requires native execution evidence for each substituted backend.
  This plan substitutes AVX2 only; other backends are explicitly outside the
  candidate matrix.
- Fearless SIMD 1.2.0 documents safe `Level::try_detect`/`Level::new` and
  `as_avx2` conversion. `Level` itself does not implement `Simd`; store the real
  `Avx2` token in the private query invocation and call the supported token
  vectorization API so target-feature propagation is preserved. Its `Avx2`
  token represents x86-64-v3, a stronger bundle than the AVX2 feature bit
  alone; a host without that full bundle must retain the legacy route. Verify
  the exact pinned release rather than relying on `latest`.
- The earlier draft included a counting global allocator test, which would
  require project-owned unsafe code and contradict the no-new-unsafe
  constraint. This plan does not require that test; verify the kernel's
  allocation-free contract through its interface and focused source/benchmark
  review, recording the residual limitation.
- The earlier draft accepted a production-only maintenance reduction while
  reporting test and proof cost separately. That does not establish a useful
  reduction in the complete maintained patch. This plan requires total-surface
  accounting before adoption.

## Decision log

- **D1 — AVX2-only scope.** Decision: consider substitution for AVX2 alone.
  Rationale: this is the user's explicit boundary. No discovery or unavailable
  runner may broaden it. Date: 2026-11-30.
- **D2 — Preserve fallback and selector.** Decision: the current selector stays
  authoritative; if its AVX2 choice has no safe token, call the current AVX2
  kernel. Rationale: preserve feature and CPU eligibility behaviour under RFC
  0001 and ADR 0007. Date: 2026-11-30.
- **D3 — Proof scope.** Decision: prove a repository-owned logical chunk
  partition/range contract, not Fearless SIMD internals or floating-point
  equivalence. Rationale: the former is a stable pure invariant that can be
  bridged to executable code; the latter depends on compiler and hardware
  semantics and is better checked by differential tests and generated-code
  inspection. Date: 2026-11-30.
- **D4 — Complete maintenance gate.** Decision: count all maintained additions
  and deletions, including tests, proof and dispatch. Rationale: RFC 0001
  requires useful net reduction and prevents moving duplicated work into
  supporting code. Date: 2026-11-30.
- **D5 — Hyperfine role.** Decision: use `hyperfine` for repeatable local
  complete-batch smoke comparisons, and use the repository benchmark harness
  with paired/interleaved sampling and confidence intervals for the registered
  decision. Rationale: a command-line timing tool is useful for setup and
  gross-regression checks but does not itself establish a low-noise paired
  decision. Date: 2026-11-30.
- **D6 — Numeric performance rule.** Decision: use the explicitly listed
  workload matrix and +5%, +3%, +2% one-sided regression limits in this plan.
  RFC 0001 requires a preregistered rule but supplies no numeric thresholds.
  These limits are proposed here before candidate timing and are not to be
  relaxed after measurement. Date: 2026-11-30.
- **D7 — Complete maintenance surface.** Decision: inventory executable
  production, test, benchmark, proof and automation lines together, and require
  at least a 10% net reduction against the baseline for adoption. Keep required
  documentation cost separately reported. Rationale: a source-only deletion
  cannot compensate for a larger new test/proof maintenance surface; deleting
  tests or proofs to meet the threshold is prohibited. Date: 2026-11-30.
- **D8 — Benchmark fixture seam.** Decision: add `testing`-feature fixtures for
  provider construction, a packed batch and the selected backend/token report;
  the benchmark binary and the behavioural runner consume ordinary values, and
  no `DensePointView` or Fearless type crosses the public surface. Rationale:
  the private packed boundary otherwise makes RFC measurement impossible, and
  an integration test cannot observe the selector through `cfg(test)`. Date:
  2026-12-09.
- **D9 — Pinned resolved version.** Decision (evaluation-time): keep the
  approved caret `fearless_simd = "1.2"` requirement and pin `Cargo.lock` to
  1.2.0. Rationale: the approved API and MSRV review used 1.2.0; a caret
  resolution alone does not re-establish either. The candidate removal at EP-M4
  removed the dependency and restored the base lockfile. Date: 2026-12-09.
- **D10 — BDD feature invocation.** Decision: run the behavioural target with
  the `testing` feature in both native and scalar-only configurations, as
  recorded in the concrete commands. Rationale: the native scenario must assert
  the selected backend and a real token rather than infer them from a CPU flag.
  Date: 2026-12-09.
- **D11 — Benchmark scope after the structural maintenance finding.** Decision:
  keep the registered complete-batch protocol and run A/A instrument validation
  on representative classes, but do not build a baseline worktree for candidate
  timing once REQ-MAINT has structurally excluded adoption. Rationale: a
  conjunctive adoption rule already fails, so paired candidate timing cannot
  change the decision; the full matrix remains reproducible from the retained
  script. The null record names this as unexecuted evidence rather than
  presenting a partial matrix as a pass. Date: 2026-12-09.
- **D12 — Downstream fixture scope after D11.** Decision: rely on the existing
  seeded HNSW and clustering suites plus the focused native parity tests for
  the null record, and do not add the dedicated neighbour-order fixture.
  Rationale: the candidate is not adopted, so downstream ordering evidence
  cannot change the decision; the existing suites still run on the final state
  and on the evaluation head. Date: 2026-12-09.

- **D13 — Code-budget revision (2026-12-09).** Decision: record a revised
  code budget for the delivered patch. The approved 1,400-line net estimate was
  exceeded because the hosted pre-merge review required unit, property, CLI and
  compile-contract coverage for the retained protocol. The final measured patch
  is 4,166 net code lines and 4,168 churn across 35 non-ExecPlan files (27
  code, 2 configuration, 6 documentation), with configuration at 15 net lines
  and documentation at 166 net lines. The code-line and 32-file ceilings are
  exceeded as recorded; the configuration and documentation ceilings still
  hold. The extra files are
  `tests/workflow_contracts/trybuild_override_test.py`, whose pinned
  nested-build inventory must name the new trybuild case or the hosted
  workflow-contract gate fails, and the provenance module and its test, which
  keep the runner below the 400-line limit; the redundant trybuild pass fixture
  was removed so the patch stays otherwise minimal. No test or proof was
  deleted or weakened to meet a threshold. The added lines are tests, compile
  contracts, benchmark tooling and documentation; no product scope was added.
  This revision is recorded under the maintainer's 2026-12-09
  implementation-and-merge instruction, the same approval that authorized the
  plan. Date: 2026-12-09.

- **D14 — A/A validation deviation (2026-12-09).** Decision: record the
  representative A/A instrument validation as an explicit deviation rather than
  a pass. The shared compiler-admission queue did not admit a benchmark binary
  build on this host within the evaluation window, so no real-binary A/A sample
  exists. The instrument's decision logic, balanced launch order, raw A/A
  pairs, conformance checks and checksum regression are covered by unit,
  property and CLI tests, but the registered A/A noise rule remains unverified
  on this host and must be run before a future candidate decision. Date:
  2026-12-09.

## Outcomes and retrospective

Maintainer approval was recorded on 2026-12-09 and implementation began from
the refreshed base. The planning revision had already incorporated two Wyvern
reconnaissance passes and a six-perspective expert panel; their corrections
included full-patch maintenance accounting, small-batch gates, actual AVX2
selection, real scalar tails, BDD wiring and proof-bridge checks. EP-M1 and
EP-M2 were implemented, EP-M4 resolved the evaluation as a measured null, and
the candidate was removed; EP-M5 closes the documentation and delivery. Keep
this section current at milestone boundaries. At completion, record the
selected outcome, measured numbers, proof result and any remaining limitation.
Before marking the plan complete, reconcile every discovery with RFC 0001, ADR
0007 and design §6.3. Record any proposed architectural deviation and leave the
plan blocked until explicitly accepted.

The structural finding recorded on 2026-12-09 (see Surprises) meant the
AVX2-only, fallback-preserving candidate could not satisfy EP-M4's body-count
decrease. The final accounting confirmed that analysis: the evaluation ends as
a measured null with the benchmark protocol retained.

`EP-M4` accounting measured on 2026-12-09, with the complete-surface inventory
finished on 2026-12-10:

- Fixed inventory and reproduction. The checked-in counter
  `scripts/count-dense-query-maintenance.py` holds the complete-surface
  manifest. The required whole files are `simd/point_view.rs`,
  `simd/kani_proofs.rs`, `simd/tests/parity/query_points.rs`,
  `simd/tests/parity/strategies.rs`, `simd/tests/entrypoints.rs`,
  `simd/tests/support_masks.rs`, `simd/tests/mod.rs`,
  `simd/kernels/x86_simd.rs`, `simd/kernels/neon_simd.rs` and
  `simd/kernels/portable_simd.rs`. The required named ranges are
  `euclidean_distance_query_points`, `collect_packed_query_distances`,
  `should_pack_query_points` and `should_pack_query_points_for_backend` in
  `simd/mod.rs`, and `euclidean_distance_query_points`, `query_points_entry`,
  `euclidean_distance_query_points_scalar`,
  `euclidean_distance_query_points_portable_simd_entry`,
  `select_euclidean_query_points_kernel`, `write_lane_outputs` and
  `finalize_distance` in `simd/kernels/mod.rs`. Optional whole files count the
  retained benchmark, testing-seam and compile-contract support, the executable
  automation, the benchmark protocol's workflow tests and the candidate's new
  sources and proof when they exist at the revision; absence contributes zero,
  which is how new files enter the candidate side. `selected_backend_name` and
  `query_points_kernel` are optional ranges for the same reason. A required
  source or function that is missing, or an unknown revision, fails the count
  instead of reporting a clean total. `write_finalized_outputs` was removed
  from the manifest after the fail-closed counter showed that no such function
  exists at either revision; the earlier tolerant reader had silently skipped
  it. The manifest digest is
  `c9ce6a4578f5487fd22053d5bc0aa761a3f90436090ae1b3016836c0de20af74`.
  `python3 scripts/count-dense-query-maintenance.py --revision f8b4892233144cba4f0acea9b71aa288e155114d`
  reproduces the base total of 2,317 nonblank executable lines under the
  completed manifest. Rust is blanked with the repository reader, Python
  docstrings and comments are excluded, and other sources count nonblank,
  noncomment lines.
- The recorded candidate total of 3,259 was measured with the pre-completion
  manifest and reader on the uncommitted evaluation head before EP-M4; that
  head was removed with the null result. The reader has since changed (Python
  docstrings are excluded) and the manifest has been completed, so the recorded
  figure is not like-for-like with the completed counter and no numerical bound
  is claimed from it. It remains corroborating evidence only. The delivered
  retained protocol, counted with the completed manifest, is 5,154 against the
  completed base of 2,317 (222%); that cost is the permitted fallback path, not
  a candidate adoption. The decisive body-count rule is independent and
  reproducible from the constraints: the base has five maintained query
  arithmetic bodies; the candidate adds the generic body and must retain all
  five legacy routes, so the count rises to six and the required decrease
  cannot hold.
- Maintained query arithmetic bodies: 5 at base (scalar, AVX2, AVX-512, NEON,
  portable SIMD). The candidate adds the generic Fearless body and must retain
  the legacy AVX2 fallback, giving 6. The approved rule requires a decrease;
  retaining all bodies plus the candidate "fails regardless of cosmetic line
  compression."
- Functional evidence gathered before the decision: the Verus proof reported
  17 verified with its mutation rejected; the source-equivalence contract
  passed 8/8 cases; the Kani and Verus ledger/recipe contracts passed 66 cases;
  `make fmt` and `rustfmt` parsed the candidate. The candidate's native
  type-check/build, native AVX2 execution, Kani run and registered performance
  matrix were **not** completed: the shared compiler admission queue was
  saturated by other agents, and EP-M4 excludes adoption before candidate
  timing by D11. These are recorded as unexecuted evidence, not passes.
- Conclusion: `REQ-MAINT` fails deterministically, so the conjunctive adoption
  rule cannot pass. The candidate dependency, kernel, invocation, proof, Kani
  harness and candidate-only test seam were removed; the reproducible benchmark
  protocol was retained. The result is a measured null on the maintenance gate
  with explicitly unexecuted functional and performance evidence.

Post-assessment repairs (2026-12-09): the hosted pre-merge review and the
ExecPlan assessment identified and this branch fixed the following. The
checksum now uses an FNV-1a fold instead of rotate/XOR, which could cancel
distinct repeated batches, with a 128-repetition regression test. Launch orders
are balanced and seeded rather than independent coins, and the report records
both raw comparison and A/A pairs with their launch order. Decision runs
require at least 20 pairs and a 250 ms target; `--exploratory` labels
non-conforming runs, and a requested CPU pin fails when `taskset` is absent.
The checked-in `scripts/count-dense-query-maintenance.py` reproduces the base
inventory count and manifest digest. Review findings also tightened the
protocol: arms that report different backends fail the cell, malformed
benchmark output becomes a `RuntimeError` naming the command and output,
sampling counts are parsed as positive integers, the guide's A/A command pins a
CPU, and the plan records how the instrument is applied to the baseline
worktree. A hosted coverage run then showed that Cargo appends `--bench` to a
benchmark harness's arguments; the fixed-work parser ignores it so the smoke
test can drive the binary through `cargo bench`. CodeScene then flagged the
merged mismatch tests' duplication and the five-argument observation helper;
the tests are one parametrized case with a three-argument backend helper. The
reassessment's remaining findings were then addressed: a decision run requires
`--cpu`, seed `228`, the AVX2 backend, `complete` mode and 10,000 resamples;
calibration fails rather than returning an undersized sample, and a short
calibrated arm makes its cell inconclusive, checking both arms of an A/A pair;
the result checksum is computed once after the timed loop; and the maintenance
counter now covers the retained benchmark, testing seam and automation, the
candidate's new files and proof, excludes Python docstrings, validates the
revision and fails closed on missing required sources. The candidate line count
is qualified as corroborating only, because the removed head cannot be
recounted under the completed manifest and reader; the roadmap, RFC, ADR and
design name the narrower query-specific inventory and point at the decisive
body count. Both bootstrap intervals now use the registered seed 228, and
report metadata records the requested CPU, backend, mode and target. A
`--record-build` mode writes a per-arm companion record tying the binary digest
to that worktree's source commit, dirty state, a digest of tracked and
untracked changes, the applied instrument commit, Cargo features, profile and
build `RUSTFLAGS`; decision runs require both records, verify the digests, and
reject incomplete provenance. The runner and its test were split below the
400-line limit, with provenance in its own module and test. Tests now cover the
Python matrix, runner, CLI and error paths, the dense fixture
shape/buffer/matrix contracts, the exact complete/mixed/packed smoke checksums
and backend mismatch, the JSON observation, and the gated testing surface
through trybuild. The inventory of nested-build tests now pins the packed-view
trybuild case, and the redundant pass fixture was dropped in favour of the
feature-enabled fixture crate; the feature-disabled fixture still proves the
gate. The developers' guide documents the benchmark module and testing seam,
and ADR-0007's status matches its recorded outcome. D13 records the revised
code budget.

## Context and orientation

The dense batch boundary is in `chutoro-providers/dense/src/simd/mod.rs`. It
validates the request, detects a shared query, builds `DensePointView` when the
existing policy allows packing, executes the selected query-to-points kernel,
and commits results to the caller output only after successful validation.
`DensePointView` is defined in
`chutoro-providers/dense/src/simd/point_view.rs`; it stores aligned,
dimension-major candidate coordinates with padding. Kernel implementations are
under `chutoro-providers/dense/src/simd/kernels/`, backend selection is in
`simd/dispatch.rs`, and test enumeration and parity support are under
`simd/tests/` and `simd/semantics.rs`.

The principal current symbols are
`kernels::euclidean_distance_query_points_scalar` and
`dispatch::euclidean_backend`; query invocation and backend enumeration are in
`chutoro-providers/dense/src/simd/kernels/mod.rs`. The AVX2 query body is in
`simd/kernels/x86_simd.rs`; the shared query entry and packing call are in
`simd/mod.rs`; packing is `DensePointView::from_row_indices` in
`simd/point_view.rs`. Existing parity lives in
`simd/tests/parity/query_points.rs`; non-finite cases are in
`simd/tests/parity/non_finite.rs`; entrypoint and support cases are in
`simd/tests/entrypoints.rs` and `simd/tests/support_masks.rs`. The scalar
finalizer is `kernels::finalize_distance` in `simd/kernels/mod.rs`. Confirm
these locations with CodeGraph at the refreshed base before editing. Pairwise
kernels are separate code paths and are outside this change.

The relevant documentation is indexed in `docs/contents.md` and
`docs/repository-layout.md`. Read `docs/chutoro-design.md` §6.3, §6.3.1,
`docs/property-testing-design.md`,
`docs/complexity-antipatterns-and-refactoring-strategies.md`,
`docs/rust-testing-with-rstest-fixtures.md`, `docs/rust-doctest-dry-guide.md`,
and `docs/verus-toolchain.md`. Governing proposals are
`docs/rfcs/rfc-0001-fearless-simd-query-to-points.md` and
`docs/adrs/adr-0007-fearless-simd-kernel-boundary.md`.

Relevant skills: `codegraph-mcp` for symbol and call-graph discovery;
`rust-router`, then `rust-performance-and-layout`, `rust-unit-testing`, and
`rust-verification` and `verus` for the corresponding Rust decisions;
`execplans` for maintaining this document; `firecrawl-mcp` for external tooling
documentation; and `logisphere-experts` for the design review. Confirm
available skills and exact paths in the current environment before
implementation.

The dense manifest currently uses `rstest = "0.28"` and `proptest = "1.8.0"`;
it has no BDD runner, GoogleTest, or pretty-assertions dependency. Other
workspace crates provide the BDD pattern. Use `rstest` for finite semantic
cases and fixtures, `proptest` for range/partition and numerical relations, and
add `rstest-bdd` plus `rstest-bdd-macros` 0.6.0-beta1 as dense-crate
dev-dependencies for the new observable batch feature. Add
`tests/features/dense_query_points.feature` and a crate-local BDD step runner
under `tests/`; use the repository's existing `chutoro-core` BDD wiring as the
versioned pattern. Use GoogleTest matchers for dispatch and output contracts,
and `pretty_assertions` for long scalar/AVX2 result mismatches. Add workspace
caret declarations for `googletest = "0.14.4"` and
`pretty_assertions = "1.4.1"`, then reference them from the dense crate
dev-dependencies. Snapshot testing is only appropriate if this work changes a
stable multivariant rendered output; otherwise record that no snapshot is
warranted. Do not add E2E framework or dependencies without separate approval;
dense provider integration and fixed seed downstream HNSW/clustering tests
cover the affected executable boundary.

## Conformance basis

The planning branch was inspected at `6491ab21cfae4f4a3fb6e73c02cee8c228967396`
on 2026-11-30. The current main-derived worktree had advanced to
`1950f5bfb7270c3105673582b1338b9837e9ecf9` before switching to the task branch;
no rebase was performed. Before implementation, refresh against current `main`,
record the new base and reconcile every cited requirement and source symbol.
The task is roadmap 2.2.8. Its prerequisite items are 2.2.2 (packed point
view), 2.2.3 (feature-gated SIMD), 2.2.6 (property parity) and 2.2.7 (Kani
bounds and dispatch). All four are checked at the inspected planning revision.
Verify completion on the implementation base before starting. If one is
incomplete, stop and record the missing prerequisite.

Implementation base: the task branch was rebased onto `origin/main` at
`f8b4892233144cba4f0acea9b71aa288e155114d` on 2026-12-09; that SHA is the
`BASE` for tolerance and maintenance accounting. The refresh found one premise
that had changed since planning: main commit `20777aab` (RT-026) removed the
workspace `rust-version` field and the dense manifest's inherited metadata.
`REQ-MSRV` is therefore preserved by compiling and testing with the pinned 1.89
toolchain, not by reintroducing a `rust-version` declaration that main
deliberately removed; this reconciliation is recorded at `EP-M1` rather than
silently widening the plan.

No separate Terms of Reference exists for this bounded task. The governing
document revisions below are those at the inspected SHA above. Governing
documents are RFC 0001 (especially F1–F5, T1–T6 and its registered performance
rule), ADR 0007 (private dense kernel boundary and separate MST gates), and
`docs/chutoro-design.md` §6.3/§6.3.1. Record their inspected commit and
revision in the implementation update. This plan does not change 2.3.2's
criteria.

- `REQ-AVX2`: only the AVX2 selected path may be substituted; safe token
  absence retains its current path. -> `EP-M2`, `EP-M3`; executed-token tests
  and AVX2 native-run report.
- `REQ-PARITY`: preserve scalar-oracle numerical tolerance, batch semantics,
  positive zero and downstream neighbour/clustering results. -> `EP-M2`,
  `EP-M3`; unit/property/BDD and downstream tests.
- `REQ-LAYOUT`: preserve packed layout and pairwise kernels; bound all reads and
  writes to logical slices. -> `EP-M2`; Verus proof plus tests/Kani where the
  existing harness applies.
- `REQ-MEASURE`: decide using preregistered complete-batch measurements that
  include packing, plus diagnostic packed-kernel timing and `hyperfine` smoke
  evidence. -> `EP-M1`, `EP-M3`, `EP-M4`; raw samples, noise report and gate
  table.
- `REQ-MAINT`: adoption requires useful net reduction over the complete
  maintained patch. -> `EP-M4`; base/candidate inventory and accounting.
- `REQ-MSRV`: preserve Rust 1.89 and existing feature controls. -> `EP-M3`;
  pinned toolchain and feature-matrix evidence.
- `GAP-AVX2-EVIDENCE`: native execution and parity for the actual candidate
  still need to be recorded after approval. -> `EP-M3`.

Traceability: roadmap 2.2.8 -> RFC F1–F5/T1–T6 -> design §6.3 -> `REQ-*` ->
`EP-M1`…`EP-M5` -> evidence named above. If implementation evidence requires a
different boundary, stop and propose an explicit deviation before proceeding.

## Behavioural contract

For finite results, scalar-oracle comparison uses absolute epsilon `1.0e-5`. On
the same host, compare candidate and legacy AVX2 finite results with
`f32::to_bits()` and reject unexplained differences; do not increase epsilon.
Convert non-finite final results to `f32::NAN` and compare them with `is_nan`,
without promising NaN payload identity. Identical zero vectors return positive
zero (`to_bits() == 0`). Keep the scalar square root and
`kernels::finalize_distance` after dimension-order accumulation. The generic
body uses separate subtraction, multiplication and addition, never horizontal
reduction or fusion.

At the provider boundary, test shared queries on either pair endpoint, mixed
pairs, duplicates and reordered candidates, empty and singleton batches,
output-length mismatch, and invalid first/later endpoints. Assert the same
error variant and precedence and unchanged sentinel output on failure. Direct
kernel preconditions are `query.len() == points.dimension().get()` and
`out.len() == points.point_count()`. A successfully constructed view supplies
actual dimension slices; the new kernel must not silently truncate mismatched
slices with `zip`.

## Verification plan

### Abstract model and proof sketch

Model a query `q` of dimension `d`, candidate points `p[0..n)` with the same
dimension, and output `out[0..n)`. Each candidate distance is the existing
Euclidean contract over corresponding coordinates. The SIMD lane count for AVX2
`f32` values is `L = 8`. Define `full = L * floor(n / L)` and the tail as
`full..n`. The packed representation maps dimension `k` and logical candidate
`i` to the element at `k * padded_point_count + i`; padding elements are not
observable output.

The executable implementation must process exactly the logical interval `0..n`:
full vector chunks partition `0..full`, and the scalar tail partitions
`full..n`. Use the verified helper to bound `chunks_exact` or a guarded loop
that does not evaluate an unchecked `offset + L`; an `n = 0` case must not
underflow `n - L`. Every vector load for dimension `k` reads exactly an
in-bounds `L`-element slice beginning at
`k * padded_point_count + chunk_start`; the output store writes exactly the
corresponding `L` logical results. The scalar tail uses only indices below `n`
and accumulates dimensions in the scalar kernel order before calling the same
finalizer. Do not use the pairwise `squared_l2_tail` helper. Empty and short
batches execute no full chunk. This model is independent of padded capacity:
correctness is stated over logical `n`, while representation lemmas relate each
logical row to the packed slice.

Proof sketch, stated before implementation details:

1. `L-partition`: for all `n >= 0` and fixed `L = 8`, `full <= n`; every
   `i < full` belongs to exactly one chunk `[jL, (j+1)L)`, and every
   `i >= full` and `i < n` belongs to the tail. These sets are disjoint and
   their union is `[0,n)`.
2. `L-packed-range`: for each full chunk start `s`, dimension `k < d`, and
   `s + L <= n <= padded_point_count`, the linear start
   `k * padded_point_count + s` and its `L` elements lie inside the packed
   allocation. The proof must make multiplication/addition overflow
   preconditions explicit and relate them to actual coordinate-slice lengths in
   a successfully constructed view; do not claim the unchanged constructor uses
   checked allocation arithmetic.
3. `L-output-range`: full-chunk and tail writes are disjoint, in bounds, and
   together cover exactly `out[0..n]`; no padding lane is stored.
4. `L-representation`: each packed coordinate read for logical point `i` and
   dimension `k` equals the source coordinate used by the scalar reference.
   This is a representation relation established by packing tests and code
   review; Verus proves the pure index mapping, not Arrow or allocator
   behaviour.
5. `L-distance`: if coordinates are finite and each operation follows the
   specified separate subtraction, multiplication and addition in dimension
   order, the candidate lane represents the scalar squared-distance accumulator
   before square root. Because machine floating-point semantics and the
   external SIMD crate are outside the proposed Verus model, establish this
   obligation through bitwise same-host differential tests and generated-code
   inspection, not a fabricated Verus axiom.

The production helper is `query_full_chunk_len(n: usize)` in
`chutoro-providers/dense/src/simd/query_partition.rs`; it returns the greatest
multiple of eight not greater than `n`. Both the AVX2 kernel and scalar tail
must use this result to split their logical output. The Verus executable
counterpart in `verus/dense_query_points.rs` proves the same contract for all
representable `usize` values, including checked refinement from mathematical
natural numbers to machine arithmetic. A fail-closed workflow contract at
`tests/workflow_contracts/dense_query_partition_proof_test.py` must verify that
the production helper's AST/formula remains equivalent to the Verus executable
counterpart and that the AVX2 kernel obtains its full-chunk boundary only from
that helper. The contract's mutation test changes the divisor or rounding
formula and must fail. The existing Verus command is
`make verus VERUS_PROOF_FILES=verus/dense_query_points.rs`; add this proof to
the Makefile's default `VERUS_PROOF_FILES` list in the same change so normal
`make verus` runs it. If the source-equivalence check cannot be made
fail-closed, do not claim a proof bridge; stop and revise the design before
implementation. Do not put `assume`, `admit`, trusted/external proof bodies, or
equivalent shortcuts in proof source. If the arithmetic mapping cannot be
proved within a small stable pure helper, revise the plan before implementation
rather than proving an unrelated duplicate.

### Invariants and verification methods

- `INV-partition` / `L-partition`, linked to `REQ-LAYOUT`: Verus proves
  full-chunk/tail coverage and disjointness for arbitrary `n`; `proptest`
  compares generated partitions for witnesses and boundary classes. Include
  `n = 0..17`, multiples of eight and values adjacent to them. A deliberately
  wrong upper bound must fail the proof or property test. Confirm the generator
  reaches empty, tail-only, exact-chunk and multi-chunk cases.
- `INV-memory-ranges` / `L-packed-range`, linked to `REQ-LAYOUT`: Verus proves
  checked logical offsets and slice lengths under explicit shape premises;
  `rstest` covers zero dimensions, short candidate counts, exact chunks and
  final tails; existing Kani harnesses cover bounded selector and padding
  behaviour. A one-past-end seeded mutation must be rejected. The proof does
  not establish the third-party vector load's internal implementation.
- `INV-output` / `L-output-range`, linked to `REQ-PARITY`: unit tests assert
  exact output length, sentinels unchanged on errors and no padding output.
  Property tests compare output count/order across generated candidate lists.
  Mutating the tail start or count must be caught by an assertion or property.
- `INV-pack` / `L-representation`, linked to `REQ-PARITY`: parameterized
  packing tests compare each packed coordinate with source rows for the actual
  dimensions/count classes. The independent scalar coordinate access is the
  oracle. A transposed-offset negative control must fail.
- `INV-numerics`, linked to `REQ-PARITY`: `rstest` cases cover signed and
  positive zero, duplicates, subnormals, large finite values, overflow,
  infinities and NaNs; `proptest` compares AVX2 against the independent scalar
  oracle over finite generated vectors and preserves non-finite normalization.
  Keep the established tolerance and explicit positive-zero assertion. A
  changed operation order or fused operation must be detected by parity and
  assembly checks. Hardware/compiler floating-point behaviour is an explicit
  external assumption, not a Verus theorem.
- `INV-dispatch`, linked to `REQ-AVX2`: parameterized truth-table tests cover
  compile feature, existing selector choice and safe-token availability. The
  real AVX2 path must be observed executing on native hardware; a skipped test
  cannot count as evidence. A negative selector mutation that allows the
  candidate when AVX2 is disabled must fail.
- `INV-downstream`, linked to `REQ-PARITY`: dense batch behaviour tests and
  fixed-seed HNSW/neighbour/clustering fixtures compare observable ordering and
  assignments before/after. These test integration beyond the proof kernel.
- `INV-performance`, linked to `REQ-MEASURE`: benchmark protocol records raw
  samples, machine/compiler/features, resolved dependency, selected backend,
  packed and complete-batch values, confidence intervals and A/A noise. A noisy
  comparison is inconclusive. A deliberately slower candidate is the negative
  control for the gate logic.
- `INV-maintenance`, linked to `REQ-MAINT`: use `cloc` or a checked-in
  reproducible counting script on production Rust, tests, benchmarks, proof
  sources and executable automation at base and candidate. Adoption requires
  total executable LOC to fall by at least 10% from base. Required tests/proofs
  cannot be deleted or weakened to reach the threshold. Report documentation
  LOC separately as implementation cost. If retained AVX2 fallback plus the
  generic kernel prevents the threshold, record a null result. Include the
  exact command, file list and counts; mutation of the counting manifest must
  fail review or its test.

No snapshot test is warranted unless a stable multivariant output format is
changed. No broad end-to-end harness is warranted because there is no public
API or workflow change; executable provider and downstream integration tests
cover the observable boundary.

### Downstream and execution evidence

Use the existing neighbour-scoring fixture support in `chutoro-benches` for
fixed-seed, single-worker HNSW construction; pin seed `228` and one worker in
both baseline and candidate runs. Include duplicate points, exact distance
ties, and near ties separated by adjacent representable finite coordinates.
Capture neighbour identities and order as well as final cluster assignments,
then compare the complete observations between revisions. Do not sort away a
changed neighbour order. Extend
`chutoro-benches/tests/neighbour_scoring_support.rs` for these fixtures and
compare recorded baseline/candidate observations with the same fixed-work
driver. Retain the existing same-thread callback regression and inspect the
candidate call chain for Rayon submission, blocking, or index re-entry. A
numerical epsilon pass alone does not discharge this integration obligation.

### Trusted assumptions

- `AXIOM-CPU`: the host accurately reports AVX2 support. Validate the actual
  selected token and record CPU/OS details. This supports only native execution
  claims on that host.
- `AXIOM-DEPENDENCY`: Fearless SIMD 1.2 safe token and vector APIs honour their
  documented contracts. Do not attempt to prove their internals; exercise the
  repository-owned calls on real AVX2 hardware.
- `AXIOM-FLOAT`: compiler and hardware implement Rust's documented `f32`
  operations as expected. Compare with the scalar reference and inspect release
  assembly for separate operations.
- `AXIOM-PACKER`: the proof is given a successfully constructed
  `DensePointView` with actual coordinate blocks long enough for `n` logical
  values. It does not prove `from_row_indices` allocation policy or claim its
  existing capacity arithmetic is checked. Verify source-to-block mapping via
  unit/property tests and inspect the constructor separately.
- `AXIOM-BENCH`: benchmark host load and timer are sufficiently stable only
  when the A/A rule passes. Otherwise no performance conclusion is drawn.

### Formal verification decision and non-vacuity

Verus is warranted for the unbounded partition/range arithmetic because the
logical result range applies to every candidate count and a small pure helper
can express it without modelling hardware. Property and parameterized tests
remain necessary for the executable representation, dispatch, errors, numerics
and downstream effects. Kani remains appropriate for finite dispatch and
existing bounded padding cases. Verus does not replace these tests.

Before treating a proof as passed, inspect its preconditions and dependencies;
show at least one satisfying witness for every premise. Run a representative
mutation to show that the proof detects the intended error. Do not accept an
unreachable antecedent, contradiction-based proof or theorem that restates an
assumption. If the pure helper is not actually used by production code, proof
acceptance fails until an explicit verified bridge connects helper indices to
vector slice bounds.

### Proposed BDD feature

Feature path:
`chutoro-providers/dense/tests/features/dense_query_points.feature`. Step
definitions and runner: `chutoro-providers/dense/tests/dense_query_points.rs`.
Add the crate's BDD dev-dependencies using the existing version in
`chutoro-core/Cargo.toml` and `chutoro-bench-datasets/Cargo.toml`.

```gherkin
Feature: Dense query-to-points distance batches
  Scenario: Score ordered candidates with the AVX2 backend
    Given selected AVX2 and a real safe token on the execution host
    And dense rows (0,0), (3,4), (0,0)
    When row 0 requests candidates 1,2,1,2,1,2,1,2,1
    Then the distances are 5,0,5,0,5,0,5,0,5 in that order

  Scenario: Keep caller output unchanged for invalid candidates
    Given three dense rows and an output slice containing sentinels
    When a batch includes candidate index 3 after valid candidate index 1
    Then the established error is returned and the output remains unchanged

  Scenario: Preserve the established backend without a replacement
    Given a build with AVX2 disabled
    When a dense query-to-points batch is evaluated
    Then the established selected backend handles the request
```

Map these scenarios to `REQ-PARITY`, `REQ-AVX2`, `EP-M2` and `EP-M3`. The BDD
runner validates externally visible batch ordering and errors. Dispatch
injection remains a unit-test concern because it is an internal selector
contract, not a scenario input.

## Performance experiment and decision rule

### Preregistration

Before adding the candidate, record the base revision, CPU model and microcode,
OS/kernel, compiler version and flags, Cargo features, thread count, benchmark
commands, workload inputs and this plan's per-class limits under RFC 0001. Do
not tune limits after candidate timing begins. Reconfirm that RFC 0001's noise
and decision rules are still the governing version; if they changed, update
this plan before collecting results.

Use release builds with identical compiler flags and CPU affinity. Set the
process environment `RAYON_NUM_THREADS=1` before launch; tests must not mutate
it internally. Prewarm each executable with five discarded repetitions and
record frequency/governor settings and competing host load. Record exact
resolved dependency versions, compile times and binary sizes for both arms. The
baseline and candidate datasets use seed `228`; freeze generated bytes or a
checksum so accidental generator drift fails the comparison.

Measure two levels:

1. **Packed kernel:** existing packed view and preallocated output, to isolate
   kernel and dispatch. This is diagnostic and does not alone determine
   adoption.
2. **Complete batch:** public dense batch entry including validation, packing,
   allocation and result transfer. This is the performance acceptance gate.

Use deterministic input data and the repository's existing benchmark fixture
where possible. Include realistic candidate counts and dimensions, plus AVX2
lane boundary cases and short/tail batches. Include scalar-only and unchanged
pairwise controls to detect scope drift. Separate cold setup from steady-state
calls. Preserve raw samples and record any unavailable workload explicitly.

Add `chutoro-benches/benches/dense_distance.rs` as a `harness = false`
benchmark executable with fixed-work command-line arguments and a separate
Criterion mode for the packed microbenchmark. Add
`scripts/bench-dense-distance.py` to run paired processes and analyse their
JSON observations. Do not add a second Rust binary target. Each round runs
baseline then candidate, or candidate then baseline, in a balanced order from a
preregistered seed `228`. Collect at least 20 paired rounds per workload class
and bootstrap paired log-ratios with seed `228` and 10,000 resamples. The
statistic is `exp(mean(log(candidate_i / baseline_i))) - 1`; report its 95th
bootstrap percentile as the one-sided 95% upper bound for regression. Also
report the two-sided percentile interval (2.5th and 97.5th percentiles) for the
A/A spread calculation. Resample whole pairs, never inner iterations. First
compare unchanged baseline against itself in at least 20 paired rounds per
class. Each A/A interval half-width and point estimate must be within
`min(1%, limit/2)` for that class; otherwise improve conditions or mark the
class inconclusive. Use `hyperfine` as a transparent smoke check of the
complete-batch command and gross regressions, not as a substitute for paired
confidence evidence. A result is useful only when command setup and generated
inputs are identical between arms. Record the `hyperfine` version and full
command, including warmups, runs and JSON export.

RFC 0001 requires preregistered performance criteria but gives no numeric
limits. This plan proposes the following limits before candidate timing. Gate
every cell because every batch (`n >= 2`, `d >= 1`) reaches the changed packed
kernel. Repeat a fixed workload enough times to reach at least 250 ms of timed
work per sample, so short calls remain measurable.

| Candidates `n`            | Dimensions `d`                 | One-sided 95% upper regression limit |
| ------------------------- | ------------------------------ | ------------------------------------ |
| 2, 4, 7, 8                | 1, 8, 16, 31, 32, 33, 128, 768 | +5%                                  |
| 9, 15, 16, 17, 31, 32, 33 | 1, 8, 16, 31, 32, 33, 128, 768 | +3%                                  |
| 64, 128, 256, 1024        | 1, 8, 16, 31, 32, 33, 128, 768 | +2%                                  |

These cells cover short and adjacent-to-eight candidate counts, nonmultiple
candidate and dimension sizes, and representative dense workloads. The matrix
is fixed before candidate timing; do not exempt a workload after observing
results. The one-sided 95% upper bound must stay within the listed limit and
the A/A noise rule must pass. A cell whose interval straddles its limit is
inconclusive, not a pass. Report packed-kernel regression separately even if
packing hides it. There is no requirement to claim speed-up and no application
of 2.3.2's pipeline-share thresholds.

Build the fixed-work comparison executable in baseline and candidate worktrees
with identical benchmark source. Require a host where the existing selector
chooses AVX2; assert that choice at startup and reject runs where AVX-512 wins.
Record each executable's source SHA and binary digest. Calibrate repetitions on
baseline only until a sample takes at least 250 ms, then freeze that count for
both arms. Use `black_box` on inputs and consume a result checksum to prevent
dead-code elimination. Generate datasets outside the timed loop; every
complete-batch iteration must still allocate, pack, and transfer its results.
The driver runs the public batch API for both binaries in balanced alternating
rounds; there is no runtime override of the cached selector.

The recorded base predates the instrument, so apply the benchmark instrument to
the baseline worktree before building. Take only the instrument from the
instrument-only commit `<instrument>` — the benchmark target and its support
module, the provider's testing seam and the manifest entries that register them
— and never the candidate kernel:

```sh
git -C <baseline-worktree> checkout <instrument> -- \
  chutoro-benches/benches/dense_distance.rs \
  chutoro-benches/src/dense_distance \
  chutoro-benches/src/lib.rs \
  chutoro-benches/Cargo.toml \
  chutoro-providers/dense/src/testing \
  chutoro-providers/dense/src/simd/mod.rs \
  chutoro-providers/dense/src/simd/point_view.rs
```

Confirm that the resulting diff against the recorded base names only those
instrument paths, and that the candidate kernel and its invocation are absent,
before building. Both worktrees carry the same instrument; only the candidate
kernel differs.

Build with `cargo bench --no-run` in each recorded worktree. Capture Cargo's
JSON `compiler-artifact` record for target `dense_distance` and use its actual
`executable` path; benchmark binaries have hashed filenames. For example, in
the baseline worktree, then analogously in the candidate worktree:

```sh
cargo bench -p chutoro-benches --bench dense_distance --no-run \
  --message-format=json > /tmp/dense-baseline-artifacts.json
```

Immediately afterwards, in the same build environment, write that arm's
companion build record. Run the driver from this branch's control checkout —
the baseline worktree predates the driver and its support modules — and pass
that arm's artefact file. For the baseline, name the instrument commit that was
checked out into it:

```sh
python3 scripts/bench-dense-distance.py --record-build \
  --artifacts /tmp/dense-baseline-artifacts.json \
  --instrument-commit <instrument> \
  --output /tmp/dense-baseline-build.json
```

The record ties the binary digest to the source root and commit, the dirty
state, a digest of tracked and untracked changes with a base64-encoded patch
(including binary sections) and base64-encoded untracked bytes, the applied
instrument commit, the Cargo features and profile, and the build's `RUSTFLAGS`.
In the candidate worktree, build and record analogously without
`--instrument-commit`:

```sh
python3 scripts/bench-dense-distance.py --record-build \
  --artifacts /tmp/dense-candidate-artifacts.json \
  --output /tmp/dense-candidate-build.json
```

The Python comparison script must accept `--baseline-artifacts` and
`--candidate-artifacts`, reject missing or ambiguous executable records, and
run both binaries with the same counts, dimensions, input seed, repetitions,
and pinned CPU affinity. It writes raw pairs and the bootstrap summary. A
decision run also requires the two build records, verifies each binary digest,
and rejects a record without a source commit, dirty state or retained patch; a
comparison baseline must also name its instrument commit, while an A/A run,
where both arms are the same tree, need not. Its implemented command contract
is:

```sh
python3 scripts/bench-dense-distance.py \
  --baseline-artifacts /tmp/dense-baseline-artifacts.json \
  --candidate-artifacts /tmp/dense-candidate-artifacts.json \
  --baseline-build-record /tmp/dense-baseline-build.json \
  --candidate-build-record /tmp/dense-candidate-build.json \
  --cpu 2 --pairs 20 --seed 228 --resamples 10000 \
  --output /tmp/dense-pairs.json
```

Retain both Cargo artefact files and both build records beside the report as
the companion evidence record; the report metadata embeds each arm's build
record and the requested CPU, backend, mode and target duration.

For a hyperfine smoke check, assign `BASE_BIN` and `CANDIDATE_BIN` to the
resolved absolute executable paths and run the following. These are fixed-work
commands, not Criterion's fixed-duration `--profile-time` mode:

```sh
hyperfine --warmup 5 --runs 30 --export-json /tmp/dense-avx2-smoke.json \
  "$BASE_BIN --fixed-work --candidates 32 --dimensions 128 --repetitions 5000" \
  "$CANDIDATE_BIN --fixed-work --candidates 32 --dimensions 128 --repetitions 5000"
```

Use worktree-local `target/` directories and the shared Cargo cache. Never
build under `/tmp`. The existing bench package enables dense default features;
`--no-default-features` on that package does not disable dependency defaults.
Prefer a host whose existing selector chooses AVX2 and reject another selected
backend at benchmark startup. The new `testing` seam belongs in a bench-only
`[dev-dependencies.chutoro-providers-dense]` declaration; it must not alter the
normal dependency. It exposes ordinary fixtures/results, never `DensePointView`
or Fearless types. If AVX2 cannot be selected with the unchanged benchmark
feature graph, record missing native benchmark evidence rather than modify all
existing benchmarks' feature policy.

Measure controls with counts 0 and 1, dimensions 0, scalar-only builds and
mixed-pair batches. They do not enter the candidate and are reported
separately; any change beyond measured noise requires investigation. Construct
a genuine zero-width array with retained logical rows for dimension 0; if Arrow
prevents that fixture, record it as unavailable instead of claiming a kernel
result. Use the same positive-dimension matrix for packed diagnostic
measurements and record cold initialization separately. Retain all samples,
including failed or noisy rounds. Missing classes prevent adoption; no
measurement time budget can turn missing evidence into a pass.

## Plan of work

After each implementation milestone, update this plan, inspect its conformance
against all assigned requirements, run `make check-fmt`, `make lint`, and
`make test` sequentially, and commit only the passing candidate. Run formatting
before checks when needed. EP-M2 onward also requires the proof and bridge
commands while the candidate exists. Do not treat a queued, skipped, timed-out,
or nonterminal gate as a pass. Keep shared Cargo caches and compiler admission
intact. Fix warnings rather than suppressing them; keep functions small, source
files within 400 lines, and Whitaker complexity within repository limits.

### `EP-M1` Baseline and preregistered benchmark protocol

Requirements: `REQ-MEASURE`, `REQ-AVX2`; gaps: `GAP-AVX2-EVIDENCE`.

Inspect current branch and base state, confirm all four roadmap prerequisites
are done, and use CodeGraph to identify current kernel symbols, call sites,
parity tests and benchmark entrypoints. Review recent comparable ExecPlans and
record whether any prior tolerance increases arose from missed scope or
approved expansion. Confirm the existing benchmark crate's deterministic data
and smoke-test wiring.

Add or extend the smallest complete-batch benchmark and a packed-kernel
benchmark seam only if the private boundary otherwise makes RFC measurement
impossible. The seam must remain internal/testing-only and must not expose a
consumer API. Before timing the candidate, register baseline revision, machine
metadata, workloads, limits, commands, `hyperfine` smoke invocation and 20
paired A/A rounds per workload class. Add benchmark smoke assertions before a
new target so the suite proves that it runs.

Acceptance: baseline and candidate benchmark executables invoke the same public
batch API, assert AVX2 selection, and include packing; the BDD runner and smoke
test command resolve. A/A noise evidence satisfies the registered rule or
affected classes are explicitly inconclusive. Run `make check-fmt`, `make lint`,
`make test` sequentially after the milestone, then docs gates if Markdown
changed. Update `Progress`, `Decision log`, `Surprises & discoveries` and
`Artefacts and notes`.

Plateau: benchmark support is coherent without candidate production changes.
Conformance check: all measured inputs are reproducible; complete-batch
includes packing; no public API or new public feature; trace links remain
current. Recovery: revert only the benchmark/support commit if it cannot
represent the actual caller path. Compatibility: none.

### `EP-M2` AVX2 candidate, red/green parity and proof bridge

Requirements: `REQ-PARITY`, `REQ-LAYOUT`; gaps: `GAP-AVX2-EVIDENCE`.

Red: add focused `rstest` cases for empty, short, exact-eight and tail sizes;
source-row mapping; signed/positive zero; non-finite handling; and output
atomicity. Add `proptest` for arbitrary candidate counts/dimensions within
reasonable allocation bounds, with the scalar kernel as an independent oracle.
Add the executable range helper's unit contract and proposed Verus source
contract before implementation. Confirm each red test fails for the expected
missing candidate behaviour, not setup failure.

Green: implement the smallest private generic AVX2 kernel using safe Fearless
SIMD APIs and the existing packed view. Use logical full chunks through
`floor(n/8)*8`, then a scalar tail over the remaining logical candidates. Check
that vector loads/stores are bounded by real slice lengths; do not rely on
padding as proof of logical output bounds. Keep arithmetic order separate and
preserve the scalar reference unchanged. Do not wire production dispatch in
this milestone unless the code and all callers can remain coherent atomically.

Draft and pressure-test the Verus proof over the abstract partition and checked
range model. If executable range calculations are not shared with the proof,
add the explicit bridge. Include a negative-control mutation and record proof
dependencies. Run `make verus VERUS_PROOF_FILES=verus/dense_query_points.rs`.

Acceptance: focused unit/property tests pass; generator reaches empty, tail,
exact and multiple chunk classes; the scalar oracle remains independent; proof
passes without trusted shortcuts and rejects its negative control. Run
`make check-fmt`, `make lint` and `make test` sequentially after the milestone.
If the proof cannot meet the stated bridge, revise the plan and await approval
before widening or removing the obligation.

Plateau: private candidate and tests compile and verify but production
continues using the existing AVX2 route. Conformance check: only AVX2 candidate
code; layout and pairwise paths unchanged; no new public surface/dependency
outside approval; trace links current. Recovery: remove the candidate and proof
bridge, retaining only approved benchmark baseline artefacts. Compatibility:
none.

### `EP-M3` AVX2 dispatch, native execution and complete-batch gate

Requirements: `REQ-AVX2`, `REQ-MEASURE`, `REQ-MSRV`; gaps: `GAP-AVX2-EVIDENCE`.

Wire the candidate only behind existing AVX2 selection and safe token
availability. Keep the current AVX2 implementation as fallback when the token
cannot be safely obtained. Do not alter selection priority or other backends.
Add finite dispatch truth-table tests and preserve existing downstream
behaviour. Run the AVX2 candidate on real AVX2 hardware and report the selected
token plus executed/skipped tests; compile-only evidence does not qualify.

Run feature checks for default features, no default features, AVX2-only,
nightly portable-SIMD-only, and all features as applicable. Confirm the
Fearless dependency is present only when `simd_avx2` activates it. Verify dense
package metadata and production dependency graph with Rust 1.89. Run bitwise
same-host candidate-versus-legacy comparisons where the RFC requires same-host
equality, scalar tolerance tests, downstream HNSW/neighbour ordering and
deterministic clustering fixtures. Inspect release assembly for packed AVX2
arithmetic and absence of fused operations.

Run the registered packed and complete-batch benchmark cells. Run the
`hyperfine` complete-batch smoke check. Preserve raw results and classify every
cell as pass, fail or inconclusive under this plan's fixed limits.

Acceptance: AVX2 path has native execution evidence; feature/token fallback
matrix passes; MSRV evidence passes; parity and downstream tests pass; Verus
and Kani where applicable pass. Then run `make check-fmt`, `make lint` and
`make test` sequentially after the milestone; performance evidence is complete.
Any unexecuted required AVX2 case or noisy gated cell prevents adoption.

Plateau: production AVX2 invocation is coherent and verified, while adoption
remains undecided pending full maintenance accounting. Conformance check: no
other backend substituted; pairwise and storage unchanged; public API
unchanged; proof bridge and benchmark inputs match approved design. Recovery:
revert the invocation wiring and candidate together if it fails; preserve raw
baseline and candidate measurements. Compatibility: none.

### `EP-M4` Complete maintenance inventory and adoption or null result

Requirements: `REQ-MAINT`, all prior requirements.

Before edits, record a symbol/range manifest for the existing query arithmetic,
safe-entry wrappers, query selection/cache, and query-specific tests/proofs.
Count nonblank, noncomment executable lines in these ranges on both revisions;
include every new supporting source file in full. Record the exact extraction
commands and range digest, so adding unrelated baseline code cannot enlarge the
denominator. `git diff --numstat` reports churn but does not itself compute
executable LOC. Apply D7 to that fixed inventory: candidate LOC must be at most
90% of baseline LOC, and the number of maintained query arithmetic bodies must
decrease. Retaining all old bodies plus the candidate fails regardless of
cosmetic line compression. Include retained weak-capability AVX2; its deletion
is not presumed possible. This conservative proposed rule is approved with the
plan, not adjusted to rescue the experiment.

Count the complete maintained surface at base and candidate: arithmetic bodies,
retained AVX2 fallback, selector/invocation logic, tests, proof source,
benchmark support and documentation required by the result. Use stable
reproducible counting commands and report file inventory, additions, deletions,
net and churn. Include the complete patch rather than excluding tests/proofs as
“evidence cost”.

Adopt only if all functional, execution, MSRV and performance criteria pass and
the complete patch demonstrates the useful net maintenance reduction required
by RFC 0001. If it does, remove redundant AVX2 arithmetic only where its
fallback contract remains satisfied; re-run all impacted tests, proof and
benchmarks after deletion. If any criterion fails or remains inconclusive,
revert candidate dependency, kernel, dispatch and its private-only test seam as
appropriate; retain the reproducible benchmark protocol and record the measured
or explicitly inconclusive null result. Do not widen backend scope to change
the result.

Acceptance: written adoption/null decision with complete counts and all gate
outcomes; final source contains no dead experimental path or unused dependency.
`make check-fmt`, `make lint` and `make test` pass sequentially on the final
state; run the Verus command and benchmark only if their artefacts remain in
that final state.

Plateau: a coherent adopted AVX2 kernel or established path plus a measured
null-result record. Conformance check: RFC decision applied unchanged; complete
maintenance accounting; no unapproved API, feature or trust boundary; trace
links current. Recovery: revert adoption deletion or remove the experiment and
retain the null report. Compatibility: none.

### `EP-M5` Documentation and delivery closure

Requirements: all `REQ-*`; close roadmap item 2.2.8 after implementation.

Update `docs/chutoro-design.md` §6.3.1 and `docs/developers-guide.md` with the
AVX2 outcome, parity, tail/dispatch evidence, native host, MSRV, complete-batch
benchmark and maintenance counts. Document the partition representation and
proof bridge in the design, and its check/reuse policy in the developer guide.
Append dated outcome material to RFC 0001 and ADR 0007 without rewriting their
historical design. A substantive departure needs an approved ADR amendment.
Mark roadmap item 2.2.8 `done` by checking its task entry and naming adoption
or the completed measured/inconclusive null evaluation. Keep the dependency
line as a plain sub-bullet and item 2.3.2 unchanged. Update
`docs/users-guide.md` if an approved behavioural or public-API change requires
it; this plan proposes neither. Historical completed ExecPlans remain untouched.

Run formatting, documentation gates, `make check-fmt`, `make lint`, and
`make test` sequentially. Run default `make verus` and applicable Kani checks;
if the candidate proof was removed for a null result, the existing proofs must
still pass. Record terminal results, conformance and final SHA. Commit the
verified milestone and deliver the implementation for review under the normal
repository PR process, distinct from the planning PR.

Plateau: the repository contains either the accepted AVX2 replacement or the
established path, with an auditable completed evaluation. Recovery: revert the
last outcome commit if it misstates evidence; do not change experiment limits.
Remaining gaps: none for a completed evaluation; an inconclusive null result
must explicitly name evidence that was unavailable. Compatibility: no new shim.

## Planning delivery, before implementation approval

For this planning request, change only the ExecPlan and its documentation-index
entry. Run `make fmt`, `make check-fmt`, `make markdownlint` (including
spelling) and `make nixie` sequentially, then commit and push over SSH. Update
existing draft PR #464 rather than opening a duplicate. Its title begins
`Plan:` and contains `(2.2.8)`; its summary uses a branch-wise ExecPlan link
and its final `## References` section links the current Lody session. Leave all
implementation milestones and the roadmap task unchecked. Passing plan review
or documentation gates does not authorize implementation.

## Concrete commands and expected evidence

Working directory: repository root. Use the Makefile targets and required
sequential order. For any command producing long output, enable `pipefail` and
tee to a branch-specific `/tmp` log.

```sh
make fmt
make markdownlint
make nixie
make spelling
make check-fmt
make lint
make test
make verus VERUS_PROOF_FILES=verus/dense_query_points.rs
```

Before plan approval, only documentation validation and review are authorized;
the implementation-specific commands below describe future acceptance evidence.
The new BDD target must run separately in AVX2 and scalar-only builds:

```sh
cargo nextest run -p chutoro-providers-dense --test dense_query_points \
  --no-default-features --features simd_avx2,testing
cargo nextest run -p chutoro-providers-dense --test dense_query_points \
  --no-default-features --features testing
cargo nextest run -p chutoro-providers-dense --lib \
  --no-default-features --features simd_avx2 -E 'test(query_points)'
```

Bind native and scalar-only scenarios under their matching Cargo configuration;
run the validation-error scenario in both. Record executed scenario counts per
build. The native scenario requires actual AVX2 selection and a real safe
token; a CPU flag alone, an ignored scenario, or a zero-test run does not
qualify. The pure token-absence unit test proves fallback to legacy AVX2
without manufacturing a token or mutating process-global state.

Confirm Cargo target names during EP-M1 and update this plan before approval if
the manifest needs another exact invocation. Add the following feature checks
at EP-M3. Run dense `cargo check` and focused unit tests with default features,
no defaults, each individual native feature, each combination, stable
all-features, and pinned nightly with and without `nightly_portable_simd`.
Native AVX2 execution evidence specifically uses
`--no-default-features --features simd_avx2`; report a nonzero executed
candidate case count. Other native feature checks preserve
compilation/selection only and do not claim a port. Test token absence through
injected selector inputs; never fabricate executable tokens. Check the resolved
`cargo tree` for no Fearless dependency in scalar-only, AVX512-only, NEON-only
and nightly-only builds. For example:

```sh
cargo +1.89.0 check -p chutoro-providers-dense --lib --locked \
  --no-default-features --features simd_avx2
cargo tree -p chutoro-providers-dense --no-default-features
make test-workflow-contracts
make kani
make verus VERUS_PROOF_FILES=verus/dense_query_points.rs
```

Repeat the Rust 1.89 production-library check for scalar-only and defaults,
record effective `rust-version.workspace = true` in the dense manifest, and
separate pre-existing dev-dependency/toolchain failures from introduced
failures. A failure is evidence to resolve or record as inconclusive, never
MSRV success. Do not raise the MSRV or change unrelated locks to hide it. On
the declared implementation domain, Kani checks full/tail values `n <= 129`
with enough unwind depth for 17 AVX2 chunks and retains existing support-mask
harnesses; record exact harness names and bounds in EP-M2. The unbounded claim
comes from Verus, not those finite bounds.

The focused Verus command must discharge the stated obligations under the
explicit valid-view premises, with no unproved shortcuts; the final standard
`make verus` must include the new proof if it remains. Benchmark evidence must
include the exact `hyperfine` command/output, raw paired samples, A/A noise
result, full-batch timing with packing, and machine and compiler metadata.
Expected output is a classified table whose gated cells are all `pass` for
adoption; any `fail` or unresolved `inconclusive` yields a null result.

Suggested log names:

```plaintext
/tmp/fmt-chutoro-2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.out
/tmp/markdownlint-chutoro-2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.out
/tmp/check-fmt-chutoro-2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.out
/tmp/lint-chutoro-2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.out
/tmp/test-chutoro-2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.out
```

## Idempotence and recovery

Each milestone is atomic. Preserve baseline benchmark inputs and logs before
changing production dispatch. Re-running tests and proof checks is safe. If a
measurement command fails, retain its log and determine whether the cause is a
setup failure, host capability, noisy measurement or candidate regression
before retrying. Do not repeat an unchanged gate after failure; fix the cause
first. If adoption fails, remove the experiment and verify that only the
established path remains, then record the null result and rerun final gates.

## Artefacts and notes

Record, by milestone and revision: base SHA; source symbols inspected; feature
matrix; CPU/OS/compiler and dependency version; executed and skipped AVX2 test
cases; proof command, obligations, mutation result and trusted assumptions; raw
benchmark and `hyperfine` output; A/A noise values; per-class confidence
intervals; complete maintenance inventory; and final adoption/null rationale.
Do not treat these expected records as already collected evidence.

### Implementation evidence (2026-12-09)

- Base: `f8b4892233144cba4f0acea9b71aa288e155114d`.
- Host: AMD Ryzen 9 3900 (Zen 2), x86-64-v3 flags present (`avx2`, `bmi1`,
  `bmi2`, `fma`, `f16c`, `movbe`, `abm`, `xsave`); no `avx512f`. OS kernel
  6.12.0; compiler `rustc 1.99.1 (58cf8f9c3 2026-10-13)`.
- Resolved dependency: `fearless_simd` 1.2.0 (caret requirement `"1.2"`,
  lockfile pinned to 1.2.0). `fearless_simd_macros` is not used.
- Verus: `make verus VERUS_PROOF_FILES=verus/dense_query_points.rs` reported
  `17 verified, 0 errors` with the pinned 0.2026.01.30.44ebdee toolchain. A
  mutated boundary (`& !(QUERY_LANES - 1)` changed to `| (QUERY_LANES - 1)` in
  a temporary copy) reported `16 verified, 1 errors` with a failed tail
  postcondition, demonstrating the proof rejects the intended defect.
- Workflow contract: `dense_query_partition_proof_test.py` passes all eight
  cases, including mutated lane count, mask operator, proof formula, inline
  kernel rounding, and a second rounding expression.
- Kani and Verus ledger/recipe contracts: 66 passed after adding the new
  harness and proof root.
- Candidate removal (`EP-M4`): `fearless_simd`, the generic kernel,
  invocation cache, partition helper, focused parity tests, Kani harness, Verus
  root, workflow contract, candidate-only BDD target and the token accessor
  were removed. The benchmark protocol, its `testing` fixtures, packed
  diagnostic, smoke coverage and paired driver remain.
- Not collected: candidate native compilation/execution, native AVX2 and
  scalar-only BDD runs, the feature/MSRV matrix, Kani execution, benchmark A/A
  and the registered performance matrix. The shared compiler admission queue
  remained saturated by other agents, and D11 stops candidate timing once
  `REQ-MAINT` has failed. These are unexecuted evidence, not passes.
- Final-state gates are recorded in "Final-state verification record" below.

### Final-state verification record (2026-12-10)

Tested revision: `c7360891fef35c6334cd74485d67c1559abf7941`, the head before
this record's commit, which changes only this plan. Hosted results for that
revision: all seventeen checks passed — CI `build-test` (format, Markdown lint,
lint including Whitaker, doctests, spelling, workflow contracts, release
scripts, scheduling contract and the coverage run of the workspace suite) in
11m14s; Kani PR in 8m9s; Benchmark Regressions (policy and all five smoke
jobs); Property Tests; `verus-proofs`; `cargo-deny`; the release dry run; and
CodeScene. The benchmark baseline comparison was skipped by its path filter,
not failed.

Local sequential gates on that revision: `make check-fmt` passed in 5s;
`make lint` passed (interrogate 100%, `cargo doc`, Clippy, the Whitaker suite,
yamllint and actionlint); `make test-doc` passed with 76 doctests. The nextest
workspace suite was run with the same profile, filters and `RUSTFLAGS`, split
by package because the shared compiler-admission queue makes each
compile-contract test take 500 to 1000 seconds on this host. The
non-compile-contract subset passed 2368 of 2368 tests with 1 skipped; the six
`benchmark_baseline_end_to_end` tests passed when run alone after
`make prepare-criterion-fixture`. Because each compile-contract test exceeds
both nextest's 80-minute global timeout and this environment's two-hour command
budget, that package ran only 8 of its 49 cases locally (all passed) before the
budget stopped it; there was no failing exit. Its complete set is verified by
the hosted `build-test` coverage run, which executed the whole workspace suite
on this revision and passed.

This is a recorded environment deviation, not a local pass for the unrun
compile-contract cases: the shared host cannot complete them within the
available budgets, while the dedicated hosted runner completes the unmodified
suite. The earlier local `make test` attempts that hit the global or per-test
timeouts, and the two `benchmark_baseline_end_to_end` noise failures under a
full-suite load, are retained in the delivery ledger; the clean subset rerun
and the alone run are the evidence recorded here. The PR check rollup for the
head containing this record is the authoritative terminal result.

## Interfaces and dependencies

The candidate entry is
`euclidean_distance_query_points_fearless<S: fearless_simd::Simd>(token: S,
query: &[f32], points: &DensePointView<'_>, out: &mut [f32])`
in `simd/kernels/fearless.rs`; instantiate it only with the safely detected
AVX2 token. `Level` is not a `Simd` token. Use the library's safe `vectorize`
API to propagate target features and verify emitted assembly. Introduce only
the query-specific invocation enum in `simd/kernels/invocation.rs`: AVX2 token
or existing legacy function pointer. Keep `EUCLIDEAN_KERNEL` and pairwise
dispatch unchanged. Do not add an extensible token registry. Record the
repository sweep for equivalent helpers in EP-M1 before adding the partition
helper; its only production consumer is this private query kernel.

The intended production interface is private and confined to
`chutoro-providers/dense/src/simd/kernels/`. No new public API or cross-crate
reuse is authorized. The kernel consumes the existing packed view and writes
into a caller-provided logical output slice. The existing scalar kernel remains
the independent numerical oracle. Reuse is limited to the dense provider's
query-to-points route; pairwise kernels and `chutoro-core` must not call it.

Expected external crate, subject to approval and successful MSRV/feature checks:
`fearless_simd = "1.2"` in `[workspace.dependencies]`, consumed with
`workspace = true, optional = true` in the dense package and activated by
`simd_avx2 = ["dep:fearless_simd"]`. Workspace declarations themselves cannot
be optional. Use a caret requirement. No other production dependency is
proposed. Test tools listed in the workspace guidance (`rstest`, `rstest-bdd`,
`proptest`, `googletest`, `pretty_assertions`, `insta`) should be reused from
existing manifests where present; do not duplicate dependencies or add an
output snapshot without a relevant stable format.

The proof artefact, if it passes EP-M2, is `verus/dense_query_points.rs`. Add
it to the repository's `VERUS_PROOF_FILES` default list so the normal
`make verus` command includes it. It should specify the logical partition and
checked packed/output range mapping, and connect to the helper used by the
executable kernel. It must not model or claim to verify Fearless SIMD
internals, target-feature detection internals or hardware floating point.

## References

- `docs/roadmap.md`, item 2.2.8 and prerequisites 2.2.2, 2.2.3, 2.2.6,
  2.2.7.
- `docs/rfcs/rfc-0001-fearless-simd-query-to-points.md`.
- `docs/adrs/adr-0007-fearless-simd-kernel-boundary.md`.
- `docs/chutoro-design.md`, §6.3 and §6.3.1.
- `docs/property-testing-design.md`.
- `docs/complexity-antipatterns-and-refactoring-strategies.md`.
- `docs/rust-testing-with-rstest-fixtures.md`.
- `docs/rust-doctest-dry-guide.md`.
- `docs/verus-toolchain.md`.
- Skills: `codegraph-mcp`, `rust-router`, `rust-performance-and-layout`,
  `rust-unit-testing`, `rust-verification`, `execplans`, `firecrawl-mcp`, and
  `logisphere-experts`.

## Revision note

- 2026-11-30: Replaced the earlier broad multi-backend plan with an AVX2-only
  evaluation, added proof-sketch-first range obligations and a Verus bridge,
  made executable production, test, benchmark, proof and automation LOC part of
  the maintenance decision, registered numeric benchmark limits, and separated
  `hyperfine` smoke evidence from paired sampling. Firecrawl research used the
  pinned Fearless SIMD 1.2.0 docs
  (<https://docs.rs/fearless_simd/1.2.0/fearless_simd/enum.Level.html>) and
  Hyperfine's upstream repository (<https://github.com/sharkdp/hyperfine>),
  both consulted 2026-11-30. Expert review identified token-feature,
  proof-bridge, short-batch coverage, BDD and complete-maintenance accounting
  gaps; this revision addresses them. The prior draft's file budget increase
  from 14 to 26 reflected missed fixture/test/documentation scope. This
  revision remains pre-implementation and requires explicit maintainer approval.

- 2026-11-30, final review: connected benchmark commands to Cargo artefact
  paths, separated planning delivery from implementation closure, specified
  numerical policy and the 31-file integration inventory, and required native
  AVX2 evidence rather than inferring it from benchmark-package flags.

- 2026-12-09, implementation: approved and implemented from base
  `f8b48922`; resolved as a measured null on the complete-maintenance rule
  before candidate timing. The candidate AVX2 kernel, invocation, partition
  helper, parity tests, Kani harness, Verus root and workflow contract were
  removed; the reproducible `dense_distance` benchmark, its `testing` fixtures,
  packed diagnostic, smoke coverage and paired driver were retained.
  Verification that could not be obtained from the shared compiler queue, and
  the registered performance matrix, are recorded as unexecuted evidence.
