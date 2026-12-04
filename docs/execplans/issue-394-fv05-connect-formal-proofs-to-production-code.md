# FV05: Connect formal proofs to production code

This ExecPlan is a living document. The sections `Constraints`, `Tolerances`,
`Risks`, `Progress`, `Surprises & discoveries`, `Decision log`, and
`Outcomes & retrospective` must be kept up to date as work proceeds.

Status: IN PROGRESS

## Purpose / big picture

Three green proofs currently have a weak connection to the code they appear to
verify. The HNSW entry-point harness updates a standalone `EntryPoint` through
a Kani-only copy of the promotion predicate, so production
`Graph::promote_entry`, the executor's predicate, and its state writes can
regress while the proof stays green. The Verus edge and session proofs define
specification types and operations that no check relates to the Rust
comparators, canonicalization, or core-distance selector they describe. The MST
`cfg(kani)` substitution has substantial equivalence tests, but the tests cover
four assigned weight schemes and two encodings rather than the full bounded
model domain that the developers' guide claims.

After this change a reader can observe the following. A mutation that makes
`Graph::promote_entry` a no-op, writes the wrong node or level, or weakens the
strict predicate makes a Kani harness fail with a specific assertion. Removing
the executor's promotion call is caught by the ordinary executor twin instead,
because the retained Kani bridge bypasses `apply` and `commit`. The Verus
models keep their abstract proofs, and bounded Kani harnesses now exercise the
actual Rust comparators, canonicalization, and core-distance selector by bit
pattern. The MST sweep states its finite classes exactly, adds exhaustive
orientation, ordering, permutation, duplicate-placement, and invalid-input
sweeps, and the developers' guide no longer promises more than the sweep
establishes. A contract-checked proof ledger records, for every proof and
model, the production symbol, the model symbol, the representation relation,
the assumptions, the actual domain, the execution tier, and the evidence class.

## Conformance basis

- Issue [#394](https://github.com/leynos/chutoro/issues/394), "FV05: Connect
  formal proofs to production code", open. The issue text is the authority; no
  Terms of Reference or technical-design revision governs this repository.
- The pinned evidence baseline is
  `56d6909c7019ac7caa6d485d11ebf5708b47528e`; this branch starts from a later
  `main` and re-checks each cited site rather than assuming line numbers.
- [ADR-0002](../adrs/adr-0002-adoption-of-kani-formal-verification.md),
  amended 2026-11-19 for the concurrency boundary and 2026-11-21 for the
  base-layer healing proof.
- [Developers' guide, "Kani CI policy"](../developers-guide.md#kani-ci-policy).
- [Developers' guide, "Verus proofs"](../developers-guide.md#verus-proofs).
- Related issue [#215](https://github.com/leynos/chutoro/issues/215), the
  model-drift warning that motivates the ledger.

## Constraints

- Keep the Verus proofs abstract. Do not claim refinement between a Verus spec
  type and the Rust implementation; connect them with bounded production-side
  Kani checks and label that evidence class explicitly.
- Preserve the FV01 floating-point signed-zero semantics. Do not change
  `PartialEq` for `CandidateEdge`, `MstEdge`, or `Neighbour` to make a proof
  easier.
- Keep the MST model independent of the production implementation. The
  equivalence sweep must not be able to agree with itself by sharing the
  selection core.
- Preserve the existing 600-case MST sweep, the duplicate and error fixtures,
  and the out-of-domain divergence fixtures.
- Do not sort vectors under Kani. Bounded harnesses use fixed arrays or scalar
  comparisons.
- Do not claim scheduling, locking, planner, trim-scoring, or larger-graph
  coverage. Production MST calls `try_union` sequentially; Kani does not model
  concurrent union-find, and no parallel union schedule is claimed.
- Every module starts with `//!` documentation. Public items carry Rustdoc.
- No file exceeds 400 lines. Lint findings are fixed in code; suppressions are
  tightly scoped with a reason.
- Markdown prose is wrapped at 80 columns, code at 120 columns, in
  en-GB-oxendict spelling. Generated `typos.toml` is never edited by hand.
- Cargo versions use caret requirements. Do not add a dependency unless the
  plan records why.
- Run repository gates sequentially through the `scrutineer` subagent; do not
  run full gates from this conversation or from another subagent.

## Tolerances (exception triggers)

- If a direct Kani harness over the real `InsertionExecutor::apply` path cannot
  complete within 30 minutes with at most 8 GiB resident memory, substitute the
  narrowest production bridge that preserves the state write and record the
  substitution, its measured cost, and the lost coverage in the ledger.
- If a Kani harness over `apply`/`commit` needs `cfg(kani)` collection
  substitutes, keep the substitute behind a private alias, prove the substitute
  with ordinary tests, and record it as a representation assumption. More than
  two substitute types requires a decision-log entry.
- If the MST finite-class sweep exceeds five minutes of ordinary test time,
  split it into per-class `rstest` cases and record the measured split. Do not
  reduce the enumerated classes to meet the budget.
- If a workflow-contract test would require modifying more than three existing
  shared helpers, reuse the existing `kani_harness_reading` machinery and add
  only a new test module; stop and record if that is not possible.
- If `make kani-full` cannot complete locally because of host admission or
  toolchain limits, record the exact command, elapsed time, and failure, and
  run the targeted harnesses instead. Full-tier status is recorded as measured
  or unmeasured, never assumed.

## Risks

- The full executor path uses `HashMap`/`HashSet` during staging and builds a
  large formula. Mitigation: it was measured, found to exceed the budget, and
  replaced by the narrow production bridge; the ordinary twins keep the full
  path. The retained harnesses need no collection substitute.
- The commit path runs the debug-assertion reciprocity audit. Kani treats
  debug assertions as obligations, so the audit can add solver cost or an
  unsatisfiable branch. Mitigation: record whether the audit is compiled in the
  Kani profile and, if it blocks the proof, keep the audit and narrow the
  fixture rather than disabling the assertion.
- A shared promotion predicate can still be called incorrectly. Mitigation:
  prove caller behaviour, not the predicate alone; the harness asserts the
  whole entry value after the real call.
- The MST class sweep can explode combinatorially if dimensions are
  multiplied. Mitigation: sweep each dimension separately, as the issue
  requires, and never take the Cartesian product.
- Documentation can drift from the harness inventory. Mitigation: the new
  workflow contract requires every `#[kani::proof]` and every default Verus
  root to appear in the ledger and the recorded tier to match `make kani`.
- Local Kani runs are long and share compiler admission. Mitigation: run
  targeted harnesses with `--harness --exact`; record timings; do not
  parallelize gates.

## Context and orientation

The HNSW graph lives in `chutoro-core/src/hnsw/graph/core.rs`. `insert_first`
attaches node 0 and unconditionally writes the entry through `promote_entry_to`.
`promote_entry` promotes only when the incoming level is strictly greater than
the current entry level. The insertion executor in
`chutoro-core/src/hnsw/insert/executor/mod.rs` computes the same strict
predicate during `apply`, stores it in `PreparedInsertion::promote_entry`, and
calls `promote_entry` during `commit`. A Kani-only copy of the predicate lives
in `chutoro-core/src/hnsw/graph/kani.rs` and is used by
`chutoro-core/src/hnsw/kani_proofs/invariants.rs`, which models promotion over
a standalone `EntryPoint` rather than the graph.

The Verus roots are `verus/edge_harvest_proofs.rs` and
`verus/session_core_distance.rs`. They define `CandidateEdgeSpec` with an
integer `Distance` and a sequence-first `edge_leq`, and a `core_distance` spec
function over `Seq<int>`. The Rust counterparts are `CandidateEdge::cmp`,
`CandidateEdge::canonicalize`, `EdgeHarvest::from_unsorted`, and
`core_distance_from_neighbours`.

The MST implementation is `chutoro-core/src/mst/mod.rs`. Under `cfg(kani)`,
`parallel_kruskal_from_edges` delegates to the sequential fixed-array model in
`chutoro-core/src/mst/kani_model.rs`. The equivalence tests are in
`chutoro-core/src/mst/tests/kani_model_equivalence.rs`.

Harness registration has three parts: the declaration under
`chutoro-core/src/hnsw/kani_proofs/` or an inline `cfg(kani)` module, the
inventory entry in `tools/kani/harnesses.toml`, and, for fast-tier proofs, the
selector in `tools/kani/kani.mk`'s `kani:` recipe. Workflow contracts under
`tests/workflow_contracts/` enforce that the manifest, the declarations, and
the Makefile agree. The proof ledger will be a documentation artefact and does
not replace the manifest.

## Milestones

### Milestone 1: Production-connected entry transitions

Assigned requirements: the first two closure bullets in issue #394 (exercise
the actual entry state transition; share pure production helpers where
possible).

End state: one pure `pub(crate)` strict promotion predicate lives beside
`Graph::promote_entry`, the executor exposes `prepares_entry_promotion` and
`apply_prepared_promotion`, both production call sites use them, and the
Kani-only copy is deleted. New Kani harnesses call real `insert_first` and
`attach_node`, then the extracted promotion methods, on concrete two-node
graphs; they assert the prepared flag, the whole entry value, and both node
level counts, and include `kani::cover!` witnesses. Ordinary `rstest` twins
drive the full `apply`/`commit` path and assert the same outcomes, and the
existing entry-point test asserts the exact entry node and tie retention.

Acceptance evidence: mutation runs in the scratch tree show each of the six
listed mutations fails its intended assertion; every cover is `SATISFIED`; the
new ordinary tests fail before the production helper is wired and pass after.

Recovery path: revert the milestone commit; the old Kani-only copy remains
reachable from the previous commit and no persistent format changes.

### Milestone 2: Verus models connected by bounded production checks

Assigned requirements: the third closure bullet and the Verus part of the
master summary.

End state: the sequence-first closure in `EdgeHarvest::from_unsorted` is a named
`pub(crate)` pure helper with unchanged behaviour. New Kani harnesses exercise
`CandidateEdge::cmp`, `CandidateEdge::canonicalize`, and the harvest helper
over symbolic endpoints, sequences, and arbitrary `f32` distances, comparing
exact bits. A `cfg(kani)` module in `core_distance.rs` checks the specified
element, the last-element fallback, and the empty-slice `+0.0` result by bit
pattern for lengths `0..=4` and an arbitrary `NonZeroUsize`. Ordinary tests add
sequence-versus-distance priority, full ordered extraction, and signed-zero/NaN
ordering fixtures. The Verus proofs remain abstract and are described as such.

Acceptance evidence: every harness completes, each has a reachable cover, and
the ordinary fixtures pass. A comparator mutation (swapping source and target
tie-break order, or substituting `partial_cmp` for `total_cmp`) fails a check.

Recovery path: delete the new proof modules and revert the helper extraction;
the production behaviour is unchanged throughout.

### Milestone 3: Accurate, extended MST equivalence domain

Assigned requirements: the fourth closure bullet and the MST part of the master
summary.

End state: a new test module
`chutoro-core/src/mst/tests/kani_model_equivalence_classes/mod.rs` compares
model and production bitwise over weak orderings of up to six edges, two rank
mappings, orientation masks, sequence permutations, and input permutations. It
covers every subset of the complete graph on one to four nodes, all 64
orientation masks on the full four-node graph for three weight classes, all 720
sequence permutations and all 720 input permutations for two classes, duplicate
placement variants, and invalid-input positions. It compares selected tuples
and component counts without `MstEdge::PartialEq`, and checks a sequential
oracle where signed zero is absent.

Acceptance evidence: the enumerated counts are asserted inside each generator
(the issue names 9,366 assignments for four nodes under each mapping), the
existing 600-case sweep and fixtures still pass, and `make test` is green.

Recovery path: the module is additive; reverting it restores the previous sweep
with no production change.

### Milestone 4: Contract-checked proof ledger and corrected policy

Assigned requirements: the fifth closure bullet, the developers' guide
correction, and the ledger-maintenance rule.

End state: `docs/formal-verification-ledger.md` lists every Kani harness, both
Verus roots, and the MST model, each with production symbol, model symbol,
representation relation, assumptions, `cfg(kani)` substitutions, actual domain
and unwind bound, tier or CI route, connection check, and evidence class. The
developers' guide's "full bounded input domain" sentence is replaced by the
explicit finite-class requirement and the actual MST domain. The HNSW
entry-point and Verus correspondence sections link to the ledger and
distinguish tested correspondence from a refinement theorem. ADR-0002 records
the Phase 1 decision. A workflow-contract test requires every `#[kani::proof]`
and every default Verus root to appear in the ledger and each recorded tier to
match the make target; it states that it protects wiring and documentation only.

Acceptance evidence: `make test-workflow-contracts` passes; deleting a harness
from the ledger, or changing a tier, fails the contract; the developers' guide
no longer claims proof over the full model domain.

Recovery path: revert the documentation commit and the contract test together;
the harness inventory remains authoritative.

## Verification plan

The obligations and their methods are:

1. Entry promotion is applied exactly when the incoming level is strictly
   greater than the current entry level, and `insert_first` writes the entry
   unconditionally. Method: shared pure predicate, extracted production
   `prepares_entry_promotion` and `apply_prepared_promotion` methods, concrete
   Kani harnesses over real `insert_first` and `attach_node`, and ordinary
   `rstest` twins over the full `apply`/`commit` path. Evidence: whole-entry
   equality, prepared flags, node level counts, and the mutation runs.
   Non-vacuity: promotion, level-1 tie, level-0 tie, and lower-level cases each
   have a cover and an ordinary twin. Assumption: the Kani harnesses prove the
   predicate and state write, while the ordinary twins cover the `apply` and
   `commit` call sites; the ledger records that split.
2. `CandidateEdge::cmp` orders by distance `total_cmp`, then source, target, and
   sequence; equality holds exactly when all four fields match bitwise. Method:
   bounded Kani over arbitrary `f32` and symbolic `usize`/`u64`. Evidence:
   bitwise equality assertion in both directions and an ordering mutation check.
3. `EdgeHarvest::from_unsorted` orders primarily by sequence, then by
   `CandidateEdge::cmp`. Method: named pure helper plus Kani over symbolic
   pairs, and an ordinary complete ordered fixture. Evidence: exact sequence
   and bitwise ordering.
4. `core_distance_from_neighbours` selects element `m - 1` when available,
   otherwise the last element, otherwise `+0.0`. Method: bounded Kani over
   lengths `0..=4` and an arbitrary `NonZeroUsize`, plus ordinary tests.
   Evidence: bitwise comparison of the returned `f32`. Assumption: the input
   slice is ascending, as documented; the selector does not validate or sort.
5. The MST model and production agree bitwise over the enumerated finite
   classes, including duplicate placement and error selection. Method:
   exhaustive class enumeration in ordinary tests with a production
   implementation and an independent oracle. Evidence: asserted case counts,
   bitwise tuple comparison, and component counts. Non-vacuity: each dimension
   has at least one class that changes the selected forest; the oracle checks
   only classes without signed zero, and signed-zero classes are checked for
   mutual agreement and retained bits.
6. The ledger and the harness inventory stay synchronized. Method: workflow
   contract over source declarations, the Makefile, and the ledger. Evidence: a
   missing ledger entry or a tier mismatch fails. This obligation protects
   wiring and documentation only, not semantic correspondence.

The non-trivial axioms are: the Rust `f32::total_cmp` ordering is the intended
ordering; Verus `int` is not `f32`, so no bit-level transfer is claimed; the
MST model's four-node/six-edge bounds define its domain; and Kani's treatment
of concurrency primitives as sequential means no parallel union schedule is
claimed.

## Progress

- [x] Milestone 1: production-connected entry transitions. Ordinary twins and
  the existing entry-point test pass. The direct full-path harness exceeded the
  measured budget, so the five full-tier harnesses now drive real
  `insert_first` and `attach_node` plus the extracted production promotion
  methods; the ordinary twins keep the full `apply`/`commit` call sites.
- [x] Milestone 2: Verus models connected by bounded production checks. The
  comparator fixtures, the shared `harvest_order` helper, the edge-harvest
  harnesses, and the core-distance harness are in place; ordinary tests pass.
- [x] Milestone 3: accurate, extended MST equivalence domain. The class sweeps
  pass in 2.8 seconds; the 9,366 four-node assignments per mapping, 64
  orientation masks, 720 sequence and input permutations, 540 duplicate
  placements, and 84 invalid-edge positions are asserted.
- [x] Milestone 4: contract-checked proof ledger and corrected policy. The
  ledger, the workflow contract, the developers' guide correction, and ADR-0002
  are in place; `make test-workflow-contracts` passes.
- [x] Kani measurement for the entry-transition harnesses. All five verify in
  4.6 to 5.5 seconds with their covers satisfied. The four new fast-tier proofs
  verify in 0.45 to 3.83 seconds. A local `make kani` reached 8 of 11 fast
  harnesses before the 30-minute host timeout; the three unfinished proofs are
  pre-existing MST and dense-SIMD harnesses.
- [x] Mutation evidence: all six scratch mutations were detected and
  reverted. The commit-call removal failed the ordinary twin. The retained Kani
  bridge bypasses `apply` and `commit`, so that mutation is assigned to the
  twin rather than Kani. The state-write mutations, the skipped first-node
  write, and the non-strict predicate failed their Kani harnesses.
- [x] Full repository gates: `make check-fmt`, `make lint` (including
  Whitaker, yamllint, and actionlint), and `make markdownlint` pass.
  `make test-workflow-contracts` passes with 1473 passed and 2 skipped. The
  direct nextest gate ran 1884 of 1884 tests with 0 failures (1 skipped), and
  all doctests passed. `make test` itself was interrupted twice by the local
  runner's per-command limit during `prepare-nested-builds`; the direct nextest
  and doctest commands are the same gate commands with the already warmed
  nested builds.
- [x] The CodeScene critical findings were fixed by extracting helpers in
  `sweeps.rs` and `generators.rs`; the 14 equivalence-class tests still pass.
- [x] Draft PR [#498](https://github.com/leynos/chutoro/pull/498) created.
- [ ] CodeRabbit review and equilibrium merge.

## Surprises & discoveries

- The branch baseline contains later work than the issue's pinned evidence
  commit, including the FV07 harness inventory and checker. The plan therefore
  registers new harnesses in `tools/kani/harnesses.toml` and the `kani:` recipe
  as well as declaring them.
- The direct full-path entry-transition harness exceeded the practical budget.
  At unwind 16 it passed 8 GiB after 25 minutes. At unwind 8, with the
  debug-only reciprocity audit removed from the Kani path, kissat did not
  conclude within 21 minutes at 2.27 GiB; a cadical retry was stopped during
  formula construction. The plan's tolerance permits the narrowest production
  bridge that preserves the state write. The bridge calls real `insert_first`
  and `attach_node` plus `InsertionExecutor::prepares_entry_promotion` and
  `InsertionExecutor::apply_prepared_promotion`, which `apply` and `commit`
  call. The ordinary twins cover the two call sites that the bridge does not
  enter, and the ledger records the lost Kani coverage.
- The 400-line code-file limit forced the new edge-harvest fixtures into
  `hnsw/tests/edge_harvest/comparator.rs` rather than extending `coverage.rs`,
  which was already 376 lines.

## Decision log

- Decision: the proof ledger is a Markdown document checked by a workflow
  contract, not a generated file. Rationale: the representation relation and
  assumptions need prose, while the contract only needs to bind names and tiers.
- Decision: ordinary tests remain the place for exhaustive MST class sweeps.
  Kani is not asked to enumerate the classes, because the model is already a
  bounded representation and the sweep is cheaper and more legible in tests.
- Decision: no Verus refinement theorem is attempted. The models stay
  abstract; bounded Kani harnesses over the real Rust helpers are the
  connection check.
- Decision: the entry-transition harnesses use a narrow production bridge
  rather than the full `apply`/`commit` path. `InsertionExecutor` exposes
  `prepares_entry_promotion` and `apply_prepared_promotion`; the harness calls
  both after real `insert_first` and `attach_node`, and the ordinary twins
  cover the two executor call sites. Rationale: the full path exceeded the
  measured budget in both solvers. The state write and predicate are still
  Kani-proved; only the call-site integration is tested rather than proved, and
  the ledger records that difference.
- Decision: the new edge-harvest fixtures live in a sibling module because
  `coverage.rs` was already within 24 lines of the 400-line limit.
- Decision: the proof-focused script contract lives in
  `tests/workflow_contracts/` and reuses `discover`, `_entries`, and
  `selections` rather than adding a second Rust or Makefile reader.

## Outcomes & retrospective

The entry-promotion rule now has one production implementation, and the Kani
harnesses exercise real graph initialization and attachment plus the production
promotion methods. The Verus models are still abstract, but bounded harnesses
exercise the shipped comparator, canonicalization, harvest helper, and
core-distance selector by bit pattern, and the ledger labels that
correspondence as tested rather than proved. The MST equivalence sweep now
states and enumerates its finite classes instead of claiming the model's whole
domain.

The main lesson is about proof cost measurement. The direct `apply` + `commit`
harness looked like the strongest connection, but it generated a multi-gigabyte
formula and did not conclude in either solver. Extracting the production state
write and predicate into small helpers kept the Kani obligation tractable,
while ordinary twins preserved the call-site integration. The ledger records
that split so a later reader cannot mistake it for a full commit-path proof.

A second lesson is that module-size and cognitive-complexity gates act on the
test code too: the MST sweep helpers needed extraction, and two HNSW source
files crossed the 400-line limit. Splitting `graph/entry.rs` and
`hnsw/edge_harvest.rs` kept the public re-exports unchanged.

The draft PR is #498. The full nextest suite passed 1884 of 1884 tests with one
skip, and all doctests passed. CodeRabbit review and the equilibrium merge are
the remaining steps.

## Revision note

Initial draft created from the issue's coding plan. No revisions yet.
