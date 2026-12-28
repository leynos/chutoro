# Documentation contents

This index lists the maintained documentation for Chutoro and the reason to
open each document.

## Start here

- [Documentation contents](contents.md): this index for the documentation set.
- [Repository layout](repository-layout.md): a contributor-oriented map of the
  repository tree and the responsibilities of major paths.
- [User's guide](users-guide.md): user-facing guidance for applying Chutoro.
- [v0.1.0 migration guide](v0-1-0-migration-guide.md): changes for anyone
  upgrading from a pre-release snapshot to the v0.1.0 series.
- [Developer's guide](developers-guide.md): maintainer-facing build, test, and
  contribution guidance.
- [Documentation style guide](documentation-style-guide.md): the writing,
  naming, formatting, and document-type rules for repository documentation.

## Product and system design

- [Chutoro design](chutoro-design.md): the primary architecture and system
  design reference for Chutoro.
- [Property testing design](property-testing-design.md): the property-testing
  strategy and invariant coverage model.
- [Benchmark dataset retrieval](benchmark-dataset-retrieval.md): reference
  guidance for benchmark dataset discovery and retrieval.
- [Verus toolchain](verus-toolchain.md): the Verus proof toolchain setup and
  operating notes.
- [Formal verification ledger](formal-verification-ledger.md): the production
  connection, model, assumptions, domain, tier, and evidence class for every
  Kani harness and default Verus root.

## Maintainer references

- [Releasing the Chutoro crates](releasing-crates.md): packaging, registry
  setup, publication, and recovery.
- [Roadmap](roadmap.md): the active development roadmap and sequenced work
  items.
- [Complexity antipatterns and refactoring strategies](complexity-antipatterns-and-refactoring-strategies.md):
  refactoring guidance for recognizing and correcting maintainability risks.
- [Reliable testing in Rust via dependency injection](reliable-testing-in-rust-via-dependency-injection.md):
  testing guidance for isolating Rust behaviour through dependency injection.
- [Rust doctest DRY guide](rust-doctest-dry-guide.md): guidance for keeping
  Rust documentation tests concise and maintainable.
- [Rust testing with rstest fixtures](rust-testing-with-rstest-fixtures.md):
  guidance for shared test setup using `rstest`.
- [OrthoConfig user's guide](ortho-config-users-guide.md): the imported
  v0.12.0 guide that defines the CLI configuration surface, discovery,
  namespaces, and precedence. Links resolve to the pinned upstream commit
  `00d273c3`.
- [OrthoConfig v0.12.0 migration guide](ortho-config-v0-12-0-migration-guide.md):
  the imported upgrade notes for the release the CLI adopts, pinned to the same
  commit.

## Decision records

- [ADR 001: commit post-processing](adrs/adr-0001-commit-post-processing.md):
  accepted guidance for commit post-processing behaviour.
- [ADR 002: adoption of Kani formal verification](adrs/adr-0002-adoption-of-kani-formal-verification.md):
  accepted guidance for using Kani bounded model checking in this repository.
- [ADR 003: SoA prefetch adapter boundary](adrs/adr-0003-soa-prefetch-adapter-boundary.md):
  accepted guidance for the dense adapter boundary and deferred structural
  optimization levers.
- [ADR 004: benchmark dataset recipe trait](adrs/adr-0004-bench-dataset-recipe-trait.md):
  accepted guidance for typed benchmark dataset preparation and publication.
- [ADR 005: Cranelift as an opt-in development
  route](adrs/adr-0005-cranelift-opt-in-development-route.md): accepted
  guidance for keeping the accelerated backend outside the build standard and
  every merge gate.
- [ADR 006: sequential trim scoring under the insertion
  mutex](adrs/adr-0006-sequential-trim-scoring.md): accepted guidance for
  scoring trim jobs on the thread that holds `insert_mutex` instead of
  dispatching them to the Rayon pool.
- [ADR 0007: Fearless SIMD kernel
  boundary](adrs/adr-0007-fearless-simd-kernel-boundary.md): proposed private
  kernel ownership, authorized dependencies, and separate adoption gates for
  dense consolidation and MST preparation.
- [ADR 008: GloVe source and ZIP scope](adrs/adr-0008-glove-source-and-zip-scope.md):
  accepted guidance for sourcing GloVe from ANN-Benchmarks HDF5 and keeping ZIP
  out of the download and dataset scope.
- [ADR 009: staging-file locks via rustix
  flock](adrs/adr-0009-staging-lock-via-rustix-flock.md): accepted guidance for
  capability-scoped advisory staging locks and their bounded acquisition policy.
- [ADR 010: incremental refresh domain
  boundary](adrs/adr-0010-incremental-refresh-domain-boundary.md): accepted
  guidance for the pure refresh pipeline, raw MST backbone retention, and the
  contiguity guard.
- [ADR 0011: resumable download verification trust
  model](adrs/adr-0011-resumable-download-verification-trust-model.md):
  proposed whole-file re-hash after an interruption, no hash state across
  processes, the durable restart counter, and the rejection of chunk and
  midstate staging digests.
- [ADR 0012: upper-layer isolation
  policy](adrs/adr-0012-upper-layer-isolation.md): accepted guidance for
  base-layer reachability, permitted upper-layer isolation after eviction, and
  the search-quality trade-off.
- [ADR 013: CodeScene coverage gates are not a pull-request
  dependency](adrs/adr-0013-codescene-coverage-gate-boundary.md): accepted
  guidance for keeping coverage publication on the trunk workflow and treating
  hosted coverage gates as owner-managed reporting.
- [ADR 015: layered CLI configuration through
  OrthoConfig](adrs/adr-0015-cli-configuration-layering.md): accepted guidance
  for the application-only dependency, configurable settings, discovery and
  environment namespaces, precedence, and the deliberate exclusions.
- [ADR 0016: durable CI runner-placement
  telemetry](adrs/adr-0016-ci-runner-placement-telemetry.md): accepted guidance
  for bounded lane records, the default-branch collector, and per-attempt
  publication to the `ci-telemetry` branch.
- [ADR 0017: session snapshot
  publication](adrs/adr-0017-session-snapshot-publication.md): accepted
  single-writer `RwLock<Arc<ClusteringSnapshot>>` publication, the refined
  "without blocking" guarantee, and the cases against lock-free reader cells.
- [ADR 0018: pinned nightly toolchain](adrs/adr-0018-pinned-nightly-toolchain.md):
  accepted dated-nightly pin with the parallel frontend and `mold` as defaults,
  and a stable MSRV check of the published crates.
- [ADR 0021: dense SIMD safety boundary](adrs/adr-0021-dense-unsafe-boundary.md):
  accepted exception for audited unsafe operations in the dense provider, with
  seven conditions.
- [ADR 0023: count-triggered session
  refresh](adrs/adr-0023-count-triggered-session-refresh.md): accepted
  once-per-call count trigger in `append`, its failure contract, and how it
  composes with refresh-mode selection.

- [ADR 0019: root selection](adrs/adr-0019-root-selection.md) records the
  accepted policy that the whole dataset is one cluster only on request.

- [ADR 0020: snapshot noise labels](adrs/adr-0020-snapshot-noise-labels.md)
  keeps noise apart from clusters in snapshots.

- [ADR 0022: a chutoro facade crate](adrs/adr-0022-chutoro-facade-crate.md):
  accepted decision to publish a `chutoro` facade over the core and provider
  crates instead of renaming `chutoro-core`.

## Requests for comments

- [RFC 0001: bounded Fearless SIMD query-to-points
  port](rfcs/rfc-0001-fearless-simd-query-to-points.md): requirements,
  compatibility, verification, and the adoption decision for roadmap 2.2.8.

## Planning briefs

- [2.3.2 Fearless SIMD planning-agent
  prompt](planning/2-3-2-fearless-simd-agent-prompt.md): dependency
  authorization and instructions for revising the existing MST execution plan
  against current source and measurement gates.
- [FV07 delivery notes](planning/issue-396-ruleset-change-request.md): draft
  comment for #215 and the draft request to add `kani` to the required-checks
  ruleset, with the verification an administrator should run.
- [ADR 0014: Trusted workspace publishing](
  adrs/adr-0014-trusted-workspace-publishing.md): release automation, registry
  verification, and the published-consumer receipt.

## Execution plans

- [Execution plans](execplans/): implementation plans for roadmap tasks,
  verification work, and other substantial changes.
  - [10-1-1 Chutoro bench datasets and dataset recipe
    trait](execplans/10-1-1-chutoro-bench-datasets-and-dataset-recipe-trait.md):
    open for the benchmark dataset lifecycle, port contracts, and test adapters.
  - [10-1-2 Shared download
    primitives](execplans/10-1-2-shared-download-primitives.md): index for the
    approved plan, delivered as three per-stage ExecPlans.
    - [10-1-2 Stage A: integrity domain and pin
      contract](execplans/10-1-2-stage-a-integrity-domain.md): pinned sources
      and checksum verification, in progress.
    - [10-1-2 Stage B: resumable
      transfer](execplans/10-1-2-stage-b-resumable-transfer.md): streaming and
      resume, not started.
    - [10-1-2 Stage C: archives, documentation, final
      validation](execplans/10-1-2-stage-c-archives.md): archive extraction and
      the milestone close-out, not started.
  - [11-1-1 Make edge harvesting hnsw insertion path public](
    execplans/11-1-1-make-edge-harvesting-hnsw-insertion-path-public.md)
  - [11-1-2 Define session config carrying
    clustering parameters](
    execplans/11-1-2-define-session-config-carrying-clustering-parameters.md)
  - [11-1-3 Clustering session append](
    execplans/11-1-3-clustering-session-append.md)
  - [11-2-1 Implement clustering session
    refresh](execplans/11-2-1-implement-clustering-session-refresh.md):
    implement `ClusteringSession::refresh` and the published label snapshot.
  - [11-2-2 Clustering session
    labels](execplans/11-2-2-clustering-session-labels.md): publish versioned
    `ClusteringSnapshot` values to detached readers without blocking the
    writer.
  - [11-2-3 Count-triggered
    refresh](execplans/11-2-3-count-triggered-refresh-policy.md)
    covers batch boundaries, retries and the publication bound.
  - [2-1-1 Benchmark suite](execplans/2-1-1-benchmark-suite.md)
  - [2-1-2 Extend synthetic source generators](
    execplans/2-1-2-extend-synthetic-source-generators.md)
  - [2-1-3 Track memory footprint](execplans/2-1-3-track-memory-footprint.md)
  - [2-1-4 Expand parameter coverage](
    execplans/2-1-4-expand-parameter-coverage.md)
  - [2-1-5 CLI memory guard](execplans/2-1-5-cli-memory-guard.md)
  - [2-1-6 Clustering quality tracking](
    execplans/2-1-6-clustering-quality-tracking.md)
  - [2-1-7 Establish a CI regression detection
    strategy](execplans/2-1-7-establish-a-ci-regression-detection-strategy.md)
  - [2-2-1 CPU distance kernels using std simd](
    execplans/2-2-1-cpu-distance-kernels-using-std-simd.md)
  - [2-2-2 Dense point view for aligned structure of
    arrays](execplans/2-2-2-dense-point-view-for-aligned-structure-of-arrays.md)
  - [2-2-3 Gate SIMD backends behind features](
    execplans/2-2-3-gate-simd-backends-behind-features.md)
  - [2-2-4 Optional nightly-only std simd backend](
    execplans/2-2-4-optional-nightly-only-std-simd-backend.md)
  - [2-2-5 Portable simd gating mechanics](
    execplans/2-2-5-portable-simd-gating-mechanics.md)
  - [2-2-6 Property-based backend parity suite](
    execplans/2-2-6-property-based-backend-parity-suite.md)
  - [2-2-7 Kani harnesses for tail padding and
    dispatch selection](
    execplans/2-2-7-kani-harnesses-for-tail-padding-and-dispatch-selection.md)
  - [2-2-8 Evaluate a bounded Fearless SIMD port of the dense
    query-to-points kernel](
    execplans/2-2-8-bounded-fearless-port-of-dense-query-to-points-kernel.md):
    AVX2-only parity, proof, maintenance, and complete-batch performance gates
    for evaluating a packed query-kernel replacement.
  - [2-3-1 HNSW neighbour evaluation using packed
    indices](execplans/2-3-1-hnsw-neighbour-evaluation-using-packed-indices.md)
  - [Issue 255 tractable Kani coverage for connectivity
    healing](execplans/issue-255-investigate-tractable-kani-coverage-for-connectivityhealer-base-layer-healing.md):
    investigation and proof of the base-layer healing path.
  - [Issue 265 durable runner-placement
    telemetry](execplans/issue-265-no-durable-telemetry-for-ci-runner-placement-so-every-placement-argument-is-a-manual-log-read.md):
    lane capture, the default-branch collector, per-attempt publication, and
    the series target.
  - [Issue 362 adopt OrthoConfig for the chutoro
    CLI](execplans/issue-362-adopt-ortho-config-v0-10-0-for-the-chutoro-cli.md):
    layered configuration for the existing application with no-configuration
    parity.
  - [Issue 394 connect formal proofs to production
    code](execplans/issue-394-fv05-connect-formal-proofs-to-production-code.md):
    production-connected entry transitions, bounded checks for the Verus
    models, an accurate MST equivalence domain, and a proof ledger.
  - [2-3-2 Vectorize edge-weight transforms and candidate filtering](
    execplans/2-3-2-vectorize-edge-weight-transforms-and-candidate-filtering.md)
  - [Phase 1 bounded Kani harness](execplans/phase-1-bounded-kani-harness.md)
  - [Phase 1 candidate edge harvest property suite](
    execplans/phase-1-candidate-edge-harvest-property-suite.md)
  - [Phase 1 HNSW graph invariant Kani harness](
    execplans/phase-1-hnsw-graph-invariant-kani-harness.md)
  - [Phase 1 HNSW Kani eviction deferred scrub
    scenario](execplans/phase-1-hnsw-kani-eviction-deferred-scrub-scenario.md)
  - [Phase 1 nightly slow CI job](execplans/phase-1-nightly-slow-ci-job.md)
  - [Phase 1 parallel Kruskal property suite](
    execplans/phase-1-parallel-kruskal-property-suite.md)
  - [Phase 1 property test CI integration](
    execplans/phase-1-property-test-ci-integration.md)
  - [Phase 1 validate the harvested output](
    execplans/phase-1-validate-the-harvested-output.md)
  - [Phase 1 verus proofs for edge harvest
    primitives](execplans/phase-1-verus-proofs-for-edge-harvest-primitives.md)
  - [Replace 3 node bidirectionality harness with commit
    path harness](
    execplans/replace-3-node-bidirectionality-harness-with-commit-path-harness.md)
