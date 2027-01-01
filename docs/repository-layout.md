# Repository layout

This document explains the repository tree for Chutoro contributors. Use it
alongside the user's guide, developer's guide, and design document when
deciding where a change belongs. The tree below is intentionally compact and
omits generated artefacts such as `target/`.

```plaintext
.
├── .cargo/
├── .codescene/
├── .config/
├── .github/
├── chutoro/
├── chutoro-benches/
├── chutoro-compile-contracts/
├── chutoro-cli/
├── chutoro-core/
├── chutoro-providers/
├── chutoro-test-support/
├── docs/
├── scripts/
├── tools/
├── verus/
├── AGENTS.md
├── Cargo.lock
├── Cargo.toml
├── Makefile
├── README.md
└── rust-toolchain.toml
```

_Figure 1: Compact repository tree for contributor orientation._

## Top-level files

| Path                  | Responsibility                                                                                 |
| --------------------- | ---------------------------------------------------------------------------------------------- |
| `AGENTS.md`           | Normative repository instructions for automation agents and maintainers using those workflows. |
| `Cargo.toml`          | Workspace manifest and shared Cargo configuration for the Rust crates.                         |
| `Cargo.lock`          | Locked dependency graph for reproducible workspace builds.                                     |
| `deny.toml`           | Supply-chain policy for advisories, licences, and duplicate crates.                            |
| `Makefile`            | Canonical command entrypoint for build, format, lint, test, proof, and documentation gates.    |
| `README.md`           | Project overview and public entrypoint.                                                        |
| `rust-toolchain.toml` | Rust toolchain selection for the workspace.                                                    |

_Table 1: Top-level file responsibilities._

## Source crates

| Path                         | Responsibility                                                        |
| ---------------------------- | --------------------------------------------------------------------- |
| `chutoro-bench-datasets/`    | Benchmark dataset recipe contracts, ports, and staging adapters.      |
| `chutoro/`                   | Published facade that re-exports the core and provider crates.        |
| `chutoro-core/`              | Core library implementation and its crate-local tests.                |
| `chutoro-compile-contracts/` | Compile-contract tests and trybuild/Cargo fixtures.                   |
| `chutoro-cli/`               | Command-line application crate and user-facing command orchestration. |
| `chutoro-providers/`         | Provider implementations grouped by provider family.                  |
| `chutoro-benches/`           | Benchmark crate, benchmark harnesses, and benchmark support code.     |
| `chutoro-test-support/`      | Shared test utilities, CI gate binaries, and baseline comparison.     |

_Table 2: Workspace crate responsibilities._

`chutoro-test-support` holds more than shared fixtures. It carries the CI gate
binaries (`benchmark_regression_gate`, `kani_nightly_gate`, and
`benchmark_baseline`), the modules behind them under `src/ci/`, and the
isolated Criterion fixture crate in
`tests/fixtures/criterion_baseline_fixture/`. That fixture has its own
`[workspace]` and lockfile so the benchmark baseline end-to-end test can build
it offline against the pinned Criterion 0.5.1 without joining the main
workspace's feature and lint unification.

## Documentation and planning

| Path                                | Responsibility                                              |
| ----------------------------------- | ----------------------------------------------------------- |
| `docs/contents.md`                  | Canonical index for repository documentation.               |
| `docs/documentation-style-guide.md` | Documentation style, document-type, and formatting rules.   |
| `docs/chutoro-design.md`            | Primary system design reference.                            |
| `docs/developers-guide.md`          | Maintainer workflows and development guidance.              |
| `docs/users-guide.md`               | User-facing operation and integration guidance.             |
| `docs/roadmap.md`                   | Roadmap phases, steps, tasks, and acceptance criteria.      |
| `docs/execplans/`                   | Living execution plans for substantial implementation work. |

_Table 3: Documentation and planning responsibilities._

## Tooling and verification

| Path                   | Responsibility                                                             |
| ---------------------- | -------------------------------------------------------------------------- |
| `.cargo/`              | Workspace-local Cargo configuration.                                       |
| `.config/nextest.toml` | `cargo-nextest` profiles and test-runner configuration.                    |
| `.github/`             | GitHub workflows, Dependabot configuration, and repository automation.     |
| `.codescene/`          | CodeScene code health rule configuration.                                  |
| `scripts/`             | Maintainer scripts for proof tooling, telemetry, releases, and operations. |
| `tools/cargo-deny/`    | `cargo-deny` version and checksum pins for the supply-chain installer.     |
| `tools/ci-telemetry/`  | Paid-lane inventory for the runner-placement telemetry pipeline.           |
| `tools/dev-fast/`      | Pinned nightly and explicit Cargo fragment for debug Make targets.         |
| `tools/mold/`          | Linux `mold` version and checksum pins for the installer.                  |
| `tools/`               | Other tool-specific support files that do not belong to a Rust crate.      |
| `verus/`               | Verus proof sources for formally verified properties.                      |

_Table 4: Tooling and verification path responsibilities._

## Generated artefacts

Cargo build output belongs under `target/` and must not be committed. Temporary
command logs should be written under `/tmp` using a branch-specific filename,
as described in `AGENTS.md`, rather than being added to the repository.

Generated tooling directories must not be edited by hand:

- `target/` is generated Cargo build output.
- `.verus/` is generated Verus/tooling output.
- `.memdb/` is generated local code-graph state.

## Test locations

- Unit tests usually live next to the code under each crate's `src/` tree.
- Behavioural and integration tests live under crate-local `tests/`
  directories, such as `chutoro-core/tests/`.
- Feature files for BDD tests live under `tests/features/` in the crate that
  owns the behaviour.
- Compile-contract tests use dedicated integration-test binaries in
  `chutoro-compile-contracts/`. Trybuild fixtures live under `tests/trybuild/`,
  and isolated Cargo fixture manifests live under `tests/fixtures/` within that
  package.
- The same package holds the user-facing documentation contracts. Its
  `src/lib.rs` runs every Rust example in `README.md`, `docs/users-guide.md`,
  and `docs/v0-1-0-migration-guide.md` as a doctest, and
  `tests/documentation_examples_tests.rs` checks every other fenced example.

## CI telemetry

The runner-placement series is layered so the schema and join stay pure and the
filesystem and lane environment stay at the edges. See "Runner-placement
telemetry" in `docs/developers-guide.md` and ADR 0016.

Table: Paths that own one layer of the telemetry pipeline.

| Path                                                  | Responsibility                                                                                                             |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `tools/ci-telemetry/lanes.toml`                       | The four paid job definitions and the cache and disk evidence they promise                                                 |
| `chutoro-test-support/src/ci/ci_telemetry/`           | Pure schema, inventory, record, REST, sccache, join, health, and series modules                                            |
| `chutoro-test-support/src/bin/ci_telemetry/`          | Adapter for `normalize`, `health`, `health-write`, `missing`, and `series`, with `path`, `presentation`, and `clock` units |
| `chutoro-test-support/tests/ci_telemetry_cli.rs`      | Fixture-driven end-to-end tests for the collector binary                                                                   |
| `chutoro-test-support/tests/ci_telemetry_property.rs` | Arbitrary-artefact property tests over the hostile-input boundary                                                          |
| `scripts/ci-telemetry.sh`                             | Lane adapter that writes `record.kv` and the raw sccache payload under `$RUNNER_TEMP`                                      |
| `scripts/ci-telemetry-select-runs.sh`                 | Default-branch source selection: one attempt per source run or a bounded reconciliation window                             |
| `scripts/ci-telemetry-collect.sh`                     | Bounded artefact download, extraction, normalization, and missing-lane reporting per attempt                               |
| `scripts/ci-telemetry-publish.sh`                     | Idempotent per-attempt publication, lane merge, health recomputation, and pruning                                          |
| `.github/workflows/ci-telemetry.yml`                  | Thin orchestration file for the default-branch collector                                                                   |
| `tests/workflow_contracts/ci_telemetry_*_test.py`     | Static contracts for the inventory, lane steps, collector shape, and cache-key boundary                                    |

## Core session module

Session code is split by responsibility under `chutoro-core/src/session/`:

- `mod.rs` owns the `ClusteringSession` struct, lightweight read-only
  accessors, public re-exports, and the high-level Rustdoc contract.
- `config.rs` owns `SessionRefreshPolicy` and `SessionConfig`, the small value
  types carried by each session.
- `session_impl.rs` owns construction, `append`, and the edge-harvesting write
  path. It delegates reusable HNSW-to-core error conversion to `hnsw/error.rs`.
- `hnsw/error.rs` owns `HnswError::into_chutoro_error`, the shared adapter
  boundary for CPU pipeline and session callers. It preserves data-source
  errors and classifies every other HNSW error as a CPU HNSW failure.
- `core_distance.rs` owns the session-specific core-distance helpers and the
  recompute workflow. It delegates pooled search collection to
  `ordered_results`. The pure helpers must not depend on HNSW adapter internals
  beyond the public `Neighbour` value.
- `core_updates.rs` owns the neighbour searches the recompute workflow drives:
  the new points, the existing points their arrival disturbs, and the
  core-distance extraction over each. Both search stages run on the caller's
  Rayon pool. Keeping one stage per helper keeps the driver readable and each
  search independently reviewable.
- `clock.rs` is compiled only with the `metrics` feature and owns the
  monotonic-clock support used for deterministic latency tests.

## Shared core-distance support

Two crate-level modules support both the batch CPU pipeline and the incremental
session:

- `chutoro-core/src/core_distance.rs` owns the shared `m`-th-neighbour
  selection rule, `core_distance_from_neighbours`. The batch pipeline, the
  session helpers, and the benchmark harness all call it, so no call site
  re-implements the fallbacks.
- `chutoro-core/src/ordered_results.rs` owns the order-preserving collector
  used by every CPU-gated core-distance stage. It drains each indexed parallel
  iterator completely, keeps results in index order, and returns the error at
  the lowest failing index. Call sites must not collect directly into
  `Result<Vec<_>, _>`, which would make error identity depend on scheduling.
- `snapshot.rs` owns `ClusteringSnapshot`, the version arithmetic, and the
  private `SnapshotPublisher` that replaces the published value under a
  single-writer cell.
- `snapshot_reader.rs` owns the public `SnapshotReader` handle that readers
  clone into worker threads.
- `snapshot_impl.rs` owns the session's `snapshot` and `snapshot_reader`
  accessors and their threaded example.
- `tests/count_refresh.rs` checks trigger boundaries and parity.
  `tests/count_refresh_model/` checks generated histories and coverage.
- Under `chutoro-core/tests/`, `session_refresh_policy_bdd.rs` binds
  `features/session_refresh_policy.feature` to public session operations.
- `verus/session_refresh_policy.rs` proves the abstract bound on successful
  automatic publications.
