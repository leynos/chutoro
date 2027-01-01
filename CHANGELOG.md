# Changelog

## [Unreleased]

### Changed

- **Behaviour change.** Sessions with `refresh_every_n` refresh once after
  a batch when enough unpublished points have accumulated. A triggering
  `append` can return a refresh error after inserting the whole batch. The
  default policy remains manual. See the [migration guide][sessions] ([#558])

[sessions]: docs/v0-1-0-migration-guide.md#from-v010-alpha3-check-refresh-errors

## [0.1.0-alpha2] - 2026-12-26

_The `0.1.0-alpha1` crates remain on crates.io, but that release failed its
post-publication consumer check and has no GitHub release. This release
supersedes it._

### Changed

- Compare `CandidateEdge`, `Neighbour`, and `MstEdge` consistently with their
  total ordering: signed zeros are now distinct, and NaN distances are equal
  only when their bit patterns match (**breaking** for code relying on `==`)
  ([#544], [#390])
- Leave the whole-dataset root out of cluster selection by default, so a small
  input no longer collapses into one cluster; opt back in with
  `with_allow_single_cluster(true)` or `--allow-single-cluster` (**breaking**:
  default labels change; see the
  [migration guide](docs/v0-1-0-migration-guide.md#opt-in-to-a-single-cluster))
  ([#536], [#460])
- Build and run the documented examples against the packaged release candidate
  before publication, and refuse an example that names a crate the consumer
  does not declare ([#573])

### Added

- Add the `chutoro` facade crate, which re-exports `chutoro-core` and exposes
  the dense and text providers as `chutoro::dense` and `chutoro::text` behind
  optional `dense` and `text` features ([#574], [#571])
- Report a dense batch whose layout the platform cannot address as
  `DataSourceError::BatchTooLarge` (`DATA_SOURCE_BATCH_TOO_LARGE`) before
  allocating ([#537], [#400])

### Fixed

- State the `rayon` dependency that the memory-limit example in the users'
  guide needs ([#573])
- Link the README's FISHDBC citation to its arXiv DOI ([#572])
- Give a cluster that is born and leaves at the same level zero stability,
  including when zero or subnormal edge weights make both levels infinite; such
  inputs previously scored a NaN stability ([#540], [#399])
- Resolve the README's links on the `chutoro-core` and `chutoro` crates.io
  pages, which pointed into each crate's own directory ([#575])

## [0.1.0-alpha1] - 2026-12-24

_Initial release. If you depended on Chutoro through a Git or path dependency,
see the [v0.1.0 migration guide](docs/v0-1-0-migration-guide.md)._

### Added

- Cluster any `DataSource` with FISHDBC through `ChutoroBuilder` and
  `Chutoro::run`, on a parallel CPU backend that builds an HNSW index, a
  minimum spanning tree, and a flat labelling ([#25], [#66], [#67])
- Add the preview `ClusteringSession` API, which appends items to a live index,
  maintains their core distances, and publishes cluster labels on `refresh()`
  ([#122], [#128], [#133], [#473])
- Add `chutoro-providers-dense`, which reads dense vectors from Parquet and
  Arrow and scores them with AVX2, AVX-512, or Neon kernels chosen at run time
  ([#12], [#96], [#109])
- Add `chutoro-providers-text`, which clusters UTF-8 lines by Levenshtein
  distance ([#17])
- Add the `chutoro-cli` command-line tool, with quiet defaults that show only
  warnings and the results ([#407], [#408])
- Bound peak memory with `ChutoroBuilder::with_max_bytes` and the public
  memory estimators ([#91], [#431])
- Search for core distances in parallel during batch runs ([#431])
- Report stable, machine-readable codes for every `ChutoroError` variant and
  for the HNSW, MST, and hierarchy subsystem errors ([#427], [#434])
- Publish `chutoro-core`, both data-source crates, and `chutoro-cli` to
  crates.io ([#489])
- Rehearse, publish, verify, and announce the four crates through a reusable
  release workflow that checks the packaged candidate and exercises the
  documented consumer from crates.io ([#489], [#500])
- Document the library in a users' guide and a migration guide whose examples
  are all compiled or checked by the test suite ([#489])
- Add `ClusteringSession::labels()`, which returns the latest label snapshot as
  `Arc<Vec<usize>>` ([#482])
- Recompute session core distances in parallel ([#509], [#430])
- Layer CLI configuration from `[cmds.run]`, `[cmds.text]`, and
  `[cmds.parquet]` TOML tables, `CHUTORO_CMDS_*` environment variables, and
  `.chutoro.toml` discovery ([#506], [#362])
- Repair base-layer reachability after HNSW insertion, with
  `chutoro.hnsw.base_connectivity.*` counters ([#518], [#269])
- Emit `chutoro::poison_recovery` WARN events and the `hnsw.constructor` span
  and histogram ([#507], [#166])

[0.1.0-alpha2]: https://github.com/leynos/chutoro/releases/tag/v0.1.0-alpha2
[0.1.0-alpha1]: https://github.com/leynos/chutoro/releases/tag/v0.1.0-alpha1
[#12]: https://github.com/leynos/chutoro/pull/12
[#17]: https://github.com/leynos/chutoro/pull/17
[#25]: https://github.com/leynos/chutoro/pull/25
[#66]: https://github.com/leynos/chutoro/pull/66
[#67]: https://github.com/leynos/chutoro/pull/67
[#91]: https://github.com/leynos/chutoro/pull/91
[#96]: https://github.com/leynos/chutoro/pull/96
[#109]: https://github.com/leynos/chutoro/pull/109
[#122]: https://github.com/leynos/chutoro/pull/122
[#128]: https://github.com/leynos/chutoro/pull/128
[#133]: https://github.com/leynos/chutoro/pull/133
[#166]: https://github.com/leynos/chutoro/issues/166
[#269]: https://github.com/leynos/chutoro/issues/269
[#362]: https://github.com/leynos/chutoro/issues/362
[#390]: https://github.com/leynos/chutoro/issues/390
[#399]: https://github.com/leynos/chutoro/issues/399
[#400]: https://github.com/leynos/chutoro/issues/400
[#407]: https://github.com/leynos/chutoro/pull/407
[#408]: https://github.com/leynos/chutoro/pull/408
[#427]: https://github.com/leynos/chutoro/pull/427
[#430]: https://github.com/leynos/chutoro/issues/430
[#431]: https://github.com/leynos/chutoro/pull/431
[#434]: https://github.com/leynos/chutoro/pull/434
[#460]: https://github.com/leynos/chutoro/issues/460
[#473]: https://github.com/leynos/chutoro/pull/473
[#482]: https://github.com/leynos/chutoro/pull/482
[#489]: https://github.com/leynos/chutoro/pull/489
[#500]: https://github.com/leynos/chutoro/issues/500
[#506]: https://github.com/leynos/chutoro/pull/506
[#507]: https://github.com/leynos/chutoro/pull/507
[#509]: https://github.com/leynos/chutoro/pull/509
[#518]: https://github.com/leynos/chutoro/pull/518
[#536]: https://github.com/leynos/chutoro/pull/536
[#537]: https://github.com/leynos/chutoro/pull/537
[#540]: https://github.com/leynos/chutoro/pull/540
[#544]: https://github.com/leynos/chutoro/pull/544
[#558]: https://github.com/leynos/chutoro/pull/558
[#571]: https://github.com/leynos/chutoro/issues/571
[#572]: https://github.com/leynos/chutoro/pull/572
[#573]: https://github.com/leynos/chutoro/pull/573
[#574]: https://github.com/leynos/chutoro/pull/574
[#575]: https://github.com/leynos/chutoro/pull/575
