# Changelog

## [0.1.0-beta1] - 2026-12-05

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
  crates.io ([#410])
- Rehearse, publish, verify, and announce the four crates through a reusable
  release workflow that checks the packaged candidate and exercises the
  documented consumer from crates.io ([#489], [#500])
- Document the library in a users' guide and a migration guide whose examples
  are all compiled or checked by the test suite ([#411])

[0.1.0-beta1]: https://github.com/leynos/chutoro/releases/tag/v0.1.0-beta1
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
[#407]: https://github.com/leynos/chutoro/pull/407
[#408]: https://github.com/leynos/chutoro/pull/408
[#410]: https://github.com/leynos/chutoro/pull/410
[#411]: https://github.com/leynos/chutoro/pull/411
[#427]: https://github.com/leynos/chutoro/pull/427
[#431]: https://github.com/leynos/chutoro/pull/431
[#434]: https://github.com/leynos/chutoro/pull/434
[#473]: https://github.com/leynos/chutoro/pull/473
[#489]: https://github.com/leynos/chutoro/pull/489
[#500]: https://github.com/leynos/chutoro/issues/500
