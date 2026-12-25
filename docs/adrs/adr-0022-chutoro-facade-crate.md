# Architectural decision record (ADR) 0022: A chutoro facade crate

## Status

Accepted - 2026-12-25: publish a `chutoro` crate that re-exports `chutoro-core`
and, behind features, the two data-source providers, and keep `chutoro-core`
under its own name.

## Date

2026-12-25

## Context and problem statement

Users had to discover `chutoro-core` and the provider crates separately, and no
crate carried the project's name. The name `chutoro` was unclaimed on
crates.io, so anyone could take it until something was published under it.
`chutoro-core` 0.1.0-alpha1 was already published. The question is how to offer
one dependency named after the project.
[Issue #571](https://github.com/leynos/chutoro/issues/571) records the request.

## Decision drivers

- Users should need one dependency, named `chutoro`.
- Existing `chutoro_core::` imports, and the published crate, should keep
  working.
- A type must be the same type whichever crate imports it.
- The data-source providers, and their dependencies, should stay optional.
- The change should fit the second prerelease, 0.1.0-alpha2.

## Options considered

- Publish a thin facade beside `chutoro-core`.
- Rename `chutoro-core` to `chutoro`. This touched about 1,200 occurrences in
  243 files when the decision was made, broke every `chutoro_core::` import,
  and orphaned the published `chutoro-core` 0.1.0-alpha1.
- Keep the existing crates only. Users would still have to find them, and the
  name would remain open for anyone to claim.

## Decision

Publish `chutoro` as a facade. It re-exports the public API of `chutoro-core`
at its root. Its `dense` and `text` features enable `chutoro-providers-dense`
and `chutoro-providers-text`, re-exported as `chutoro::dense` and
`chutoro::text`. Its `cpu`, `metrics`, and `gpu` features forward to the
`chutoro-core` features of the same names, with the same default.

The rename is rejected because of its cost across the workspace and its
documentation, and because it would orphan the published crate. The status quo
is rejected because it leaves both problems in place. `chutoro-core` remains
the implementation crate that the providers depend on. Folding it into the
facade remains possible before 0.1.0, if a single crate is wanted.

## Consequences

- The facade is a fifth published crate. It follows the two providers, and
  precedes the CLI, in `lading.toml`'s `publish.order`.
- `chutoro` is a new crate name, so its first version needs the token-based
  bootstrap in the [release guide](../releasing-crates.md), followed by the
  registration of its Trusted Publisher.
- The facade must stay a facade: it holds only re-exports and feature
  forwarding. New behaviour belongs in `chutoro-core` or a provider.
- A new `chutoro-core` feature needs a matching forward. The `facade_features`
  compile contract checks forwarding, including `default-features = false`.
- The minimum Rust version check covers the facade under its default features,
  no default features, `dense`, `text`, and all features.
- The facade does not forward the providers' own features. Users who need them
  also depend on the provider crate.

## Related decisions

- [ADR 0014](adr-0014-trusted-workspace-publishing.md) records the publication
  and bootstrap route that the new crate follows.
- [ADR 0018](adr-0018-pinned-nightly-toolchain.md) records the minimum Rust
  version check.
