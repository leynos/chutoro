# Architectural decision record (ADR) 0018: Pinned nightly toolchain with a stable MSRV check

## Status

Accepted - 2026-12-11: the repository builds and tests on `nightly-2026-12-02`,
with the parallel frontend and the `mold` linker as development defaults, and
checks the published crates on the stable Rust version they declare.

## Date

2026-12-11

## Context and problem statement

The repository pinned stable Rust, so the compiler's parallel frontend, which
needs a nightly toolchain, was unavailable and compile time sat on one thread
for the longest part of each gate. The estate standard is a dated nightly pin
with `-Zthreads=8` and `mold`; the question is how to adopt it without losing
the guarantee that consumers on stable Rust can build the published crates.

## Decision drivers

- Compile-heavy gates (lint, doctests, the dense lanes) should use the parallel
  frontend, because the saving applies to every pull request.
- A nightly pin must be dated, so a gate result stays reproducible.
- Cargo selects one `rustflags` source rather than merging them, so each source
  and each assigned `RUSTFLAGS` must repeat any flag it relies on.
- Coverage and release builds are measurements and artefacts, and the existing
  build-standard contracts keep them free of development flags.
- Stable Rust must still be proved to work, because the nightly would otherwise
  hide code that adopts a newer feature than the declared floor.

## Decision

`rust-toolchain.toml` pins `nightly-2026-12-02`. `.cargo/config.toml` sets
`-Zthreads=8` under `[build]` and repeats it in the Linux target table, which
also selects `mold`. The Makefile's standard flags and every CI step that
assigns `RUSTFLAGS` restate the same flags. Coverage and release builds keep
neither flag, as before.

A separate `msrv.yml` workflow runs `make test-msrv`, which checks the four
published crates with `cargo check --locked --lib --bins` on the exact stable
version `rust-version` declares (1.89.0). It clears `RUSTFLAGS` and
`CARGO_ENCODED_RUSTFLAGS`, so the nightly-only frontend flag never reaches the
stable compiler. The workspace manifest holds the one copy of the version.

Cranelift stays out of the development profile and out of every gate, for the
reason ADR 005 records; this decision does not change that.

## Consequences

- Gate results are tied to a dated nightly, so moving the pin is an explicit,
  reviewed change, and the weekly MSRV run catches a dependency release that
  raises the floor without any commit here.
- Rustc diagnostics follow the nightly, so compile-fail snapshots are
  re-blessed when the pin moves.
- Users of the published crates need Rust 1.89.0 or later, and the migration
  guide says so.

## Alternatives considered

- Stay on stable. Rejected: the parallel frontend is unavailable.
- Move only CI to nightly. Rejected: local and CI results would diverge.
- Run the MSRV check inside the nightly workflow. Rejected: a separate
  unprivileged workflow keeps the floor visible and cheap to run on a schedule.

## Addendum — 2026-12-11

The pin moved to `nightly-2026-12-03`, a Thursday, because the estate follows
Thursday-dated nightlies so that fewer toolchains are installed. The release
and packaging workflows (`release.yml`, `release-package.yml`) name the stable
`1.100.1` explicitly: published artefacts build on a released compiler, and a
stable compiler rejects the nightly-only flags. Every other workflow reads the
pin from `rust-toolchain.toml` and restates no nightly date.

## Addendum — 2026-12-25

The `chutoro` facade is a fifth published crate, so references above to four
crates describe the set at acceptance. The facade is a library only:
`make test-msrv` checks it in the combined `--lib --bins` run, then again on
its own with `cargo check --locked --lib -p chutoro` under its default
features, no default features, `dense`, `text` and all features.

## Addendum — 2026-12-31

The pin moved to `nightly-2026-12-31`, Dependabot's weekly Thursday proposal.
Clippy there reports `get_mut(0)`, which the benchmark generator no longer
uses. No other part of this decision changes.
