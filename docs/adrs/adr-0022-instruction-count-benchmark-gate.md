# Architectural decision record (ADR) 0022: instruction-count benchmark gate

## Status

Accepted - 2026-12-26: the benchmark gate fails on instruction counts of the
single-threaded hot paths. Wall-time comparisons remain, for information.

## Date

2026-12-26

## Context and problem statement

The benchmark-baseline lane compared Criterion wall-time estimates, so its
verdict depended on how busy the host was. The end-to-end tests of the lane
failed for the same reason (#587). A gate that fails at random is either
ignored or given a threshold too wide to catch anything.

Instructions retired under Valgrind's Callgrind do not depend on host load. For
a given binary and input they are close to deterministic, so a small regression
stays visible.

## Decision drivers

- The verdict must not depend on host load.
- Shared runners and WSL2 expose no hardware performance counters.
- Tests must not download anything, and CI must pin what it installs.
- The lane's evidence and exit codes should stay one scheme.

## Options considered

- Keep wall time and widen the threshold. This hides real regressions and
  still fails on a sufficiently loaded runner.
- Drive Callgrind from a bespoke harness. This repeats toggle placement,
  baseline storage and output parsing that already exist.
- Use Gungraun, the current name of iai-callgrind. Version 0.20.2 was released
  on 2026-12-22, is dual-licensed Apache-2.0 OR MIT, requires Rust 1.88 and is
  actively maintained. `iai-callgrind` stopped at 0.16.2.

## Decision

Use Gungraun 0.20 for a `chutoro-benches` target, `instruction_counts`, behind
the `instruction-counts` feature.

- Counted kernels are the scalar and AVX2 pairwise and packed query distance
  kernels, Kruskal's sequential union-find acceptance, and hierarchy extraction
  (forest condensing, stability scoring and labelling).
- The benchmarks force the scalar or AVX2 kernel, name it in the benchmark id,
  and stop if it is unavailable. AVX-512 and NEON are never counted.
- Rayon work happens only in uncounted setup.
- Only the instruction count (`Ir`) is judged. Callgrind also reports cache
  metrics; they are a model of a cache, not measurements, and do not see
  bandwidth limits.
- The reference is the previous commit, counted in the same job with the same
  toolchain into a Gungraun baseline. No counts are committed.
- `chutoro-benches/instruction-tolerances.toml` gives every benchmark a
  tolerance, 1% today. A benchmark without one, or an entry without a
  benchmark, makes the run incomplete.
- `benchmark_baseline counts` writes the lane's usual verdict and exit codes.
- The `benchmark-instruction-counts` job runs under the same policy as the
  wall-time comparison, installs Valgrind from the Ubuntu package pinned in
  `tools/valgrind/VERSION`, and installs the `gungraun-runner` release archive
  pinned in `tools/gungraun-runner/` after checking its SHA-256.

`chutoro-core` gains an unsupported `bench-internals` feature so the sequential
MST step can be counted apart from its Rayon preparation. The dense provider's
`testing` feature gains forced-kernel entry points. Neither adds `unsafe` code.

## Consequences

- A wall-time regression now produces a warning and no longer fails the lane.
- A toolchain or dependency upgrade can move counts past a tolerance. The
  failure is then real but expected, and the next run compares like with like.
- The first run after this change, and any change of the pinned runner, reports
  `no_reference`.
- Counts ignore memory stalls, so a change can keep its instruction count and
  still run slower. The wall-time lane is the place to look for that.
- Parallel paths are not gated. Their scaling stays with the wall-time
  benchmarks.
- `gungraun` brings `bincode-next`, a maintained fork of the unmaintained
  `bincode`, into the development dependencies only.

## References

- [Issue 588](https://github.com/leynos/chutoro/issues/588)
- [Gungraun](https://github.com/gungraun/gungraun)
