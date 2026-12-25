# Architectural decision record (ADR) 0021: dense SIMD safety boundary

## Status

Accepted - 2026-12-25: `chutoro-providers-dense` may keep a narrow, audited set
of unsafe SIMD operations as an exception to the estate lint policy, subject to
the seven conditions below. Every other workspace crate must forbid unsafe
Rust. None of this is enforced yet; #508 tracks that work.

## Date

2026-12-24

## Context and problem statement

The published dense provider supports Rust 1.89, including AVX-512F without
additional instruction subsets, AVX2, ARM32 and AArch64 NEON. Runtime selection
keeps these instructions off unsupported processors. Packing promises 64-byte
alignment and zero-filled tails. The scalar oracle defines distance semantics.

The assessment in #284 reports stronger x86 requirements for both Pulp 0.22.3
and rten-simd 0.26.0, and scalar ARM32 fallback for Pulp. Neither satisfies
this contract. The Fearless SIMD experiment in #464, authorized by
[ADR 0007](adr-0007-fearless-simd-kernel-boundary.md), failed its maintenance
criterion before candidate timing. It therefore says nothing about candidate
performance, and repeating the same AVX2 port would not help. The nightly
development toolchain does not change the published minimum version.

## Decision

Retain the existing kernels. Forbid unsafe Rust in every workspace crate except
the dense provider. In that crate deny unsafe Rust by default and permit only
the following audited operations.

- In `simd/point_view.rs`, construct shared and exclusive scalar slices from
  aligned blocks. Check layout, allocation size, initialization, lifetime and
  exclusivity at this boundary. Track layout verification in #400. These two
  conversions are permitted only until condition 1 removes them.
- In `simd/kernels/mod.rs`, enter target-feature functions after runtime
  eligibility checks. Keep the selected kernel bound to that check.
- In `simd/kernels/x86_simd.rs` and `neon_simd.rs`, confine intrinsic calls
  and pointer offsets to the corresponding enabled kernel. Each load must fit
  the packed coordinate block or, in the pairwise kernels, the `left` or
  `right` input slice. Each store must fit its local lane array.

No module-wide exemption, new dependency or macro workaround is authorized. The
helpers in condition 2 replace existing unsafe call sites. Any other unsafe
operation needs an amendment to this record.

### Conditions

1. **Remove the slice conversions.** Kernels read the aligned blocks directly,
   so `point_view.rs` needs no unsafe Rust.
2. **Shrink the kernels.** Loads and stores move into small helpers that take
   fixed-size arrays, so the type system proves their bounds. Unsafe Rust then
   remains only in those helpers and where a checked entry point calls a
   target-feature function.
3. **Guarantee the opt-out.** A build with `simd_avx2`, `simd_avx512` and
   `simd_neon` all disabled forbids unsafe Rust in the whole crate and uses the
   safe kernels.
4. **Scope every exception.** Each function that needs unsafe Rust carries its
   own exception with a reason, and every unsafe block has a safety comment
   that the lints require.
5. **Enforce the inventory.** Continuous integration (CI) compares the permitted
   functions and their unsafe operations with this record for each supported
   target and feature combination. It also builds and tests the crate with the
   three SIMD features disabled.
6. **Offer the opt-out in the command-line interface.** `chutoro-cli` exposes
   the SIMD features, so its users can build without them.
7. **Run Miri.** CI runs the dense SIMD tests under Miri for the scalar path and
   for each x86 kernel. AArch64 joins them if Miri supports its kernel. Any
   backend that Miri cannot run is recorded here.

Conditions 1 and 2 change the hot path. Compare representative `dense_distance`
benchmarks before and after. If a supported backend slows down beyond
measurement noise, bring the measurements to the maintainer instead of dropping
the condition.

### Limits of the conditions

A lint level alone cannot enforce the boundary. A local attribute can override
`deny`, and an exception on a function covers every unsafe operation inside it.
Condition 5 exists for that reason.

Miri checks only the inputs that the tests supply. It models instructions
instead of running them, so it gives no evidence about hardware behaviour or
speed, and it does not test run-time processor detection. It complements the
bounded Kani proofs and the backend parity tests.

The opt-out covers Chutoro's own code, not its dependencies. Cargo combines
features across a build, so another dependency that enables a SIMD feature also
enables it for this crate.

## Consequences

Until the conditions are met, the current code stays as it is, with no lint
that restricts unsafe Rust. This record does not verify the boundary, and #284
stays open until the conditions are met.

Users who need a build without Chutoro's own unsafe Rust get one that the
compiler enforces, at the cost of the SIMD kernels' speed.

A replacement for the kernels remains possible. For one other than the port
already rejected by ADR 0007, first run one kernel pair on Rust 1.89. Compare
backend parity, padding proofs, dispatch on each supported target and
representative build and query benchmarks against the current implementation.
Keep the scalar fallback and existing detection behaviour until that evidence
supports a change.

## Outstanding decisions

- #508 must choose the check that implements condition 5.
