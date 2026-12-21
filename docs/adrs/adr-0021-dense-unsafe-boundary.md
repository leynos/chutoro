# Architectural decision record (ADR) 0021: dense SIMD safety boundary

## Status

Proposed for #284 on 21 December 2026. Adoption requires maintainer approval of
the exception to the estate lint policy.

## Context

The published dense provider supports Rust 1.89, including AVX-512F without
additional instruction subsets, AVX2, ARM32 and AArch64 NEON. Runtime selection
keeps these instructions off unsupported processors. Packing promises 64-byte
alignment and zero-filled tails. The scalar oracle defines distance semantics.

The assessment in #284 reports stronger x86 requirements for both Pulp 0.22.3
and rten-simd 0.26.0, and scalar ARM32 fallback for Pulp. Neither satisfies
this contract. The Fearless SIMD experiment in #464, authorized by
[ADR 0007](adr-0007-fearless-simd-kernel-boundary.md), did not establish the
performance case for adoption. The nightly development toolchain does not
change the published minimum version.

## Decision

Retain the existing implementations. Propose forbidding unsafe Rust in every
workspace crate except the dense provider. In that crate deny unsafe Rust by
default and permit only the following audited operations.

- In `simd/point_view.rs`, construct shared and exclusive scalar slices from
  aligned blocks. Check layout, allocation size, initialization, lifetime and
  exclusivity at this boundary. Track layout verification in #400.
- In `simd/kernels/mod.rs`, enter target-feature functions after runtime
  eligibility checks. Keep the selected kernel bound to that check.
- In `simd/kernels/x86_simd.rs` and `neon_simd.rs`, confine intrinsic calls
  and pointer offsets to the corresponding enabled kernel. Each load and store
  must fit its coordinate block or local lane array.

The eventual lint change must scope exceptions to the functions requiring them,
with safety rationale at each operation. No module-wide exemption, new
dependency, macro workaround or new unsafe call site is authorized. Review
additions against this inventory before accepting a lint change.

## Consequences

The estate-wide unconditional prohibition remains blocked pending this
decision. Rejecting the exception requires a replacement or a separately
approved support change. For a replacement, first run one kernel pair on Rust
1.89. Compare backend parity, padding proofs, dispatch on each supported target
and representative build and query benchmarks against the current
implementation. Keep the scalar fallback and existing detection behaviour until
that evidence supports a change.
