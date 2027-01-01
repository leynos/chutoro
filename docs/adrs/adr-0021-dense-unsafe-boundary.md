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

## Addendum — 2026-12-25

Issue #508 implements the seven conditions. The `Status`, `Decision`,
`Consequences` and `Outstanding decisions` sections above describe the state
before that work. The compiler and CI now hold the boundary. A new unsafe
operation needs a further addendum to this record and an entry in the
inventory. Condition 1 is met, so the permission for the two slice conversions
in `simd/point_view.rs` has ended. The inventory check below settles the
outstanding decision.

### 32-bit Arm uses the safe kernels

`Context and problem statement` lists ARM32 among the supported NEON targets.
That was wrong: the provider never built for 32-bit Arm with `simd_neon`, which
is on by default. The NEON intrinsics, the `neon` target feature and the
run-time detection macro are all unstable for that target
([rust-lang/rust#111800](https://github.com/rust-lang/rust/issues/111800) and
[rust-lang/rust#111190](https://github.com/rust-lang/rust/issues/111190)).

NEON is now compiled only for AArch64. On 32-bit Arm, `simd_neon` has no effect
and the provider uses its safe kernels, so the crate builds there without a
feature change. A nightly-only NEON path was rejected, because nothing would
test it. This also supersedes the references to 32-bit Arm NEON in
[ADR 0007](adr-0007-fearless-simd-kernel-boundary.md). It can be reconsidered
once those features are stable.

### Lint levels

`[workspace.lints]` forbids `unsafe_code`, so every member that inherits the
workspace tables, including one added later, forbids unsafe Rust in all its
targets. A member cannot relax an inherited `forbid`, and a package cannot
inherit the workspace tables and add its own. The dense provider therefore
restates them with `unsafe_code = "deny"`. Its crate root forbids unsafe Rust
when the three native SIMD features are off.

A `forbid` attribute at the root of every target of every other crate was
rejected: a new test or benchmark target would silently lack it.

### Entry points

The six functions that call a target-feature kernel are safe to call only once
the processor has the feature, so they are private to `simd/kernels/mod.rs`.
Its selector matches the backend that run-time detection established. The only
other route is the test resolver, which refuses a backend that
`enabled_backends()` omits. Privacy therefore keeps each kernel bound to its
check without a branch on the hot path.

### Inventory check

`chutoro-compile-contracts/tests/unsafe_inventory.rs` parses the dense crate's
sources with `syn` and compares them with
`chutoro-providers/dense/unsafe-inventory.toml`. The record lists each function
holding unsafe Rust, its `cfg` predicates, its exception and the token text of
each unsafe block, plus the two `forbid` attributes. Because the check reads
source rather than compiler output, one run covers every target and feature
combination, including code the host cannot compile. It reads the published
consumer canary, `consumer/canary.rs`, as a program of its own. It rejects what
it cannot attribute to a function, including unsafe Rust inside a macro,
`unsafe fn`, `extern` blocks and `include!`, including qualified and renamed
forms. It also checks the lint tables of every member. The members come from
`cargo metadata`, because Cargo makes a path dependency inside the workspace a
member even if `workspace.members` does not list it.

`chutoro-compile-contracts/tests/unsafe_lint_gates.rs` shows that the compiler
enforces these rules. It builds a small crate with the real lint tables and the
dense crate's own `forbid` attribute, because `forbid` has no effect on a crate
that only depends on the dense provider.

Its limit is that it reads this crate's source: unsafe Rust generated by a
macro from a dependency is not visible to it.

Two alternatives were rejected. A text search cannot tell which function or
`cfg` an operation belongs to. Comparing compiler output needs a toolchain for
every target and another third-party tool.

### Miri coverage

The `dense-miri` CI job interprets `simd::tests` for the scalar, AVX2, AVX-512F
and AArch64 NEON backends, and for the scalar backend on 32-bit Arm. Each run
names its backend at compile time, and a test asserts that the name matches the
selected one. These are not run under Miri:

- The nightly portable-SIMD kernel, which contains no unsafe Rust.
- `the_parity_config_scales_its_reject_budget`, which needs its normal case
  count and reaches no unsafe Rust.

The property tests run four cases each under Miri, against hundreds natively.
