# Architectural decision record (ADR) 0017: session snapshot publication

Renumbered from 0012 on 2026-12-03 (duplicate number). Renumbered from 0013 on
2026-12-06 (duplicate number). Renumbered from 0014 on 2026-12-07 (duplicate
number).

## Status

Accepted - 2026-12-03: each successful refresh publishes one immutable
`ClusteringSnapshot` through a single-writer `RwLock<Arc<ClusteringSnapshot>>`
cell, and readers obtain the latest publication through a cloneable
`SnapshotReader` that never waits for a refresh.

## Date

2026-12-03.

## Context and problem statement

Roadmap item 11.2.2 requires clustering-session readers to obtain the latest
label snapshot "without blocking the writer" (design §12.6). Roadmap item
11.2.1 had already shipped `labels(&self) -> Arc<Vec<usize>>`, because its
acceptance criteria were phrased in terms of that accessor. But `append` and
`refresh` take `&mut self`, so a program that shares one session between a
writer thread and reader threads must wrap it in
`Arc<RwLock<ClusteringSession>>`. Under that lock a reader's `labels()` call
holds a read guard, so the writer's `refresh()` cannot start until every reader
releases, and every reader then waits out the whole refresh, which rebuilds a
minimum spanning tree in `O(E log E)` time for `E` candidate edges. The version
and the labels also lived in separate fields, so no reader could read a
consistent pair without holding the lock across both calls.

The question is how to publish a refreshed label set so that a reader obtains
the latest version and labels as one value, publication never waits for refresh
computation, reader code, or a snapshot a reader still holds, and the crate
keeps its no-new-dependency and no-`unsafe` posture.

## Decision drivers

- Readers never wait for a refresh; the writer never waits for reader code or
  for a retained snapshot.
- A reader observes version and labels from one publication, with no torn pair.
- Exactly one writer, enforced by the compiler where possible.
- Publication stays all-or-nothing: a failed refresh publishes nothing.
- No new production dependency and no imported `unsafe` code.
- `ClusteringSnapshot` must be extensible by roadmap 12.1.1 without a breaking
  change.
- `ClusteringSession::labels` keeps its exact signature.

## Options considered

| Option                                                                           | Consequence                                                                                                                                                                                             | Disposition |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| Standard `RwLock<Arc<ClusteringSnapshot>>` with single-pointer critical sections | No dependency or `unsafe`; a reader waits only for one pointer copy and the writer only for one `Arc` clone                                                                                             | Adopted     |
| `arc-swap` reader cell                                                           | Lock-free, but 1.9.2 has recorded memory-safety defects fixed only in 1.9.4 and 1.9.5, 1.9.5 imports roughly 70 `unsafe` sites plus `rustversion`, and no contention measurement shows the lock matters | Rejected    |
| Hand-rolled `AtomicPtr` publication                                              | Lock-free, but needs `unsafe` and its own memory-reclamation argument                                                                                                                                   | Rejected    |
| Documenting `Arc<RwLock<ClusteringSession>>` for cross-thread readers            | Readers still wait out every refresh, so 11.2.2 is not delivered                                                                                                                                        | Rejected    |
| Splitting the session into writer and reader types at construction               | Breaking change with no benefit over a detached reader handle                                                                                                                                           | Rejected    |
| `std::sync::mpsc` or `tokio::sync::watch`                                        | Queue or watch semantics, and `watch` brings a runtime into the core crate                                                                                                                              | Rejected    |
| `left-right` or a seqlock                                                        | The writer waits for readers, or the data must be `Copy`, or `unsafe` is required                                                                                                                       | Rejected    |

_Table 1: Publication options for the session label snapshot._

## Decision outcome

The published value is `ClusteringSnapshot`, design §13.1's read model,
introduced with its first two fields: a `u64` version and an `Arc<Vec<usize>>`
label vector. All fields are private, so roadmap 12.1.1 can add §13.1's
probabilities, cluster statistics, `SnapshotVersion` newtype and lineage
without a breaking change. `Eq` is not derived, so a later `f32` field remains
possible.

A private `SnapshotPublisher` owns the publication cell and a writer-local copy
of the latest snapshot. Its only mutating method is
`publish_next(&mut self, labels)`, so the compiler rejects concurrent
publishers. `ClusteringSession::publish_refresh` is the only caller; every
future publication trigger must go through it. The publisher is created once,
by the session constructor, and is never replaced, because replacing it would
freeze every reader that cloned its cell.

A public `SnapshotReader` holds a clone of the publication cell and does not
borrow the session. It exposes `snapshot() -> Arc<ClusteringSnapshot>` and
`snapshot_version() -> u64`; it deliberately has no separate `labels()`, which
would re-create the torn read.

The guarantee callers receive refines design §12.6's "never blocks" wording,
which the maintainer accepted on 2026-11-30:

- The writer holds the lock only to replace one pointer and never waits for a
  refresh, for reader code, or for a held snapshot. It can wait only for a
  reader already inside its critical section, between taking the read guard and
  finishing one `Arc::clone`.
- A reader holds the lock only to clone one `Arc` and can wait only for the
  writer's pointer replacement.
- Each wait is short while the lock holder stays inside its short critical
  section. No strict bound holds: the wait depends on the platform scheduler
  and on lock fairness. The standard `RwLock` does not guarantee a priority
  policy, so readers can acquire the lock before a waiting writer, and this
  design does not prevent writer starvation.
- The replaced snapshot is dropped after the write guard is released, so
  freeing it never happens under the lock.

Neither critical section can panic: `Arc::clone` aborts on refcount overflow
and does not unwind. Lock results are still recovered with
`PoisonError::into_inner` rather than `expect`, and every recovery emits the
standard `chutoro::poison_recovery` warning with the
`session.snapshot_publication` resource, so an operator can see that a panic
occurred while the publication lock was held.

Versions remain `u64`. The version increments by exactly one per successful
refresh and saturates at `u64::MAX`; reaching the limit needs 2^64 refreshes on
one session, and a new error variant for an unreachable state is not warranted.

### Y-Statement

In the context of a single-writer clustering session whose readers must observe
the latest published labels without waiting out a refresh, facing the choice
between a lock-free reader cell and the standard library, we decided for a
single-writer `RwLock<Arc<ClusteringSnapshot>>` cell with single-pointer
critical sections behind a private publisher and a detached reader handle, and
against `arc-swap`, a hand-rolled `AtomicPtr`, and documenting a session-wide
lock, to achieve a consistent version-and-labels pair, compiler-enforced single
publication, and no new dependency or `unsafe` code, accepting that a reader
and the writer may each wait for one pointer-sized critical section.

## Goals and non-goals

- Goals:
  - a reader obtains version and labels as one consistent value;
  - publication never waits for refresh computation, reader code, or a
    retained snapshot;
  - one compiler-checked publication path per session.
- Non-goals:
  - lock-free publication (see "Future options");
  - a "session closed" signal for readers that outlive the session;
  - the richer §13.1 snapshot fields, which remain roadmap 12.1.1;
  - change notification, which roadmap 11.4.4 and later work may add.

## Migration plan

1. Introduce `ClusteringSnapshot` and the private `SnapshotPublisher`; rewire
   `publish_refresh` and the session's read accessors through it with no
   observable change (EP-M1).
2. Add the public `SnapshotReader`, `ClusteringSession::snapshot` and
   `ClusteringSession::snapshot_reader`, with unit, model, concurrency,
   behavioural and compile-contract tests (EP-M2).
3. Update the published example, design sections, ADR-0010 by amendment, the
   users' and developers' guides, migration notes and roadmap wording (EP-M3).

## Known risks and limitations

- The std lock makes "never blocks" weaker than a literal reading of §12.6;
  this record states the exact guarantee instead.
- A reader that outlives its session keeps returning the final publication; a
  leaked reader keeps that snapshot's memory alive, about `8n` bytes for `n`
  labels on 64-bit targets.
- A later roadmap item that adds a second publication path (count-triggered
  refresh 11.2.3, `refresh_full` 11.2.4, seeding 11.3.1, restore 12.2.3) must
  publish through `publish_refresh` and must not replace the publisher.
  Sessions that start non-empty need a `SnapshotPublisher::with_initial`
  constructor, not a synthetic first publication.
- Scheduler preemption can extend a reader's or the writer's wait beyond one
  critical section; no weaker bound is claimed.

### Future options

`arc-swap` 1.9.5 or later can replace the cell behind the same private
`SnapshotPublisher` if a contention measurement shows the std lock is a
bottleneck. Adoption would need that measurement, a fresh review of the crate's
`unsafe` surface, and `loom` evidence for the lock-free cell. No current
measurement justifies it.

## Validation evidence

- `session::snapshot::tests::next_snapshot_version_cases` covers the version
  arithmetic including saturation.
- `session::tests::snapshot_reader` covers paired, monotone, complete
  observations under real concurrency, publication while a reader holds a
  snapshot, a contrast harness that proves a session-wide read guard blocks the
  writer, and the compact `Debug` output.
- `session::tests::snapshot_reader_model::reader_tracks_publications` is a
  model-based property suite over generated append, refresh, failure, reader,
  load and hold histories, with a coverage assertion over the generated cases.
- `session::tests::refresh_errors::failed_refresh_leaves_reader_snapshot_unchanged`
  pins all-or-nothing publication for readers.
- `session_snapshot_bdd` exercises the public reader surface end to end, and
  the trybuild contracts pin the trait bounds, the privacy of the publisher and
  snapshot construction, and the CPU gating.

## Architectural rationale

The session already separates its pure refresh domain from its impure adapter
(ADR-0010). This decision applies the same principle to publication: the
session owns one writer-side publisher and readers get a capability-limited
handle, so the single-writer property is a type-system fact rather than a
convention. The read model is the design's own `ClusteringSnapshot`, so later
persistence and lineage work extends one type instead of replacing a stopgap.

## References

- `docs/roadmap.md` item 11.2.2 and its 11.4.4 and 12.1.1 neighbours.
- `docs/chutoro-design.md` §12.2, §12.3, §12.5, §12.6 and §13.1.
- `docs/adrs/adr-0010-incremental-refresh-domain-boundary.md`.
- `docs/execplans/11-2-2-clustering-session-labels.md`.
- `arc-swap` `CHANGELOG.md` entries for 1.9.0, 1.9.1, 1.9.4 and 1.9.5.
