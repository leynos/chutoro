# Architectural decision record (ADR) 0020: snapshot noise labels

## Status

Proposed for #462 before roadmap task 12.1.1. Depends on
[ADR 0019](adr-0019-root-selection.md).

## Date

2026-12-24

## Context and problem statement

A batch with one selected root and a batch with no qualifying cluster can both
return only the integer label zero. Counting distinct integers cannot recover
the selection. A snapshot must preserve that information when it publishes
assignments and cluster statistics together under
[ADR 0017](adr-0017-session-snapshot-publication.md).

## Decision outcome

At selection time, assign each live point either `ClusterLabel::Noise` or
`ClusterLabel::Cluster(ClusterId)`. Allocate contiguous zero-based identifiers
only to selected clusters. These identifiers belong to one snapshot; the
persistent identity in design section 13.3 is a separate `StableClusterId`. No
selected cluster means all live points are noise. A selected root covering all
points means one cluster with identifier zero and no noise. Never infer either
result from legacy labels alone.

Count distinct selected identifiers with `cluster_count()`. Count live noise
points with `noise_count()`. Empty input has two zero counts. A mixed
assignment of cluster zero, noise and cluster zero has counts one and one.
Exclude tombstones from both counts. Noise has no statistics row and cannot be
a nearest cluster. A lone cluster has no nearest neighbour.

For textual snapshot interchange, serialize noise as JSON null and clusters as
non-negative integers. Session checkpoints use the binary envelope in design
section 13.2, and roadmap item 12.2 defines their label encoding. That encoding
must also keep noise distinct from every cluster. A future snapshot CLI should
display `noise` distinctly. The current batch CLI and wire format remain
unchanged.

## Options considered

A reserved integer risks collision and encourages counting noise as a cluster.
A parallel mask can lose alignment with assignments. An optional identifier is
compact but makes missing data and deliberate noise difficult to distinguish at
call sites. The enum gives each case a domain name.

## Consequences

Keep the beta batch API, including its count and validation rules. In a
separately versioned breaking migration, change `ClusteringResult` and
`try_from_assignments` to consume typed labels. Check contiguity over genuine
identifiers only. Return `NonContiguousClusterIds` for gaps among them and
accept all-noise input. Migrate the CLI and serialized schema together and
update the users' guide section “Read noise labels” in that release. Legacy
integer consumers need an explicit conversion using the selected cluster count
retained by the producer.

## Outstanding decisions

- The maintainer must accept or reject this representation before roadmap task
  12.1.1 starts. Acceptance also depends on ADR 0019.
