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

`extract_labels_from_mst` returns `Vec<usize>`, which has already lost this
information. Hierarchy extraction must therefore also offer an output of typed
labels, built where the selection is still known. Snapshots are constructed
from that output, and the integer function derives its result from the same
one. A warm-up refresh, which selects no cluster, publishes every point as
`ClusterLabel::Noise`.

Count distinct selected identifiers with `cluster_count()`. Count live noise
points with `noise_count()`. Empty input has two zero counts. A mixed
assignment of cluster zero, noise and cluster zero has counts one and one.
Exclude tombstones from both counts. Noise has no statistics row and cannot be
a nearest cluster. A lone cluster has no nearest neighbour, so both its
`nearest_cluster` and its `separation` are absent. Zero would claim coincident
clusters, and infinity would break the rule that a reported separation is
finite.

For textual snapshot interchange, serialize noise as JSON null and clusters as
non-negative integers. In the binary checkpoint of design section 13.2, encode
each label as a one-byte tag: `0` for noise, with nothing after it, and `1` for
a cluster, followed by its identifier. Restore rejects any other tag. No
identifier is reserved, so noise stays distinct from every cluster, including
zero and the greatest identifier. Roadmap item 12.2.1 fixes the identifier's
width and byte order with the rest of the envelope. A future snapshot CLI
should display `noise` distinctly. The current batch CLI and wire format remain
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
