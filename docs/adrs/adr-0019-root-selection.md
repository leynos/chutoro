# Architectural decision record (ADR) 0019: root selection

## Status

Accepted on 2026-12-25 for issue #460.

## Date

2026-12-25

## Context and problem statement

Excess-of-mass selection compares each cluster with its children. The root of a
connected dataset is the dataset itself. Its lifetime starts at zero, so the
score favours it, and on small inputs a single outlier can tip the choice
towards one cluster. Adding `zebra` to two four-word families gives the root a
stability of 2.2 against 2.0 for the families.

Until this record, Chutoro let that root compete, and labelled every point as a
member when it won. The FISHDBC reference implementation[^1], `hdbscan`[^2] and
scikit-learn[^3] all exclude the root unless the caller sets
`allow_single_cluster`. When it is set, they still report points that leave the
root early as noise.

## Decision outcome

- Exclude the root that covers the whole dataset by default. Selection starts at
  its children. `with_allow_single_cluster(true)` on `ChutoroBuilder` or
  `HierarchyConfig` lets it compete, for batch runs and sessions alike. The
  command line offers the same choice as `--allow-single-cluster`.
- If no other cluster qualifies, every point is noise.
- When the dataset forms several components of at least `min_cluster_size`
  points, no root covers it. Each component root then competes like any other
  cluster under either setting, and keeps all its points when selected.
- When the whole-dataset root is selected, points that leave it before its last
  event are noise. The last event is its split into child clusters, or its end
  if it never splits.

The tie rule is unchanged: a parent wins only if its stability strictly exceeds
the total of its selected descendants.

## Options considered

- **Keep the root eligible, without a switch.** This finds a single group
  without configuration, but differs from every implementation compared and
  merges separate groups in small datasets.
- **Keep the root eligible, with an opt-out.** This leaves the surprising result
  as the default.
- **Exclude the root, with an opt-in.** Chosen.

## Consequences

- The nine-word example gives the two families and marks `zebra` as noise. On
  request it gives one cluster of eight words, and `zebra` is still noise. Both
  results are pinned for batch runs, sessions and direct label extraction in
  `chutoro-core/tests/stability_ties.rs`.
- A dataset that is one group is reported as noise, or as the denser parts
  within it, unless the caller sets the option.
- With the option set, a small group without child clusters can lose many points
  to noise, because only the points that stay to the end belong to it. The
  implementations compared behave in the same way.
- This changes default labels. The migration guide records the change.
- All-noise results become more common, and share the integer label zero with a
  single cluster. Typed noise labels, tracked in
  [issue #462](https://github.com/leynos/chutoro/issues/462), keep them apart.

## Addendum — 2026-12-25

[ADR 0020](adr-0020-snapshot-noise-labels.md) resolves issue #462. It defines
the typed noise labels that will keep an all-noise result apart from a single
cluster in planned snapshots. The batch API still returns the shared label
zero. The decision above is unchanged.

[^1]: [`FISHDBC.cluster`](https://github.com/matteodellamico/flexible-clustering/blob/master/flexible_clustering/fishdbc.py)

[^2]: [Allowing a single cluster](https://hdbscan.readthedocs.io/en/latest/parameter_selection.html#allowing-a-single-cluster)

[^3]: [`sklearn.cluster.HDBSCAN`](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
