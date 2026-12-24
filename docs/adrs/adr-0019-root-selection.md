# Architectural decision record (ADR) 0019: root selection

## Status

Proposed for issue #460. This records the current algorithm and proposes
retaining it for the first release.

## Date

2026-12-24

## Context and problem statement

A connected dataset may contain one stable group. Excluding the root by
default, as in the reference HDBSCAN configuration cited in #460, would make
that outcome unavailable when the root is the only qualifying cluster. It would
also change existing labels for small datasets.

## Decision outcome

Apply the same excess-of-mass rule at every eligible root of the condensed
forest. A qualifying leaf wins. A parent wins only if its stability strictly
exceeds the total score of the selected descendants. An exact tie keeps the
descendants. A component below the minimum size supplies no cluster. With no
selected ancestor a point is noise.

Retain this behaviour without a configuration switch. An opt-out would add a
second policy across batch and session APIs without a demonstrated need for
both. Callers cannot infer a noise classification from label zero alone.

## Consequences

Adding `zebra` to the eight-word example gives the root stability 2.2 and the
descendants 2.0. All nine words belong to one genuine cluster. The eight-word
tie still gives two clusters. The regression in
`chutoro-core/tests/stability_ties.rs` checks the nine-word result through both
the hierarchy extractor and the batch pipeline. The label representation
decision in #462 must preserve the difference between this outcome and a
dataset with no eligible cluster.

## Outstanding decisions

- The maintainer must accept or reject retaining root selection without a
  configuration switch before this record becomes `Accepted`.
