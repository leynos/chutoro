//! Verus proof that cluster selection attains the greatest antichain score.
//!
//! This file models the recurrence in `select_stable_clusters_inner`, in
//! `chutoro-core/src/hierarchy/single_linkage/mod.rs`. For a condensed tree of
//! any shape, it proves that the selected clusters form an antichain and that
//! no other antichain scores more. It proves the same for any list of sibling
//! candidates, which is where `select_stable_clusters` starts.
//!
//! The model is not compiled into `chutoro-core`, and the proof is not a
//! refinement of the Rust selector. It leaves addition abstract and assumes
//! only that it is monotone, so it does not prove that property for `f32`.
//! The `oracle` and `property` test modules beside the selector connect the
//! two on small forests. Run the proof with `make verus`.

use vstd::prelude::*;

fn main() {}

verus! {

/// A stability or score, as its position in the order of `[0, +inf]`.
///
/// The bit patterns of non-negative, non-NaN `f32` values ascend with the
/// values, so they embed in `nat` with zero at `0`. Only order and addition
/// matter to selection, so the proof leaves addition abstract.
pub type Score = nat;

/// Addition as production rounds it.
pub type Add = spec_fn(Score, Score) -> Score;

/// A condensed cluster and its children.
pub enum Cluster {
    Node { stability: Score, children: Box<Clusters> },
}

/// Sibling clusters in child order, with the last child outermost.
pub enum Clusters {
    Empty,
    Then { before: Box<Clusters>, last: Box<Cluster> },
}

/// An antichain below one cluster: the cluster alone, or a part per child.
///
/// The empty antichain takes the empty part from every child.
pub enum Antichain {
    Itself,
    Below { parts: Box<Antichains> },
}

/// One antichain per sibling, in the same order as `Clusters`.
pub enum Antichains {
    Empty,
    Then { before: Box<Antichains>, last: Box<Antichain> },
}

/// Addition does not decrease when either operand increases.
pub open spec fn is_monotone(add: Add) -> bool {
    forall|a: Score, b: Score, c: Score, d: Score|
        a <= c && b <= d ==> #[trigger] add(a, b) <= #[trigger] add(c, d)
}

/// Whether `chosen` is an antichain of the subtree of `cluster`.
pub open spec fn fits(chosen: Antichain, cluster: Cluster) -> bool
    decreases cluster,
{
    match (chosen, cluster) {
        (Antichain::Itself, _) => true,
        (Antichain::Below { parts }, Cluster::Node { children, .. }) => all_fit(*parts, *children),
    }
}

/// Whether each part is an antichain of the matching sibling.
pub open spec fn all_fit(parts: Antichains, clusters: Clusters) -> bool
    decreases clusters,
{
    match (parts, clusters) {
        (Antichains::Empty, Clusters::Empty) => true,
        (
            Antichains::Then { before: parts_before, last: part },
            Clusters::Then { before, last },
        ) => all_fit(*parts_before, *before) && fits(*part, *last),
        _ => false,
    }
}

/// Score an antichain, adding the children's scores in child order.
pub open spec fn score(chosen: Antichain, cluster: Cluster, add: Add) -> Score
    decreases cluster,
{
    match (chosen, cluster) {
        (Antichain::Itself, Cluster::Node { stability, .. }) => stability,
        (Antichain::Below { parts }, Cluster::Node { children, .. }) =>
            total_score(*parts, *children, add),
    }
}

/// Accumulate the parts' scores from zero.
pub open spec fn total_score(parts: Antichains, clusters: Clusters, add: Add) -> Score
    decreases clusters,
{
    match (parts, clusters) {
        (
            Antichains::Then { before: parts_before, last: part },
            Clusters::Then { before, last },
        ) => add(total_score(*parts_before, *before, add), score(*part, *last, add)),
        _ => 0,
    }
}

/// Mirrors the choice in `select_stable_clusters_inner`.
///
/// A childless cluster is selected. Any other cluster is selected only when
/// its stability strictly exceeds its children's accumulated value.
pub open spec fn selects_itself(cluster: Cluster, add: Add) -> bool
    decreases cluster, 0nat,
{
    match cluster {
        Cluster::Node { stability, children } =>
            *children is Empty || stability > total_value(*children, add),
    }
}

/// The value production returns for a cluster.
pub open spec fn value(cluster: Cluster, add: Add) -> Score
    decreases cluster, 1nat,
{
    match cluster {
        Cluster::Node { stability, children } =>
            if selects_itself(cluster, add) { stability } else { total_value(*children, add) },
    }
}

/// Accumulate the children's returned values from zero.
pub open spec fn total_value(clusters: Clusters, add: Add) -> Score
    decreases clusters,
{
    match clusters {
        Clusters::Empty => 0,
        Clusters::Then { before, last } => add(total_value(*before, add), value(*last, add)),
    }
}

/// The antichain production selects in a cluster's subtree.
pub open spec fn selection(cluster: Cluster, add: Add) -> Antichain
    decreases cluster,
{
    match cluster {
        Cluster::Node { children, .. } =>
            if selects_itself(cluster, add) {
                Antichain::Itself
            } else {
                Antichain::Below { parts: Box::new(selections(*children, add)) }
            },
    }
}

/// The antichains production selects among siblings.
pub open spec fn selections(clusters: Clusters, add: Add) -> Antichains
    decreases clusters,
{
    match clusters {
        Clusters::Empty => Antichains::Empty,
        Clusters::Then { before, last } => Antichains::Then {
            before: Box::new(selections(*before, add)),
            last: Box::new(selection(*last, add)),
        },
    }
}

/// Proves no antichain scores more than the returned value.
pub proof fn lemma_value_bounds_every_antichain(chosen: Antichain, cluster: Cluster, add: Add)
    requires
        is_monotone(add),
        fits(chosen, cluster),
    ensures
        score(chosen, cluster, add) <= value(cluster, add),
    decreases cluster,
{
    match (chosen, cluster) {
        (Antichain::Itself, _) => {},
        (Antichain::Below { parts }, Cluster::Node { children, .. }) => {
            lemma_total_bounds_every_part(*parts, *children, add);
        },
    }
}

/// Proves the accumulated value bounds every combination of parts.
pub proof fn lemma_total_bounds_every_part(parts: Antichains, clusters: Clusters, add: Add)
    requires
        is_monotone(add),
        all_fit(parts, clusters),
    ensures
        total_score(parts, clusters, add) <= total_value(clusters, add),
    decreases clusters,
{
    match (parts, clusters) {
        (
            Antichains::Then { before: parts_before, last: part },
            Clusters::Then { before, last },
        ) => {
            lemma_total_bounds_every_part(*parts_before, *before, add);
            lemma_value_bounds_every_antichain(*part, *last, add);
        },
        _ => {},
    }
}

/// Proves the selection is an antichain that attains the returned value.
pub proof fn lemma_selection_attains_value(cluster: Cluster, add: Add)
    ensures
        fits(selection(cluster, add), cluster),
        score(selection(cluster, add), cluster, add) == value(cluster, add),
    decreases cluster,
{
    match cluster {
        Cluster::Node { children, .. } => {
            lemma_selections_attain_total(*children, add);
        },
    }
}

/// Proves the siblings' selections attain their accumulated value.
pub proof fn lemma_selections_attain_total(clusters: Clusters, add: Add)
    ensures
        all_fit(selections(clusters, add), clusters),
        total_score(selections(clusters, add), clusters, add) == total_value(clusters, add),
    decreases clusters,
{
    match clusters {
        Clusters::Empty => {},
        Clusters::Then { before, last } => {
            lemma_selections_attain_total(*before, add);
            lemma_selection_attains_value(*last, add);
        },
    }
}

/// Proves the selected clusters have the greatest score of any antichain.
pub proof fn lemma_selection_is_maximal(chosen: Antichain, cluster: Cluster, add: Add)
    requires
        is_monotone(add),
        fits(chosen, cluster),
    ensures
        fits(selection(cluster, add), cluster),
        score(chosen, cluster, add) <= score(selection(cluster, add), cluster, add),
{
    lemma_value_bounds_every_antichain(chosen, cluster, add);
    lemma_selection_attains_value(cluster, add);
}

/// Proves the same claim when selection starts at several siblings.
///
/// `select_stable_clusters` starts at the component roots, or at the children
/// of a whole-dataset root that may not compete. The candidates are then
/// `clusters`, and no combination of their antichains scores more.
pub proof fn lemma_candidate_selections_are_maximal(
    chosen: Antichains,
    clusters: Clusters,
    add: Add,
)
    requires
        is_monotone(add),
        all_fit(chosen, clusters),
    ensures
        all_fit(selections(clusters, add), clusters),
        total_score(chosen, clusters, add)
            <= total_score(selections(clusters, add), clusters, add),
{
    lemma_total_bounds_every_part(chosen, clusters, add);
    lemma_selections_attain_total(clusters, add);
}

}
