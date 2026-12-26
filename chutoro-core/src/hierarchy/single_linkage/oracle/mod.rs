//! Independent hierarchy oracle for tiny weighted forests.
//!
//! Production merges sorted edges upwards into a dendrogram, condenses it, and
//! selects clusters with a recurrence. The oracle starts from the input edges
//! instead and works downwards: it removes the heaviest edge, separates the
//! points by reachability, and scores each cluster as the sum of its points'
//! lifetimes. It shares no hierarchy, score or selection code with production.
//!
//! Selection follows the documented policy:
//!
//! - A component root is eligible when it meets the minimum size. A smaller
//!   component supplies no cluster and its points are noise.
//! - A sole eligible root stands for the whole dataset. It competes only when
//!   a single cluster is allowed; otherwise selection starts at its children.
//!   When it wins, points that leave before its last event are noise.
//! - A leaf cluster wins its own subtree. Any other cluster, including a root,
//!   wins only by strictly exceeding every covering set of its descendants.
//!   A tie keeps the descendants.
//!
//! Every cover is enumerated, so the domain stays at six points. The weights
//! are zero, a subnormal, and powers of two. Their finite reciprocals and sums
//! are exact, so scores compare bit for bit.

mod expected;

use self::expected::{Expected, expected_roots, total};
use super::{CondensedEvent, CondensedForest, extract_flat_labels, select_stable_clusters};
use crate::{CandidateEdge, EdgeHarvest, parallel_kruskal};
use rstest::rstest;
use std::{collections::BTreeSet, num::NonZeroUsize};

type Points = BTreeSet<usize>;
type Edge = (usize, usize, f32);
/// The points that leave together, their recorded size and their level's bits.
type Exit = (Points, usize, u32);
/// A cluster's members, parent members, score bits and exits.
type Summary = (Points, Option<Points>, u32, Vec<Exit>);

/// Describe every production cluster from its recorded events.
fn production_summary(forest: &CondensedForest) -> Vec<Summary> {
    let members: Vec<_> = (0..forest.clusters.len())
        .map(|id| members_of(forest, id))
        .collect();
    forest
        .clusters
        .iter()
        .zip(&members)
        .map(|(cluster, points)| {
            let mut exits: Vec<_> = cluster
                .events
                .iter()
                .map(|event| match *event {
                    CondensedEvent::Point { index, lambda } => {
                        (Points::from([index]), 1, lambda.to_bits())
                    }
                    CondensedEvent::ChildCluster {
                        cluster: child,
                        lambda,
                        size,
                    } => (members_of(forest, child), size, lambda.to_bits()),
                })
                .collect();
            exits.sort_unstable();
            let parent = cluster.parent.and_then(|id| members.get(id)).cloned();
            (points.clone(), parent, cluster.stability.to_bits(), exits)
        })
        .collect()
}

/// Collect the points a production cluster emits, directly or in a child.
fn members_of(forest: &CondensedForest, id: usize) -> Points {
    let cluster = forest.clusters.get(id).expect("cluster identifier");
    cluster
        .events
        .iter()
        .flat_map(|event| match *event {
            CondensedEvent::Point { index, .. } => Points::from([index]),
            CondensedEvent::ChildCluster { cluster: child, .. } => members_of(forest, child),
        })
        .collect()
}

/// Selection outcomes the domain must reach for the comparison to mean much.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Outcome {
    RootBeatsChildren,
    TieKeepsChildren,
    Noise,
    /// The whole-dataset root would win, but the default excludes it.
    ExcludedRootWouldWin,
    /// A selected whole-dataset root leaves an early point as noise.
    EarlyPointIsNoise,
}

/// Compare production with the oracle for one forest and minimum size.
fn check(count: usize, edges: &[Edge], minimum: usize, reached: &mut BTreeSet<Outcome>) {
    let candidates = edges
        .iter()
        .zip(0..)
        .map(|(&(left, right, weight), order)| CandidateEdge::new(left, right, weight, order))
        .collect();
    let tree = parallel_kruskal(count, &EdgeHarvest::from_unsorted(candidates)).expect("forest");
    let size = NonZeroUsize::new(minimum).expect("positive");
    let forest = CondensedForest::from_mst(count, tree.edges(), size).expect("condensation");
    let roots = expected_roots(count, edges.to_vec(), minimum);

    let mut expected = Vec::new();
    for root in &roots {
        root.summarize(None, &mut expected);
    }
    let mut actual = production_summary(&forest);
    expected.sort_unstable();
    actual.sort_unstable();
    assert_eq!(actual, expected, "hierarchy for {edges:?} at {minimum}");

    let case = Case {
        count,
        forest: &forest,
        roots: &roots,
    };
    for allow_single_cluster in [false, true] {
        check_selection(&case, allow_single_cluster, reached);
    }
}

/// One forest as production built it and as the oracle expects it.
struct Case<'a> {
    count: usize,
    forest: &'a CondensedForest,
    roots: &'a [Expected],
}

impl Case<'_> {
    /// A sole eligible root, which stands for the whole dataset.
    fn whole(&self) -> Option<&Expected> {
        match self.roots {
            [root] => Some(root),
            _ => None,
        }
    }

    /// The clusters the policy selects, one cover per eligible candidate.
    fn chosen(&self, allow_single_cluster: bool) -> Vec<&Expected> {
        let candidates = match self.whole() {
            Some(root) if !allow_single_cluster => root.children.as_slice(),
            _ => self.roots,
        };
        candidates.iter().flat_map(Expected::selection).collect()
    }

    /// The points that a selected cluster labels.
    fn labelled_by(&self, cluster: &Expected) -> Points {
        if self
            .whole()
            .is_some_and(|root| root.points == cluster.points)
        {
            cluster.last_to_leave()
        } else {
            cluster.points.clone()
        }
    }
}

/// Compare the selected clusters and labels under one root policy.
fn check_selection(case: &Case<'_>, allow_single_cluster: bool, reached: &mut BTreeSet<Outcome>) {
    let forest = case.forest;
    let chosen = case.chosen(allow_single_cluster);
    let expected_sets: BTreeSet<_> = chosen.iter().map(|c| c.points.clone()).collect();
    let selected = select_stable_clusters(forest, allow_single_cluster).expect("selection");
    assert_eq!(selected.len(), expected_sets.len());
    let actual_sets: BTreeSet<_> = selected.iter().map(|&id| members_of(forest, id)).collect();
    assert_eq!(actual_sets, expected_sets, "selection for {forest:?}");

    let labels = extract_flat_labels(case.count, forest, allow_single_cluster).expect("labels");
    assert_eq!(labels.len(), case.count);
    let groups: Vec<_> = chosen
        .iter()
        .map(|cluster| case.labelled_by(cluster))
        .collect();
    if check_labels(&labels, &groups) {
        reached.insert(Outcome::Noise);
    }
    if chosen
        .iter()
        .zip(&groups)
        .any(|(cluster, group)| cluster.points != *group)
    {
        reached.insert(Outcome::EarlyPointIsNoise);
    }
    let is_excluded = case.whole().is_some() && !allow_single_cluster;
    reached.extend(
        case.roots
            .iter()
            .filter_map(|root| root_outcome(root, is_excluded)),
    );
}

/// Require one label per group and the last label for noise, if there is any.
fn check_labels(labels: &[usize], groups: &[Points]) -> bool {
    let with_label = |wanted: usize| -> Points {
        (0..)
            .zip(labels)
            .filter_map(|(point, label)| (*label == wanted).then_some(point))
            .collect()
    };
    let expected: BTreeSet<_> = groups.iter().cloned().collect();
    let actual: BTreeSet<_> = (0..groups.len()).map(with_label).collect();
    assert_eq!(actual, expected, "partition {labels:?}");
    assert!(
        labels.iter().all(|label| *label <= groups.len()),
        "labels {labels:?}"
    );
    labels.contains(&groups.len())
}

/// Report how one root's own score decided its subtree.
fn root_outcome(root: &Expected, is_excluded: bool) -> Option<Outcome> {
    if root.children.is_empty() {
        return None;
    }
    let covers = root.selection();
    let wins = covers.iter().any(|cluster| cluster.points == root.points);
    match (wins, is_excluded) {
        (true, true) => Some(Outcome::ExcludedRootWouldWin),
        (true, false) => Some(Outcome::RootBeatsChildren),
        (false, false) if total(&covers) <= root.score() => Some(Outcome::TieKeepsChildren),
        (false, _) => None,
    }
}

/// Check every forest formed by dropping or weighting each edge of `tree`.
fn check_all(tree: &[(usize, usize)], weights: &[f32], minimum: usize) -> BTreeSet<Outcome> {
    let choices: Vec<_> = weights.iter().copied().map(Some).chain([None]).collect();
    let forests = tree
        .iter()
        .fold(vec![Vec::new()], |forests, &(left, right)| {
            forests
                .iter()
                .flat_map(|edges: &Vec<Edge>| {
                    choices.iter().map(move |weight| {
                        let added = weight.map(|value| (left, right, value));
                        edges.iter().copied().chain(added).collect()
                    })
                })
                .collect()
        });
    let mut reached = BTreeSet::new();
    for edges in &forests {
        check(tree.len() + 1, edges, minimum, &mut reached);
    }
    reached
}

/// The tree reported in #399, with zero, subnormal and repeated weights.
#[rstest]
fn four_node_forests_match_independent_hierarchy(#[values(1, 2, 3)] minimum: usize) {
    let weights = [0.0, f32::from_bits(1), 1.0, 2.0];
    check_all(&[(0, 3), (1, 2), (2, 3)], &weights, minimum);
}

/// Six points are the fewest that split twice at a minimum size of two.
#[rstest]
#[case::path(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])]
#[case::star(&[(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)])]
#[case::branched(&[(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)])]
fn six_node_forests_match_independent_hierarchy(
    #[case] tree: &[(usize, usize)],
    #[values(1, 2, 3)] minimum: usize,
) {
    check_all(tree, &[0.0, 1.0, 2.0], minimum);
}

/// Without these outcomes, agreement would say little about the policy.
#[test]
fn six_node_paths_reach_every_selection_outcome() {
    let path = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
    let every_outcome = BTreeSet::from([
        Outcome::RootBeatsChildren,
        Outcome::TieKeepsChildren,
        Outcome::Noise,
        Outcome::ExcludedRootWouldWin,
        Outcome::EarlyPointIsNoise,
    ]);
    assert_eq!(check_all(&path, &[0.0, 1.0, 2.0], 2), every_outcome);
}
