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
//! - A leaf cluster wins its own subtree. Any other cluster, including a root,
//!   wins only by strictly exceeding every covering set of its descendants.
//!   A tie keeps the descendants.
//!
//! Every cover is enumerated, so the domain stays at six points. The weights
//! are zero, a subnormal, and powers of two. Their finite reciprocals and sums
//! are exact, so scores compare bit for bit.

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

/// One cluster derived from the input edges alone.
struct Expected {
    points: Points,
    /// Level at which each point leaves, whether alone or in a child.
    leaves: Vec<(usize, f32)>,
    birth: f32,
    children: Vec<Self>,
}

impl Expected {
    /// Follow one cluster down from `birth` until it splits or disperses.
    ///
    /// `edges` must span `points` and be sorted by weight and endpoints.
    fn grow(points: Points, mut edges: Vec<Edge>, birth: f32, minimum: usize) -> Self {
        let mut cluster = Self {
            points: points.clone(),
            leaves: Vec::new(),
            birth,
            children: Vec::new(),
        };
        let mut remaining = points;
        while let Some((left, _, weight)) = edges.pop() {
            let level = weight.recip();
            let near = reachable(left, &edges);
            let far: Points = remaining.difference(&near).copied().collect();
            let (large, small): (Vec<_>, Vec<_>) = [near, far]
                .into_iter()
                .partition(|side| side.len() >= minimum);
            cluster
                .leaves
                .extend(small.into_iter().flatten().map(|point| (point, level)));
            if let [side] = large.as_slice() {
                edges.retain(|(end, _, _)| side.contains(end));
                remaining.clone_from(side);
                continue;
            }
            for side in large {
                cluster
                    .leaves
                    .extend(side.iter().map(|&point| (point, level)));
                let inner = within(&edges, &side);
                let child = Self::grow(side, inner, level, minimum);
                cluster.children.push(child);
            }
            return cluster;
        }
        cluster
            .leaves
            .extend(remaining.into_iter().map(|point| (point, f32::INFINITY)));
        cluster
    }

    /// Sum the lifetimes of the cluster's points.
    #[expect(
        clippy::float_arithmetic,
        reason = "the score is defined as a sum of floating-point lifetimes"
    )]
    fn score(&self) -> f32 {
        self.leaves
            .iter()
            .filter(|(_, level)| *level > self.birth)
            .map(|(_, level)| level - self.birth)
            .sum()
    }

    /// Enumerate the covers built only from this cluster's descendants.
    fn refinements(&self) -> Vec<Vec<&Self>> {
        if self.children.is_empty() {
            return Vec::new();
        }
        self.children
            .iter()
            .fold(vec![Vec::new()], |covers, child| {
                let mut options = child.refinements();
                options.push(vec![child]);
                covers
                    .iter()
                    .flat_map(|cover| {
                        options
                            .iter()
                            .map(move |option| [cover.as_slice(), option.as_slice()].concat())
                    })
                    .collect()
            })
    }

    /// Whether `cover` obeys the policy at this cluster and below it.
    fn accepts(&self, cover: &[&Self]) -> bool {
        let refinements = self.refinements();
        if cover.iter().any(|chosen| chosen.points == self.points) {
            return refinements.iter().all(|other| self.score() > total(other));
        }
        let below: Vec<_> = cover
            .iter()
            .copied()
            .filter(|chosen| chosen.points.is_subset(&self.points))
            .collect();
        let score = total(&below);
        score >= self.score()
            && refinements.iter().all(|other| score >= total(other))
            && self.children.iter().all(|child| child.accepts(&below))
    }

    /// Return the only cover the policy accepts.
    fn selection(&self) -> Vec<&Self> {
        let mut covers = self.refinements();
        covers.push(vec![self]);
        covers.retain(|cover| self.accepts(cover));
        assert_eq!(covers.len(), 1, "the policy must accept exactly one cover");
        covers.remove(0)
    }

    /// Describe this cluster and its descendants for comparison.
    fn summarize(&self, parent: Option<&Points>, out: &mut Vec<Summary>) {
        let mut exits: Vec<_> = self
            .leaves
            .iter()
            .filter(|(point, _)| !self.children.iter().any(|c| c.points.contains(point)))
            .map(|&(point, level)| (Points::from([point]), 1, level.to_bits()))
            .collect();
        exits.extend(self.children.iter().map(|child| {
            let size = child.points.len();
            (child.points.clone(), size, child.birth.to_bits())
        }));
        exits.sort_unstable();
        // A sum over no lifetimes is negative zero; production starts at zero.
        let score = self.score().abs().to_bits();
        out.push((self.points.clone(), parent.cloned(), score, exits));
        for child in &self.children {
            child.summarize(Some(&self.points), out);
        }
    }
}

/// Sum the scores of one cover.
fn total(cover: &[&Expected]) -> f32 {
    cover.iter().map(|cluster| cluster.score()).sum()
}

/// Collect the points connected to `start`.
fn reachable(start: usize, edges: &[Edge]) -> Points {
    let mut found = Points::from([start]);
    // Each pass adds at least one point or the set is complete.
    while let Some(&(left, right, _)) = edges
        .iter()
        .find(|(left, right, _)| found.contains(left) != found.contains(right))
    {
        found.extend([left, right]);
    }
    found
}

/// Keep the edges inside one connected set of points.
fn within(edges: &[Edge], points: &Points) -> Vec<Edge> {
    edges
        .iter()
        .copied()
        .filter(|(end, _, _)| points.contains(end))
        .collect()
}

/// Derive the eligible roots of a forest over `0..count`.
fn expected_roots(count: usize, mut edges: Vec<Edge>, minimum: usize) -> Vec<Expected> {
    edges.sort_by(|a, b| a.2.total_cmp(&b.2).then((a.0, a.1).cmp(&(b.0, b.1))));
    let components: BTreeSet<_> = (0..count).map(|point| reachable(point, &edges)).collect();
    components
        .into_iter()
        .filter(|points| points.len() >= minimum)
        .map(|points| {
            let inner = within(&edges, &points);
            Expected::grow(points, inner, 0.0, minimum)
        })
        .collect()
}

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
#[derive(Debug, Default, PartialEq)]
struct Reached {
    root_beats_children: bool,
    tie_keeps_children: bool,
    noise: bool,
}

/// Compare production with the oracle for one forest and minimum size.
fn check(count: usize, edges: &[Edge], minimum: usize, reached: &mut Reached) {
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

    let chosen: Vec<_> = roots.iter().flat_map(Expected::selection).collect();
    let expected_sets: BTreeSet<_> = chosen
        .iter()
        .map(|cluster| cluster.points.clone())
        .collect();
    let selected = select_stable_clusters(&forest).expect("selection");
    assert_eq!(selected.len(), expected_sets.len());
    let actual_sets: BTreeSet<_> = selected.iter().map(|&id| members_of(&forest, id)).collect();
    assert_eq!(
        actual_sets, expected_sets,
        "selection for {edges:?} at {minimum}"
    );

    let labels = extract_flat_labels(count, &forest).expect("labels");
    assert_eq!(labels.len(), count);
    let noise = expected_sets.len();
    let mut clustered = Points::new();
    let mut used = BTreeSet::new();
    for points in &expected_sets {
        let label = points
            .first()
            .and_then(|&point| labels.get(point))
            .expect("a selected cluster has a labelled point");
        assert!(*label < noise && used.insert(*label), "labels {labels:?}");
        let labelled: Points = (0..count)
            .filter(|&p| labels.get(p) == Some(label))
            .collect();
        assert_eq!(&labelled, points, "partition for {edges:?} at {minimum}");
        assert!(points.len() >= minimum);
        clustered.extend(points);
    }
    let unclustered: Points = (0..count)
        .filter(|point| !clustered.contains(point))
        .collect();
    assert!(unclustered.iter().all(|&p| labels.get(p) == Some(&noise)));

    reached.noise |= !unclustered.is_empty();
    for root in roots.iter().filter(|root| !root.children.is_empty()) {
        let won = expected_sets.contains(&root.points);
        reached.root_beats_children |= won;
        reached.tie_keeps_children |= !won && total(&root.selection()) <= root.score();
    }
}

/// Check every forest formed by dropping or weighting each edge of `tree`.
fn check_all(tree: &[(usize, usize)], weights: &[f32], minimum: usize) -> Reached {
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
    let mut reached = Reached::default();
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
    let every_outcome = Reached {
        root_beats_children: true,
        tie_keeps_children: true,
        noise: true,
    };
    assert_eq!(check_all(&path, &[0.0, 1.0, 2.0], 2), every_outcome);
}
