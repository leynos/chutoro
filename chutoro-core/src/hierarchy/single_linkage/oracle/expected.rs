//! Hierarchy and selection derived from the input edges alone.
//!
//! This is the independent half of the oracle. The parent module compares it
//! with production, so nothing here may call production hierarchy, score or
//! selection code. It grows each cluster downwards by removing its heaviest
//! edges, then accepts the one cover that the documented policy allows.

use std::collections::BTreeSet;

use super::{Edge, Points, Summary};

/// One cluster derived from the input edges alone.
pub(super) struct Expected {
    pub(super) points: Points,
    /// Level at which each point leaves, whether alone or in a child.
    leaves: Vec<(usize, f32)>,
    birth: f32,
    pub(super) children: Vec<Self>,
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
    pub(super) fn score(&self) -> f32 {
        self.leaves
            .iter()
            .filter(|(_, level)| *level > self.birth)
            .map(|(_, level)| level - self.birth)
            .sum()
    }

    /// Points that stay until this cluster's last event.
    pub(super) fn last_to_leave(&self) -> Points {
        let last = self.leaves.iter().map(|leave| leave.1).fold(0.0, f32::max);
        self.leaves
            .iter()
            .filter(|(_, level)| *level >= last)
            .map(|(point, _)| *point)
            .collect()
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
    pub(super) fn selection(&self) -> Vec<&Self> {
        let mut covers = self.refinements();
        covers.push(vec![self]);
        covers.retain(|cover| self.accepts(cover));
        assert_eq!(covers.len(), 1, "the policy must accept exactly one cover");
        covers.remove(0)
    }

    /// Describe this cluster and its descendants for comparison.
    pub(super) fn summarize(&self, parent: Option<&Points>, out: &mut Vec<Summary>) {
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
pub(super) fn total(cover: &[&Expected]) -> f32 {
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
pub(super) fn expected_roots(count: usize, mut edges: Vec<Edge>, minimum: usize) -> Vec<Expected> {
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
