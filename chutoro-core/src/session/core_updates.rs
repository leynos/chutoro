//! Neighbour collection for incremental core-distance recomputation.
//!
//! `recompute_core_distances` decides *when* core distances are recomputed;
//! this module performs the searches that supply them. Each helper owns one
//! stage of that work — the newly inserted points, the existing points their
//! arrival disturbs, and the core-distance extraction over each — so the
//! driver reads as a sequence of stages rather than three nested loops.
//!
//! Searches run on the caller's Rayon pool through the shared ordered
//! collection seam. Every point in a stage is searched even when an earlier one
//! fails, and the error reported for a stage belongs to its lowest failing
//! index. Nothing in this module writes session state: the caller applies the
//! collected values only after every stage has succeeded.

use std::num::NonZeroUsize;

use rayon::prelude::*;

use super::ClusteringSession;
use crate::{
    DataSource, Neighbour, Result, core_distance::core_distance_from_neighbours,
    ordered_results::collect_ordered_results,
};

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Searches the non-self neighbours of every newly inserted point.
    ///
    /// The returned vector has one entry per entry in `new_indices`, in the
    /// same order, so the caller can derive the existing points to revisit from
    /// those lists. When several searches fail, the reported error belongs to
    /// the lowest failing position in `new_indices`.
    pub(super) fn new_point_neighbour_lists(
        &self,
        new_indices: &[usize],
        ef: NonZeroUsize,
    ) -> Result<Vec<Vec<Neighbour>>> {
        collect_ordered_results(
            new_indices
                .par_iter()
                .map(|&point| self.search_non_self_neighbours(point, ef)),
        )
    }

    /// Derives the core distance of each newly inserted point.
    ///
    /// The neighbour lists are consumed by reference: their slices have already
    /// been used to choose the existing points to revisit.
    pub(super) fn new_point_core_distances(
        &self,
        new_indices: &[usize],
        neighbour_lists: &[Vec<Neighbour>],
    ) -> Vec<(usize, f32)> {
        let min_cluster_size = self.config.min_cluster_size();
        new_indices
            .iter()
            .copied()
            .zip(neighbour_lists)
            .map(|(point, neighbours)| {
                (
                    point,
                    core_distance_from_neighbours(neighbours, min_cluster_size),
                )
            })
            .collect()
    }

    /// Recomputes the core distance of each existing point the insert disturbed.
    ///
    /// The search is repeated rather than reused because an existing point's
    /// neighbour list was not collected by this pass. Results keep
    /// `existing_targets` order, and the reported error belongs to the lowest
    /// failing position in that slice.
    pub(super) fn existing_point_core_distances(
        &self,
        existing_targets: &[usize],
        ef: NonZeroUsize,
    ) -> Result<Vec<(usize, f32)>> {
        let min_cluster_size = self.config.min_cluster_size();
        collect_ordered_results(existing_targets.par_iter().map(|&point| {
            let neighbours = self.search_non_self_neighbours(point, ef)?;
            Ok((
                point,
                core_distance_from_neighbours(&neighbours, min_cluster_size),
            ))
        }))
    }
}
