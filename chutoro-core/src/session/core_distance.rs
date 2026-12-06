//! Pure core-distance helpers for incremental clustering sessions.
//!
//! The helpers in this module make the session-specific decisions for
//! core-distance computation without knowing how HNSW searches are executed.
//! Adapter code is responsible for obtaining sorted neighbour lists and
//! filtering out the query point before calling these functions. The selection
//! rule itself is shared with the batch path and lives in
//! [`crate::core_distance`].

use std::{collections::BTreeSet, num::NonZeroUsize};

use rayon::prelude::*;
use tracing::{instrument, warn};

use super::ClusteringSession;
use crate::{
    DataSource, Neighbour, Result, core_distance::core_distance_from_neighbours,
    ordered_results::collect_ordered_outcomes,
};

/// Computes the HNSW `ef` used for core-distance neighbour searches.
///
/// This mirrors the batch path's
/// `max(min_cluster_size + 1, ef_construction).min(point_count)` rule.
pub(super) fn effective_ef(
    min_cluster_size: NonZeroUsize,
    ef_construction: NonZeroUsize,
    point_count: NonZeroUsize,
) -> NonZeroUsize {
    let desired = min_cluster_size
        .get()
        .saturating_add(1)
        .max(ef_construction.get())
        .min(point_count.get());
    NonZeroUsize::new(desired).unwrap_or(point_count)
}

/// Computes existing points touched by newly-inserted points.
///
/// The returned vector is sorted, deduplicated, and excludes every source
/// index present in `new_indices`.
pub(super) fn recompute_targets(
    new_indices: &[usize],
    neighbour_lists: &[&[Neighbour]],
) -> Vec<usize> {
    let new = new_indices.iter().copied().collect::<BTreeSet<_>>();
    neighbour_lists
        .iter()
        .flat_map(|neighbours| neighbours.iter().map(|neighbour| neighbour.id))
        .filter(|index| !new.contains(index))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

impl<D: DataSource + Send + Sync> ClusteringSession<D> {
    /// Mark `index` dirty and grow core-distance storage when needed.
    pub(super) fn mark_core_distance_dirty(&mut self, index: usize) {
        let len = index.saturating_add(1);
        if self.core_distances.len() < len {
            self.core_distances.resize(len, f32::INFINITY);
            self.dirty_core_distances.resize(len, false);
        }
        if let Some(core_distance) = self.core_distances.get_mut(index) {
            *core_distance = f32::INFINITY;
        }
        if let Some(is_dirty) = self.dirty_core_distances.get_mut(index) {
            *is_dirty = true;
        }
    }

    /// Iterate the slots that have been inserted or remain dirty.
    fn inserted_core_distance_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.core_distances
            .iter()
            .zip(&self.dirty_core_distances)
            .enumerate()
            .filter_map(|(index, (distance, is_dirty))| {
                (*is_dirty || distance.is_finite()).then_some(index)
            })
    }

    /// Collect the core-distance slots that require recomputation.
    fn dirty_core_distance_indices(&self) -> Vec<usize> {
        self.dirty_core_distances
            .iter()
            .enumerate()
            .filter_map(|(index, is_dirty)| is_dirty.then_some(index))
            .collect()
    }

    /// Derive the HNSW search width used for core-distance recomputation.
    fn core_distance_ef(&self) -> Option<NonZeroUsize> {
        let point_count = NonZeroUsize::new(self.point_count())?;
        let ef_construction = NonZeroUsize::new(self.config.hnsw_params().ef_construction())?;
        Some(effective_ef(
            self.config.min_cluster_size(),
            ef_construction,
            point_count,
        ))
    }

    /// Search for `point`'s neighbours while excluding the point itself.
    pub(super) fn search_non_self_neighbours(
        &self,
        point: usize,
        ef: NonZeroUsize,
    ) -> Result<Vec<Neighbour>> {
        #[cfg(feature = "metrics")]
        metrics::counter!("chutoro.session.core_distance.queries_total").increment(1);

        let neighbours = self
            .index
            .search(self.source.as_ref(), point, ef)
            .map_err(|error| {
                let chutoro_error = self.map_hnsw_error(error);
                warn!(
                    point,
                    error = ?chutoro_error,
                    "core-distance recompute failed during HNSW search"
                );
                #[cfg(feature = "metrics")]
                metrics::counter!(
                    "chutoro.session.core_distance.errors_total",
                    "reason" => core_distance_error_reason(&chutoro_error)
                )
                .increment(1);
                chutoro_error
            })?;
        Ok(neighbours
            .into_iter()
            .filter(|neighbour| neighbour.id != point)
            .collect())
    }

    /// Store a recomputed core distance and clear its dirty flag.
    fn write_core_distance_value(&mut self, point: usize, core: f32) {
        if let Some(core_distance) = self.core_distances.get_mut(point) {
            *core_distance = core;
        }
        if let Some(is_dirty) = self.dirty_core_distances.get_mut(point) {
            *is_dirty = false;
        }
    }

    /// Recomputes dirty and touched core distances.
    ///
    /// Newly appended points are always recomputed. Existing points are
    /// recomputed when they appear in a newly appended point's non-self
    /// neighbour list, which is the cheap incremental approximation used by
    /// roadmap item 11.1.4.
    ///
    /// Searches run on the caller's Rayon pool. The new points and the existing
    /// points their arrival disturbs are searched as two ordered stages, and no
    /// session state is written until both stages succeed. A failure therefore
    /// leaves every dirty cell dirty, so a retry recomputes the whole pass. The
    /// reported error belongs to the lowest failing position in the stage that
    /// failed: new points take precedence over touched existing points, which
    /// is the order the former serial loop inspected them in.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// # use std::sync::Arc;
    /// # use chutoro_core::{
    /// #     ChutoroBuilder, ChutoroError, DataSource, DataSourceError,
    /// #     MetricDescriptor,
    /// # };
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
    /// # }
    /// # fn main() -> Result<(), ChutoroError> {
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 10.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(1)
    ///     .build_session(source)?;
    ///
    /// session.append(&[0, 1, 2])?;
    /// assert_eq!(session.core_distance(2), None);
    ///
    /// session.recompute_core_distances()?;
    /// assert!(session.core_distance(2).is_some());
    ///
    /// session.append(&[3])?;
    /// session.recompute_core_distances()?;
    /// assert!(session.core_distance(3).is_some());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::ChutoroError::DataSource`] when the backing source
    /// rejects a distance query. Returns
    /// [`crate::ChutoroError::CpuHnswFailure`] when HNSW search reports a
    /// structural failure.
    #[instrument(skip(self), level = "debug")]
    pub fn recompute_core_distances(&mut self) -> Result<()> {
        #[cfg(feature = "metrics")]
        let t0 = self.clock.now();

        let new_indices = self.dirty_core_distance_indices();
        if new_indices.is_empty() {
            #[cfg(feature = "metrics")]
            {
                metrics::histogram!("chutoro.session.core_distance.touched_existing_per_recompute")
                    .record(0.0);
                metrics::histogram!("chutoro.session.core_distance.recompute_seconds")
                    .record(self.clock.now().duration_since(t0).as_secs_f64());
            }
            return Ok(());
        }

        #[cfg(feature = "metrics")]
        metrics::counter!("chutoro.session.core_distance.appends_left_dirty_total").increment(1);

        let Some(ef) = self.core_distance_ef() else {
            return Ok(());
        };

        let neighbour_lists = self.new_point_neighbour_lists(&new_indices, ef)?;

        let neighbour_slices = neighbour_lists
            .iter()
            .map(Vec::as_slice)
            .collect::<Vec<_>>();
        let existing_targets = recompute_targets(&new_indices, &neighbour_slices);

        #[cfg(feature = "metrics")]
        metrics::histogram!("chutoro.session.core_distance.touched_existing_per_recompute").record(
            u32::try_from(existing_targets.len()).map_or_else(|_| f64::from(u32::MAX), f64::from),
        );

        #[cfg(feature = "metrics")]
        let recomputed_existing = existing_targets.len();
        let mut pending_updates = self.new_point_core_distances(&new_indices, &neighbour_lists);
        pending_updates.extend(self.existing_point_core_distances(&existing_targets, ef)?);

        for (point, core) in pending_updates {
            self.write_core_distance_value(point, core);
        }

        #[cfg(feature = "metrics")]
        for _ in 0..recomputed_existing {
            metrics::counter!("chutoro.session.core_distance.recomputed_existing").increment(1);
        }

        #[cfg(feature = "metrics")]
        metrics::histogram!("chutoro.session.core_distance.recompute_seconds")
            .record(self.clock.now().duration_since(t0).as_secs_f64());

        Ok(())
    }

    /// Recomputes every inserted point's core distance.
    ///
    /// This mirrors the batch CPU pipeline's core-distance loop and clears all
    /// dirty cells that correspond to inserted points.
    ///
    /// Searches run on the caller's Rayon pool, and every inserted point is
    /// searched before any error is reported. Each worker reduces its neighbour
    /// list to one core distance, so the pass retains one scalar per point
    /// rather than every neighbour list at once. Results are applied in index
    /// order, so a failure preserves the successful prefix that precedes the
    /// lowest failing index, exactly as the former serial loop did. Searches
    /// after that index still ran; they can emit failure warnings and record
    /// query and error metrics when that feature is enabled, and they populate
    /// the distance cache. None of these side effects changes clustering
    /// output.
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// # use std::sync::Arc;
    /// # use chutoro_core::{
    /// #     ChutoroBuilder, ChutoroError, DataSource, DataSourceError,
    /// #     MetricDescriptor,
    /// # };
    /// # struct Dummy(Vec<f32>);
    /// # impl DataSource for Dummy {
    /// #     fn len(&self) -> usize { self.0.len() }
    /// #     fn name(&self) -> &str { "dummy" }
    /// #     fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
    /// #         let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
    /// #         let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
    /// #         Ok((a - b).abs())
    /// #     }
    /// #     fn metric_descriptor(&self) -> MetricDescriptor { MetricDescriptor::new("abs") }
    /// # }
    /// # fn main() -> Result<(), ChutoroError> {
    /// let source = Arc::new(Dummy(vec![0.0, 1.0, 2.0, 10.0]));
    /// let mut session = ChutoroBuilder::new()
    ///     .with_min_cluster_size(2)
    ///     .build_session(source)?;
    ///
    /// session.append(&[0, 1, 2])?;
    /// session.recompute_core_distances()?;
    /// let incremental = session.core_distance(0);
    ///
    /// session.append(&[3])?;
    /// session.recompute_core_distances_full()?;
    /// assert!(session.core_distance(0).is_some());
    /// assert!(session.core_distance(3).is_some());
    /// assert_ne!(incremental, session.core_distance(3));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::ChutoroError::DataSource`] when the backing source
    /// rejects a distance query. Returns
    /// [`crate::ChutoroError::CpuHnswFailure`] when HNSW search reports a
    /// structural failure.
    #[instrument(skip(self), level = "debug")]
    pub fn recompute_core_distances_full(&mut self) -> Result<()> {
        #[cfg(feature = "metrics")]
        let t0 = self.clock.now();

        let Some(ef) = self.core_distance_ef() else {
            return Ok(());
        };
        let indices = self.inserted_core_distance_indices().collect::<Vec<_>>();
        let min_cluster_size = self.config.min_cluster_size();
        let outcomes = collect_ordered_outcomes(indices.par_iter().map(|&point| {
            self.search_non_self_neighbours(point, ef)
                .map(|neighbours| core_distance_from_neighbours(&neighbours, min_cluster_size))
        }));
        for (point, outcome) in indices.into_iter().zip(outcomes) {
            self.write_core_distance_value(point, outcome?);
        }

        #[cfg(feature = "metrics")]
        metrics::histogram!("chutoro.session.core_distance.recompute_seconds")
            .record(self.clock.now().duration_since(t0).as_secs_f64());

        Ok(())
    }
}

/// Classify a core-distance failure for low-cardinality metrics.
#[cfg(feature = "metrics")]
const fn core_distance_error_reason(error: &crate::ChutoroError) -> &'static str {
    match error {
        crate::ChutoroError::DataSource { .. } => "data_source",
        crate::ChutoroError::CpuHnswFailure { .. } => "hnsw_failure",
        _ => "other",
    }
}
