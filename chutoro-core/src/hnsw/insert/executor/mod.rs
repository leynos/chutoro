//! Applies staged HNSW insertions by mutating the graph and scheduling trim
//! jobs.

use std::collections::HashMap;

use crate::hnsw::{
    error::HnswError,
    graph::{ApplyContext, Graph, NodeContext},
    types::EntryPoint,
};

use super::base_connectivity::{BaseConnectivityRepair, BaseLayerRemovals};
use super::commit::CommitApplicator;
use super::connectivity::ConnectivityHealer;
use super::limits::compute_connection_limit;
#[cfg(any(test, debug_assertions))]
use super::reciprocity::ReciprocityAuditor;
use super::reciprocity::ReciprocityWorkspace;
use super::staging::InsertionStager;
use super::types::{
    FinalizedUpdate, HealingContext, LayerProcessingOutcome, LinkContext, NewNodeContext,
    PreparedInsertion, StagedUpdate, TrimWork,
};

pub(crate) use super::types::{TrimJob, TrimResult};

/// Applies prepared insertion plans and their trimmed neighbour lists.
#[derive(Debug)]
pub(crate) struct InsertionExecutor<'graph> {
    /// Graph mutated by prepare and commit operations.
    graph: &'graph mut Graph,
}

impl<'graph> InsertionExecutor<'graph> {
    /// Bind an insertion executor to the graph that receives the insertion.
    pub(crate) const fn new(graph: &'graph mut Graph) -> Self {
        Self { graph }
    }

    /// Returns whether an insertion at `level` prepares an entry promotion.
    ///
    /// This is the single execution-side rule; [`Self::apply`] stores its
    /// result and [`Self::commit`] consumes it. Extracted so the bounded Kani
    /// entry-transition proofs can exercise the exact rule and the state write
    /// below without the full staging machinery.
    pub(crate) fn prepares_entry_promotion(entry: Option<EntryPoint>, level: usize) -> bool {
        Graph::should_promote_entry(entry, level)
    }

    /// Applies a prepared entry promotion when the prepared flag is set.
    ///
    /// [`Self::commit`] calls this after attaching the node. The Kani
    /// entry-transition harnesses call the same production method directly;
    /// the ordinary executor twins cover the `commit` call site.
    pub(crate) fn apply_prepared_promotion(
        graph: &mut Graph,
        node: usize,
        level: usize,
        is_prepared: bool,
    ) {
        if is_prepared {
            graph.promote_entry(node, level);
        }
    }

    /// Prepares an insertion commit by staging all neighbour list updates.
    ///
    /// The returned [`PreparedInsertion`] captures the new node metadata and
    /// the neighbour lists for all affected nodes as they would appear after
    /// linking. Trimming is deferred to the caller, which should compute
    /// distances without holding the graph lock and then call
    /// [`InsertionExecutor::commit`] with the resulting [`TrimResult`]s.
    pub(crate) fn apply(
        &mut self,
        node_context: NodeContext,
        apply_ctx: ApplyContext<'_>,
    ) -> Result<(PreparedInsertion, Vec<TrimJob>), HnswError> {
        let ApplyContext { params, plan } = apply_ctx;
        let NodeContext {
            node: node_id,
            level,
            sequence,
        } = node_context;

        let stager = InsertionStager::new(&*self.graph);
        stager.ensure_slot_available(node_id)?;

        let promote_entry = Self::prepares_entry_promotion(self.graph.entry(), level);
        let max_connections = params.max_connections();
        let LayerProcessingOutcome {
            mut new_node_neighbours,
            staged,
            initialized: _initialized,
            needs_trim,
        } = stager.process_insertion_layers(
            NodeContext {
                node: node_id,
                level,
                sequence,
            },
            plan,
            max_connections,
        )?;
        InsertionStager::dedupe_new_node_lists(&mut new_node_neighbours);
        let (updates, trim_jobs) = stager.generate_updates_and_trim_jobs(
            NodeContext {
                node: node_id,
                level,
                sequence,
            },
            TrimWork {
                staged,
                needs_trim,
                max_connections,
            },
        )?;

        Ok((
            PreparedInsertion {
                node: NodeContext {
                    node: node_id,
                    level,
                    sequence,
                },
                promote_entry,
                new_node_neighbours,
                updates,
                max_connections,
            },
            trim_jobs,
        ))
    }

    /// Applies a prepared insertion after trim distances have been evaluated.
    pub(crate) fn commit(
        &mut self,
        prepared: PreparedInsertion,
        trims: Vec<TrimResult>,
    ) -> Result<(), HnswError> {
        let PreparedInsertion {
            node,
            promote_entry,
            new_node_neighbours,
            updates,
            max_connections,
        } = prepared;

        let new_node = NewNodeContext {
            id: node.node,
            level: node.level,
        };

        let mut final_updates = Self::prepare_final_updates(updates, trims);

        let mut filtered_new_node_neighbours = new_node_neighbours.clone();
        ReciprocityWorkspace {
            filtered: &mut filtered_new_node_neighbours,
            original: &new_node_neighbours,
            final_updates: &mut final_updates,
            new_node: new_node.id,
            max_connections,
        }
        .apply();

        self.graph.attach_node(node)?;

        let (mut reciprocated, mut touched, mut removals) = {
            let mut applicator = CommitApplicator::new(self.graph);
            applicator.apply_neighbour_updates(final_updates, max_connections, new_node)?
        };

        self.heal_connectivity_gaps(
            &mut reciprocated,
            &HealingContext {
                filtered_new_node_neighbours: &filtered_new_node_neighbours,
                new_node_id: new_node.id,
                max_connections,
            },
            &mut removals,
        );

        {
            let mut applicator = CommitApplicator::new(self.graph);
            applicator.apply_new_node_neighbours(new_node.id, new_node.level, reciprocated)?;
        }

        touched.extend((0..=new_node.level).map(|level| (new_node.id, level)));

        Self::apply_prepared_promotion(self.graph, new_node.id, new_node.level, promote_entry);

        let repaired =
            Self::restore_base_connectivity(self.graph, &removals, new_node, max_connections)?;
        touched.extend(repaired.into_iter().map(|repaired_node| (repaired_node, 0)));

        #[cfg(test)]
        self.graph.record_touched_nodes(touched.iter().copied());

        #[cfg(any(test, debug_assertions))]
        {
            let auditor = ReciprocityAuditor::new(self.graph);
            auditor.assert_reciprocity_for_touched(&touched, max_connections);
        }
        #[cfg(not(any(test, debug_assertions)))]
        let _ = &touched;

        Ok(())
    }

    /// Runs the bounded base-layer repair when this commit could have split
    /// the graph.
    ///
    /// Adding edges cannot disconnect a graph, so a repair is needed only when
    /// an existing level-0 edge was removed, the new node ended without a
    /// base-layer neighbour, or entry promotion moved the root onto such a
    /// node. The repair re-checks the final topology before changing anything.
    fn restore_base_connectivity(
        graph: &mut Graph,
        removals: &BaseLayerRemovals,
        new_node: NewNodeContext,
        max_connections: usize,
    ) -> Result<Vec<usize>, HnswError> {
        let new_node_is_isolated = Self::node_level_zero_empty(graph, new_node.id);
        let entry_is_isolated = graph
            .entry()
            .is_some_and(|entry| Self::node_level_zero_empty(graph, entry.node));
        if !Self::requires_base_repair(removals, new_node_is_isolated, entry_is_isolated) {
            return Ok(Vec::new());
        }
        BaseConnectivityRepair::new(graph).restore(
            removals,
            max_connections,
            new_node_is_isolated || entry_is_isolated,
        )
    }

    /// Reports whether the commit can have left a level-0 split.
    ///
    /// Adding edges cannot disconnect a graph, so a repair is needed only when
    /// an existing level-0 edge was removed or an inserted or promoted node
    /// ended without a base-layer neighbour.
    fn requires_base_repair(
        removals: &BaseLayerRemovals,
        new_node_is_isolated: bool,
        entry_is_isolated: bool,
    ) -> bool {
        if removals.is_empty() {
            new_node_is_isolated || entry_is_isolated
        } else {
            true
        }
    }

    /// Reports whether one populated node has no level-0 neighbours.
    fn node_level_zero_empty(graph: &Graph, node_id: usize) -> bool {
        graph
            .node(node_id)
            .is_some_and(|data| data.neighbours(0).is_empty())
    }

    /// Combine staged updates with any trimmed neighbour-list results.
    fn prepare_final_updates(
        updates: Vec<StagedUpdate>,
        trims: Vec<TrimResult>,
    ) -> Vec<FinalizedUpdate> {
        let mut trim_lookup: HashMap<(usize, usize), Vec<usize>> = trims
            .into_iter()
            .map(|result| ((result.node, result.ctx.level), result.neighbours))
            .collect();

        let mut final_updates: Vec<FinalizedUpdate> = Vec::with_capacity(updates.len());
        for update in updates {
            let neighbours = trim_lookup
                .remove(&(update.node, update.ctx.level))
                .unwrap_or(update.candidates);
            final_updates.push(FinalizedUpdate {
                node: update.node,
                ctx: update.ctx,
                neighbours,
            });
        }

        final_updates
    }

    /// Fill empty new-node levels through the configured fallback links.
    fn heal_connectivity_gaps(
        &mut self,
        reciprocated: &mut [Vec<usize>],
        healing_ctx: &HealingContext<'_>,
        removals: &mut BaseLayerRemovals,
    ) {
        let mut healer = ConnectivityHealer::new(self.graph);
        for (level, neighbours) in reciprocated.iter_mut().enumerate() {
            neighbours.sort_unstable();
            neighbours.dedup();
            let limit = compute_connection_limit(level, healing_ctx.max_connections);
            if neighbours.len() > limit {
                neighbours.truncate(limit);
            }
            if !neighbours.is_empty() {
                continue;
            }

            let link_ctx = LinkContext {
                level,
                max_connections: healing_ctx.max_connections,
                new_node: healing_ctx.new_node_id,
            };

            if let Some(candidate) = healer.select_new_node_fallback(
                link_ctx,
                healing_ctx
                    .filtered_new_node_neighbours
                    .get(level)
                    .map(Vec::as_slice),
            ) {
                neighbours.push(candidate);
            }
        }
        let healer_removals = healer.take_base_removals();
        drop(healer);
        removals.merge(healer_removals);
    }

    /// Restores base-layer reachability before localized reciprocity validation.
    #[cfg_attr(
        not(debug_assertions),
        expect(dead_code, reason = "test helper unused in release builds")
    )]
    #[cfg(test)]
    pub(crate) fn heal_reachability(&mut self, max_connections: usize) {
        super::test_helpers::TestHelpers::new(self.graph).heal_reachability(max_connections);
    }

    /// Heals reciprocity only for adjacency lists recorded by a test mutation.
    #[cfg(test)]
    pub(crate) fn enforce_bidirectional_for_touched(
        &mut self,
        touched: &[(usize, usize)],
        max_connections: usize,
    ) {
        super::test_helpers::TestHelpers::new(self.graph)
            .enforce_bidirectional_for_touched(touched, max_connections);
    }
}

#[cfg(test)]
mod tests;
