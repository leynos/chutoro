//! Generated batches force an upper-layer eviction while the base grows.

use super::*;
use crate::hnsw::CpuHnsw;
use proptest::prelude::*;

proptest! {
    #[test]
    fn commit_batches_preserve_invariants(
        order in Just([0_usize, 1, 2, 3]).prop_shuffle(),
        reconnect in any::<bool>(),
        replace_first in any::<bool>(),
    ) {
        let [owner, full, victim, spare] = order;
        let params = params_one_connection().expect("one upper neighbour");
        let index = CpuHnsw::with_capacity(params.clone(), 5).expect("test index");
        let mut batch = EvictionTestContext::seeded(
            params, 5, (full, victim), NewNodeContext { id: 4, level: 1 },
        ).expect("saturated upper layer");

        // A connected base path has one spare slot at each endpoint.
        for (left, right) in [(0, 1), (1, 2), (2, 3)] {
            add_edge_if_missing(&mut batch.graph, left, right, 0);
            add_edge_if_missing(&mut batch.graph, right, left, 0);
        }
        if replace_first {
            add_edge_if_missing(&mut batch.graph, owner, spare, 1);
            add_edge_if_missing(&mut batch.graph, spare, owner, 1);
        }
        let mut updates = vec![
            build_update(3, 0, vec![2, 4], 1),
            build_update(owner, 1, vec![full], 1),
        ];
        if reconnect {
            updates.push(build_update(victim, 1, vec![spare], 1));
        }
        let graph = batch.apply_updates(updates).expect("production commit");
        let node = graph.node(victim).expect("victim remains present");
        prop_assert_eq!(node.neighbours(1).is_empty(), !reconnect);
        assert_no_edge(&graph, victim, full, 1);
        assert_bidirectional_edge!(&graph, owner, full, 1);
        *index.graph.write().expect("uncontended fixture") = graph;
        prop_assert_eq!(index.invariants().check_all(), Ok(()));
    }
}
