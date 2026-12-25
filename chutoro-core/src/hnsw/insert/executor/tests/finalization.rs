//! Check ownership transfer across the insertion finalization boundary.
//!
//! `InsertionExecutor::prepare_final_updates` turns staged updates and trim
//! results into the lists a commit writes back. It must move each selected
//! buffer instead of copying it, so these tests compare allocation addresses as
//! well as contents. They cover staged candidates kept as they are, a trimmed
//! list that replaces its candidates, and an empty batch.

use super::*;
use crate::hnsw::graph::EdgeContext;

#[rstest]
#[case::empty(0)]
#[case::short(3)]
#[case::long(4096)]
fn finalization_moves_the_selected_buffers(#[case] length: usize) {
    let ctx = EdgeContext {
        level: 0,
        max_connections: length.max(2),
    };
    let candidates: Vec<_> = (0..length).collect();
    let original = candidates.as_ptr();
    let trimmed = vec![7];
    let selected = trimmed.as_ptr();
    let upper = EdgeContext { level: 1, ..ctx };
    let updates = vec![
        StagedUpdate {
            node: 9,
            ctx,
            candidates,
        },
        StagedUpdate {
            node: 9,
            ctx: upper,
            candidates: vec![7, 8, 10],
        },
    ];
    let trims = vec![TrimResult {
        node: 9,
        ctx: upper,
        neighbours: trimmed,
    }];
    let result = InsertionExecutor::prepare_final_updates(updates, trims);
    let [base, top] = result.as_slice() else {
        panic!("expected both updates")
    };
    assert_eq!(
        (base.node, base.ctx.level, base.ctx.max_connections),
        (9, 0, length.max(2))
    );
    assert_eq!((top.node, top.ctx.level), (9, 1));
    assert_eq!(base.neighbours.as_ptr(), original);
    assert!(base.neighbours.iter().copied().eq(0..length));
    assert_eq!(top.neighbours.as_ptr(), selected);
    assert_eq!(top.neighbours, [7]);
}

#[rstest]
fn empty_batch_has_no_final_updates() {
    assert!(InsertionExecutor::prepare_final_updates(vec![], vec![]).is_empty());
}
