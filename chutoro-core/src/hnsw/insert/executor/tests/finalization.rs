//! Check ownership transfer across the insertion finalization boundary.
//!
//! `InsertionExecutor::prepare_final_updates` turns staged updates and trim
//! results into the lists a commit writes back. It must move each selected
//! buffer instead of copying it, so these tests compare allocation addresses as
//! well as contents. Examples cover staged candidates kept as they are, a
//! trimmed list that replaces its candidates, and an empty batch. A property
//! checks the same rule for generated batches, including trims that match no
//! update.

use proptest::prelude::*;

use super::*;
use crate::{hnsw::graph::EdgeContext, test_utils::suite_proptest_config};

/// One generated node and level, with the lists staged or trimmed for it.
#[derive(Clone, Debug)]
struct Entry {
    /// Node that owns the list.
    node: usize,
    /// Level and degree bound of the list.
    ctx: EdgeContext,
    /// Staged candidates, or `None` when only a trim result exists.
    staged: Option<Vec<usize>>,
    /// Trimmed list, or `None` when no trim was needed.
    trimmed: Option<Vec<usize>>,
}

/// What finalization must return for one staged update.
#[derive(Debug, PartialEq)]
struct Expected {
    /// Node that owns the list.
    node: usize,
    /// Level of the list.
    level: usize,
    /// Degree bound of the list.
    max_connections: usize,
    /// Address of the selected buffer.
    address: *const usize,
    /// Contents of the selected buffer.
    neighbours: Vec<usize>,
}

/// Generates batches with at most one entry per node and level, in any order.
///
/// Staging emits one update per node and level, so repeated keys are outside
/// the contract.
fn batch() -> impl Strategy<Value = Vec<Entry>> {
    let list = || prop::collection::vec(0_usize..32, 0..12);
    let lists = (
        1_usize..32,
        prop::option::of(list()),
        prop::option::of(list()),
    );
    prop::collection::btree_map((0_usize..5, 0_usize..3), lists, 0..12)
        .prop_map(|entries| {
            entries
                .into_iter()
                .map(
                    |((node, level), (max_connections, staged, trimmed))| Entry {
                        node,
                        ctx: EdgeContext {
                            level,
                            max_connections,
                        },
                        staged,
                        trimmed,
                    },
                )
                .collect::<Vec<_>>()
        })
        .prop_shuffle()
}

/// Splits a batch into finalization inputs and the results they must give.
fn split(entries: Vec<Entry>) -> (Vec<StagedUpdate>, Vec<TrimResult>, Vec<Expected>) {
    let (mut updates, mut trims, mut expected) = (Vec::new(), Vec::new(), Vec::new());
    for Entry {
        node,
        ctx,
        staged,
        trimmed,
    } in entries
    {
        if let Some(candidates) = staged {
            let selected = trimmed.as_ref().unwrap_or(&candidates);
            expected.push(Expected {
                node,
                level: ctx.level,
                max_connections: ctx.max_connections,
                address: selected.as_ptr(),
                neighbours: selected.clone(),
            });
            updates.push(StagedUpdate {
                node,
                ctx,
                candidates,
            });
        }
        trims.extend(trimmed.map(|neighbours| TrimResult {
            node,
            ctx,
            neighbours,
        }));
    }
    (updates, trims, expected)
}

proptest! {
    #![proptest_config(suite_proptest_config(256))]

    /// Every update keeps its place and metadata and receives its own trimmed
    /// buffer, or its staged buffer when no trim matches.
    #[test]
    fn finalization_selects_one_buffer_per_update(
        entries in batch(),
        reverse_trims in any::<bool>(),
    ) {
        let (updates, mut trims, expected) = split(entries);
        if reverse_trims {
            trims.reverse();
        }
        let result: Vec<_> = InsertionExecutor::prepare_final_updates(updates, trims)
            .into_iter()
            .map(|update| Expected {
                node: update.node,
                level: update.ctx.level,
                max_connections: update.ctx.max_connections,
                address: update.neighbours.as_ptr(),
                neighbours: update.neighbours,
            })
            .collect();
        prop_assert_eq!(result, expected);
    }
}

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
    let trimmed = vec![10, 7];
    let selected = trimmed.as_ptr();
    let upper = EdgeContext {
        level: 1,
        max_connections: 2,
    };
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
        StagedUpdate {
            node: 4,
            ctx: upper,
            candidates: vec![9, 6],
        },
    ];
    let trims = vec![TrimResult {
        node: 9,
        ctx: upper,
        neighbours: trimmed,
    }];
    let result = InsertionExecutor::prepare_final_updates(updates, trims);
    let [base, top, other] = result.as_slice() else {
        panic!("expected every update")
    };
    assert_eq!(
        (base.node, base.ctx.level, base.ctx.max_connections),
        (9, 0, length.max(2))
    );
    assert_eq!(
        (top.node, top.ctx.level, top.ctx.max_connections),
        (9, 1, 2)
    );
    assert_eq!((other.node, other.ctx.level), (4, 1));
    assert_eq!(base.neighbours.as_ptr(), original);
    assert!(base.neighbours.iter().copied().eq(0..length));
    assert_eq!(top.neighbours.as_ptr(), selected);
    assert_eq!(top.neighbours, [10, 7]);
    assert_eq!(other.neighbours, [9, 6]);
}

#[rstest]
fn empty_batch_has_no_final_updates() {
    assert!(InsertionExecutor::prepare_final_updates(vec![], vec![]).is_empty());
}
