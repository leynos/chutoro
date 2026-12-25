//! Model the per-layer fallback queue and the single-writer slot invariant.
//!
//! This file models how an insertion commit writes back its staged updates in
//! `chutoro-core/src/hnsw/insert/commit`. `append_bounded` stands for
//! `ensure_reverse_edge` in the sibling `reconciliation` module, and
//! `reconcile` applies the owners that follow the fallback. The proofs show
//! that the fallback owner keeps its link to the new node, and that attaching
//! the node leaves every staged owner's slot usable.
//!
//! The model is not compiled into `chutoro-core`, and the proof is not a
//! refinement of the Rust code. It assumes a single writer, distinct owners and
//! degree-bounded lists. It leaves out connectivity healing, deferred scrubs
//! and base repair. Rust tests check the staging preconditions, both update
//! orders and one healer eviction. Run the proofs with `make verus`.

use vstd::prelude::*;

fn main() {}

verus! {

/// One distinct reverse insertion evicts only the oldest full-list entry.
pub open spec fn append_bounded(list: Seq<nat>, owner: nat, limit: nat) -> Seq<nat> {
    if list.contains(owner) {
        list
    } else if list.len() == limit {
        list.drop_first().push(owner)
    } else {
        list.push(owner)
    }
}

/// Apply subsequent owners in the order chosen by the staging map.
pub open spec fn reconcile(list: Seq<nat>, owners: Seq<nat>, limit: nat) -> Seq<nat>
    decreases owners.len()
{
    if owners.len() == 0 { list } else {
        reconcile(append_bounded(list, owners.first(), limit), owners.drop_first(), limit)
    }
}

/// Track a particular occurrence, even when a duplicate reverse request is a no-op.
proof fn retain_occurrence(list: Seq<nat>, owners: Seq<nat>, limit: nat, pos: int)
    requires
        0 <= pos < list.len() <= limit,
        list.len() - pos + owners.len() <= limit,
    ensures
        reconcile(list, owners, limit).contains(list[pos]),
        reconcile(list, owners, limit).len() <= limit,
    decreases owners.len(),
{
    if owners.len() == 0 {
        assert(list.contains(list[pos]));
    } else {
        let next = append_bounded(list, owners.first(), limit);
        let moved = !list.contains(owners.first()) && list.len() == limit;
        let index = if moved { pos - 1 } else { pos };
        assert(next[index] == list[pos]);
        retain_occurrence(next, owners.drop_first(), limit, index);
    }
}

/// After writing the fallback, only the remaining distinct owners can append.
/// The bound also covers arbitrary permutations and requests already present.
pub proof fn fallback_retained(
    list: Seq<nat>, owners: Seq<nat>, limit: nat, fallback_index: int, inserted: nat,
)
    requires
        owners.no_duplicates(),
        0 <= fallback_index < owners.len() <= limit,
        0 < list.len() <= limit,
        list.last() == inserted,
    ensures
        reconcile(list, owners.skip(fallback_index + 1), limit).contains(inserted),
        reconcile(list, owners.skip(fallback_index + 1), limit).len() <= limit,
{
    let suffix = owners.skip(fallback_index + 1);
    assert(!suffix.contains(owners[fallback_index])) by {
        if suffix.contains(owners[fallback_index]) {
            let i = choose|i: int| 0 <= i < suffix.len() && suffix[i] == owners[fallback_index];
            assert(owners[i + fallback_index + 1] == owners[fallback_index]);
        }
    }
    retain_occurrence(list, suffix, limit, list.len() - 1);
}

/// Slot values are maximum allocated levels. Neighbour writes leave them unchanged.
pub proof fn attach_preserves_update_slots(
    slots: Map<nat, nat>, inserted: nat, height: nat, owner: nat, level: nat,
)
    requires
        slots.dom().finite(),
        !slots.contains_key(inserted),
        slots.contains_key(owner),
        level <= slots[owner],
    ensures
        slots.insert(inserted, height).contains_key(owner),
        level <= slots.insert(inserted, height)[owner],
        slots.insert(inserted, height)[inserted] == height,
        slots.insert(inserted, height).dom().len() == slots.dom().len() + 1,
{
    assert(slots.insert(inserted, height).dom() =~= slots.dom().insert(inserted));
}

}
