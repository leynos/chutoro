//! Follow one fallback owner's neighbour list through an insertion commit.
//!
//! This is a module of `insertion_commit.rs`. It models every edit that commit
//! can make to the list of the node that holds the new node's fallback link:
//! reverse links, removals, deferred scrubs and healing. It proves that the
//! list still names the new node when they have run.

use vstd::prelude::*;

verus! {

/// One edit to the fallback owner's list after its write-back.
pub enum ListEdit {
    /// `ensure_reverse_edge`: a later owner links back to this list's owner.
    Append(nat),
    /// `remove_reverse_edge`, eviction clean-up or a deferred scrub.
    Remove(nat),
}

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

/// Apply one edit. A removal deletes the first occurrence, if there is one.
pub open spec fn edit_list(list: Seq<nat>, edit: ListEdit, limit: nat) -> Seq<nat> {
    match edit {
        ListEdit::Append(owner) => append_bounded(list, owner, limit),
        ListEdit::Remove(id) => if list.contains(id) {
            list.remove(list.index_of(id))
        } else {
            list
        },
    }
}

/// Apply edits in commit order.
pub open spec fn edit_all(list: Seq<nat>, edits: Seq<ListEdit>, limit: nat) -> Seq<nat>
    decreases edits.len()
{
    if edits.len() == 0 { list } else {
        edit_all(edit_list(list, edits.first(), limit), edits.drop_first(), limit)
    }
}

/// The owners that append, in commit order.
pub open spec fn appended(edits: Seq<ListEdit>) -> Seq<nat>
    decreases edits.len()
{
    if edits.len() == 0 { Seq::empty() } else {
        let rest = appended(edits.drop_first());
        match edits.first() {
            ListEdit::Append(owner) => seq![owner] + rest,
            ListEdit::Remove(_) => rest,
        }
    }
}

/// Whether no edit removes `id` by name.
pub open spec fn never_removes(edits: Seq<ListEdit>, id: nat) -> bool {
    forall|i: int| 0 <= i < edits.len() ==> edits[i] != ListEdit::Remove(id)
}

/// Track one occurrence. Removals never bring it closer to eviction, because
/// they shorten the list by as much as they advance the occurrence.
proof fn retain_occurrence(list: Seq<nat>, edits: Seq<ListEdit>, limit: nat, pos: int)
    requires
        0 <= pos < list.len() <= limit,
        list.len() - pos + appended(edits).len() <= limit,
        never_removes(edits, list[pos]),
    ensures
        edit_all(list, edits, limit).contains(list[pos]),
        edit_all(list, edits, limit).len() <= limit,
    decreases edits.len(),
{
    if edits.len() == 0 {
        assert(list.contains(list[pos]));
    } else {
        let next = edit_list(list, edits.first(), limit);
        let rest = edits.drop_first();
        assert(edits[0] == edits.first());
        assert(forall|i: int| 0 <= i < rest.len() ==> rest[i] == edits[i + 1]);
        let index = match edits.first() {
            ListEdit::Append(owner) => {
                assert(appended(edits).len() == 1 + appended(rest).len());
                if !list.contains(owner) && list.len() == limit { pos - 1 } else { pos }
            },
            ListEdit::Remove(id) => {
                if list.contains(id) {
                    let at = list.index_of(id);
                    assert(0 <= at < list.len() && list[at] == id);
                    assert(at != pos);
                    if at < pos { pos - 1 } else { pos }
                } else {
                    pos
                }
            },
        };
        assert(next[index] == list[pos]);
        retain_occurrence(next, rest, limit, index);
    }
}

/// The fallback owner keeps the new node when only appends and removals edit
/// its list. That covers every upper layer, where healing never runs, and level
/// 0 when the fallback owner is not the entry node.
pub proof fn fallback_retained(
    list: Seq<nat>, owners: Seq<nat>, edits: Seq<ListEdit>, limit: nat, fallback: nat, inserted: nat,
)
    requires
        owners.no_duplicates(),
        owners.contains(fallback),
        owners.len() <= limit,
        0 < list.len() <= limit,
        list.last() == inserted,
        appended(edits).no_duplicates(),
        forall|id: nat| #[trigger] appended(edits).contains(id) ==> owners.contains(id) && id != fallback,
        never_removes(edits, inserted),
    ensures
        edit_all(list, edits, limit).contains(inserted),
        edit_all(list, edits, limit).len() <= limit,
{
    let later = appended(edits);
    let others = owners.to_set().remove(fallback);
    owners.unique_seq_to_set();
    later.unique_seq_to_set();
    assert(later.to_set().subset_of(others));
    vstd::set_lib::lemma_len_subset(later.to_set(), others);
    retain_occurrence(list, edits, limit, list.len() - 1);
}

/// `ConnectivityHealer::link_directed` on the entry node's list: a full list
/// gives up its tail.
pub open spec fn heal_link(list: Seq<nat>, node: nat, limit: nat) -> Seq<nat> {
    if list.contains(node) {
        list
    } else if list.len() < limit {
        list.push(node)
    } else {
        list.drop_last().push(node)
    }
}

/// Whether linking `node` displaces a tail that has no other level-0 link.
pub open spec fn strands_tail(list: Seq<nat>, node: nat, limit: nat, entry_only: Set<nat>) -> bool {
    !list.contains(node) && list.len() >= limit && entry_only.contains(list.last())
}

/// `ensure_base_connectivity`: link `start`, then relink a stranded tail. That
/// second link displaces `start`, which the visited set stops from requeueing.
pub open spec fn heal_from(
    list: Seq<nat>, start: nat, limit: nat, entry_only: Set<nat>,
) -> Seq<nat> {
    let linked = heal_link(list, start, limit);
    if strands_tail(list, start, limit, entry_only) {
        heal_link(linked, list.last(), limit)
    } else {
        linked
    }
}

/// `link_new_node_base_layer` for the new node. Its eviction queue starts at
/// the displaced tail, so it can still relink the new node afterwards.
pub open spec fn fill_gap(
    list: Seq<nat>, inserted: nat, limit: nat, entry_only: Set<nat>,
) -> Seq<nat> {
    let relinked = heal_from(list, inserted, limit, entry_only);
    if strands_tail(list, inserted, limit, entry_only) {
        heal_link(relinked, inserted, limit)
    } else {
        relinked
    }
}

/// Healing another node never drops a new node that only the entry links.
pub proof fn healing_keeps_new_node(
    list: Seq<nat>, start: nat, limit: nat, entry_only: Set<nat>, inserted: nat,
)
    requires
        list.contains(inserted),
        list.len() <= limit,
        entry_only.contains(inserted),
    ensures
        heal_from(list, start, limit, entry_only).contains(inserted),
        heal_from(list, start, limit, entry_only).len() <= limit,
{
    let at = list.index_of(inserted);
    assert(0 <= at < list.len() && list[at] == inserted);
    let linked = heal_link(list, start, limit);
    let healed = heal_from(list, start, limit, entry_only);
    if list.contains(start) {
    } else if list.len() < limit {
        assert(linked[at] == inserted);
    } else if at < list.len() - 1 {
        assert(linked[at] == inserted);
        assert(healed[at] == inserted);
    } else {
        assert(list.last() == inserted);
        assert(healed[healed.len() - 1] == inserted || linked.contains(inserted));
    }
}

/// Level 0, when the fallback owner is the entry node. Healing can lengthen
/// that list, so later appends can evict the new node. Whatever happened to the
/// list, the gap-filling step leaves the new node linked.
pub proof fn entry_fallback_linked(
    list: Seq<nat>, limit: nat, entry_only: Set<nat>, inserted: nat,
)
    requires
        0 < limit,
        list.len() <= limit,
    ensures
        fill_gap(list, inserted, limit, entry_only).contains(inserted),
        fill_gap(list, inserted, limit, entry_only).len() <= limit,
{
    let filled = fill_gap(list, inserted, limit, entry_only);
    if !list.contains(inserted) {
        let linked = heal_link(list, inserted, limit);
        assert(linked.last() == inserted);
        assert(linked[linked.len() - 1] == inserted);
        if strands_tail(list, inserted, limit, entry_only) {
            let relinked = heal_from(list, inserted, limit, entry_only);
            if !relinked.contains(inserted) {
                assert(filled[filled.len() - 1] == inserted);
            }
        }
    }
}

}
