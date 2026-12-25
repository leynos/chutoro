//! Model how an insertion commit keeps the new node linked and its slots valid.
//!
//! This file models the write-back in `chutoro-core/src/hnsw/insert/commit`.
//! The list model follows one fallback owner's list through every edit that
//! commit can make to it: reverse links, removals, deferred scrubs and healing.
//! The slot model follows the graph through attachment and any adjacency edit,
//! and reports a missing node or level as `None`, where production returns an
//! invariant error. The last lemma joins the two: the final writes leave the new
//! node with a mutual link at every planned level.
//!
//! The model is not compiled into `chutoro-core`, and the proof is not a
//! refinement of the Rust code. It assumes a single writer, distinct owners and
//! degree-bounded lists. It leaves out global base repair. Rust tests check the
//! staging preconditions and complete generated commits. Run the proofs with
//! `make verus`.

use vstd::prelude::*;

fn main() {}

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

/// Every node's neighbour lists, indexed by level. A vacant slot has no key.
pub type Slots = Map<nat, Seq<Seq<nat>>>;

/// `Graph::attach_node`: fill a vacant slot with empty lists up to `height`.
pub open spec fn attach(slots: Slots, inserted: nat, height: nat) -> Slots {
    slots.insert(inserted, Seq::new(height + 1, |level: int| Seq::empty()))
}

/// Whether both lookups before a write-back succeed.
pub open spec fn has_level(slots: Slots, node: nat, level: nat) -> bool {
    slots.contains_key(node) && level < slots[node].len()
}

/// One replaced neighbour list. `required` marks the write-backs that return
/// an invariant error when the node or level is missing; other edits skip.
pub struct Write {
    pub node: nat,
    pub level: nat,
    pub list: Seq<nat>,
    pub required: bool,
}

/// Apply writes in order. `None` stands for the defensive error branches.
pub open spec fn write_all(slots: Slots, writes: Seq<Write>) -> Option<Slots>
    decreases writes.len()
{
    if writes.len() == 0 {
        Some(slots)
    } else {
        let write = writes.first();
        if has_level(slots, write.node, write.level) {
            let lists = slots[write.node].update(write.level as int, write.list);
            write_all(slots.insert(write.node, lists), writes.drop_first())
        } else if write.required {
            None
        } else {
            write_all(slots, writes.drop_first())
        }
    }
}

/// Whether two graphs have the same nodes and the same levels.
pub open spec fn same_shape(left: Slots, right: Slots) -> bool {
    &&& left.dom() =~= right.dom()
    &&& forall|node: nat| #[trigger] left.contains_key(node) ==> left[node].len() == right[node].len()
}

/// Neighbour writes keep every slot, so no later lookup can start failing.
proof fn writes_keep_shape(slots: Slots, writes: Seq<Write>)
    requires
        forall|i: int| 0 <= i < writes.len() && (#[trigger] writes[i]).required
            ==> has_level(slots, writes[i].node, writes[i].level),
    ensures
        write_all(slots, writes) is Some,
        same_shape(slots, write_all(slots, writes)->0),
    decreases writes.len(),
{
    if writes.len() > 0 {
        let write = writes.first();
        let rest = writes.drop_first();
        assert(write == writes[0]);
        let next = if has_level(slots, write.node, write.level) {
            slots.insert(write.node, slots[write.node].update(write.level as int, write.list))
        } else {
            slots
        };
        assert(same_shape(slots, next));
        assert forall|i: int| 0 <= i < rest.len() && (#[trigger] rest[i]).required
            implies has_level(next, rest[i].node, rest[i].level) by {
            assert(rest[i] == writes[i + 1]);
        }
        writes_keep_shape(next, rest);
    }
}

/// A prepared insertion cannot reach the missing-node or missing-level errors
/// in its write-backs, and adds exactly one node.
pub proof fn commit_write_backs_succeed(
    slots: Slots, inserted: nat, height: nat, writes: Seq<Write>,
)
    requires
        slots.dom().finite(),
        !slots.contains_key(inserted),
        forall|i: int| 0 <= i < writes.len() && (#[trigger] writes[i]).required ==> {
            ||| has_level(slots, writes[i].node, writes[i].level)
            ||| writes[i].node == inserted && writes[i].level <= height
        },
    ensures
        write_all(attach(slots, inserted, height), writes) is Some,
        ({
            let written = write_all(attach(slots, inserted, height), writes)->0;
            &&& same_shape(attach(slots, inserted, height), written)
            &&& written.dom().len() == slots.dom().len() + 1
        }),
{
    let attached = attach(slots, inserted, height);
    assert(attached.dom() =~= slots.dom().insert(inserted));
    writes_keep_shape(attached, writes);
}

/// Whether `node` lists `target` at `level`.
pub open spec fn links_to(slots: Slots, node: nat, level: nat, target: nat) -> bool {
    has_level(slots, node, level) && slots[node][level as int].contains(target)
}

/// `compute_reciprocated_edges` and `heal_connectivity_gaps`: each of the new
/// node's lists names exactly the other nodes that link to it at that level.
pub open spec fn mirrors(slots: Slots, inserted: nat, lists: Seq<Seq<nat>>) -> bool {
    forall|level: nat, node: nat| level < lists.len() ==>
        (#[trigger] lists[level as int].contains(node)
            <==> node != inserted && links_to(slots, node, level, inserted))
}

/// `apply_new_node_neighbours`: write the new node's lists from `from` upwards.
pub open spec fn new_node_writes(inserted: nat, lists: Seq<Seq<nat>>, from: nat) -> Seq<Write> {
    Seq::new((lists.len() - from) as nat, |i: int| Write {
        node: inserted, level: (from + i) as nat, list: lists[from + i], required: true,
    })
}

/// The final writes replace the new node's lists and touch no other node.
proof fn new_node_lists_written(slots: Slots, inserted: nat, lists: Seq<Seq<nat>>, from: nat)
    requires
        slots.contains_key(inserted),
        slots[inserted].len() == lists.len(),
        from <= lists.len(),
        forall|level: int| 0 <= level < from ==> slots[inserted][level] == #[trigger] lists[level],
    ensures
        write_all(slots, new_node_writes(inserted, lists, from))
            == Some(slots.insert(inserted, lists)),
    decreases lists.len() - from,
{
    let writes = new_node_writes(inserted, lists, from);
    if from == lists.len() {
        assert(slots[inserted] =~= lists);
        assert(slots.insert(inserted, lists) =~= slots);
    } else {
        let updated = slots[inserted].update(from as int, lists[from as int]);
        let next = slots.insert(inserted, updated);
        assert(writes.first() == writes[0]);
        assert(writes.drop_first() =~= new_node_writes(inserted, lists, from + 1));
        new_node_lists_written(next, inserted, lists, from + 1);
        assert(next.insert(inserted, lists) =~= slots.insert(inserted, lists));
    }
}

/// After the final writes, the new node has a link at every planned level, and
/// every link it has is mutual.
///
/// `owners` names one node per level that still lists the new node. The two
/// fallback lemmas above supply it: `fallback_retained` for a list that healing
/// does not edit, and `entry_fallback_linked` for the entry node's list.
pub proof fn new_node_links_are_mutual(
    slots: Slots, inserted: nat, lists: Seq<Seq<nat>>, owners: Seq<nat>,
)
    requires
        slots.contains_key(inserted),
        slots[inserted].len() == lists.len(),
        mirrors(slots, inserted, lists),
        owners.len() == lists.len(),
        forall|level: nat| level < owners.len() ==>
            #[trigger] owners[level as int] != inserted
                && links_to(slots, owners[level as int], level, inserted),
    ensures
        write_all(slots, new_node_writes(inserted, lists, 0)) is Some,
        ({
            let written = write_all(slots, new_node_writes(inserted, lists, 0))->0;
            &&& forall|level: nat| level < lists.len() ==>
                links_to(written, inserted, level, #[trigger] owners[level as int])
            &&& forall|level: nat, node: nat| level < lists.len() && node != inserted ==>
                (#[trigger] links_to(written, inserted, level, node)
                    <==> links_to(written, node, level, inserted))
        }),
{
    new_node_lists_written(slots, inserted, lists, 0);
    let written = slots.insert(inserted, lists);
    assert forall|level: nat| level < lists.len() implies
        links_to(written, inserted, level, #[trigger] owners[level as int]) by {
        assert(lists[level as int].contains(owners[level as int]));
    }
    assert forall|level: nat, node: nat| level < lists.len() && node != inserted implies
        (#[trigger] links_to(written, inserted, level, node)
            <==> links_to(written, node, level, inserted)) by {
        assert(lists[level as int].contains(node) <==> links_to(slots, node, level, inserted));
    }
}

}
