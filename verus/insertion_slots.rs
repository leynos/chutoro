//! Follow the graph's slots through the write-backs of an insertion commit.
//!
//! This is a module of `insertion_commit.rs`. It models attachment, the staged
//! neighbour writes and the new node's final lists. A missing node or level is
//! `None`, where production returns an invariant error. It proves that writes
//! keep every slot, and that the final lists give the new node mutual links.

use vstd::prelude::*;

verus! {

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
pub proof fn new_node_lists_written(slots: Slots, inserted: nat, lists: Seq<Seq<nat>>, from: nat)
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
/// every link it has is mutual, at any level.
///
/// `owners` names one node per planned level that still lists the new node. The two
/// fallback lemmas above supply it: `fallback_retained` for a list that healing
/// does not edit, and `entry_fallback_linked` for the entry node's list.
pub proof fn new_node_links_are_mutual(
    slots: Slots, inserted: nat, lists: Seq<Seq<nat>>, owners: Seq<nat>,
)
    requires
        slots.contains_key(inserted),
        slots[inserted].len() == lists.len(),
        mirrors(slots, inserted, lists),
        owners.len() <= lists.len(),
        forall|level: nat| level < owners.len() ==>
            #[trigger] owners[level as int] != inserted
                && links_to(slots, owners[level as int], level, inserted),
    ensures
        write_all(slots, new_node_writes(inserted, lists, 0)) is Some,
        ({
            let written = write_all(slots, new_node_writes(inserted, lists, 0))->0;
            &&& forall|level: nat| level < owners.len() ==>
                links_to(written, inserted, level, #[trigger] owners[level as int])
            &&& forall|level: nat, node: nat| level < lists.len() && node != inserted ==>
                (#[trigger] links_to(written, inserted, level, node)
                    <==> links_to(written, node, level, inserted))
        }),
{
    new_node_lists_written(slots, inserted, lists, 0);
    let written = slots.insert(inserted, lists);
    assert forall|level: nat| level < owners.len() implies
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
