//! Prove that an insertion commit leaves the new node linked at every level.
//!
//! This file models `InsertionExecutor::commit` in
//! `chutoro-core/src/hnsw/insert`, up to the point where base repair starts.
//! `insertion_fallback_list` follows the fallback owner's list, and
//! `insertion_slots` follows the graph. `commit_links_new_node` joins them: the
//! write-backs succeed, one node is added, and the new node links to exactly the
//! nodes that link to it, with at least one at every planned level. A node that is
//! taller than every other gets unplanned levels above them, which stay empty.
//!
//! The model is not compiled into `chutoro-core`, and the proof is not a
//! refinement of the Rust code. It assumes a single writer, distinct owners and
//! degree-bounded lists. The developers' guide argues why the Rust code meets
//! the theorem's premises, and Rust tests check them on generated commits. Run
//! the proofs with `make verus`.

mod insertion_fallback_list;
mod insertion_slots;

use insertion_fallback_list::*;
use insertion_slots::*;
use vstd::prelude::*;

fn main() {}

verus! {

/// How the last edits to one level leave a node that links to the new node.
pub enum Retention {
    /// The fallback owner's list after its reverse links and removals.
    Edited { owners: Seq<nat>, edits: Seq<ListEdit>, list: Seq<nat> },
    /// The list of any owner that the scan finds still naming the new node.
    Found { list: Seq<nat> },
    /// The entry node's list after `heal_connectivity_gaps` fills an empty level.
    Filled { list: Seq<nat>, entry_only: Set<nat> },
}

/// One owner that links to the new node at a level, its limit and its last edits.
pub struct LevelLink {
    pub owner: nat,
    pub limit: nat,
    pub how: Retention,
}

/// The owner's list once those edits have run.
pub open spec fn final_list(link: LevelLink, inserted: nat) -> Seq<nat> {
    match link.how {
        Retention::Edited { edits, list, .. } => edit_all(list, edits, link.limit),
        Retention::Found { list } => list,
        Retention::Filled { list, entry_only } => fill_gap(list, inserted, link.limit, entry_only),
    }
}

/// The premises of `fallback_retained` or `entry_fallback_linked`, or what the
/// scan has found. The last two cases are the two branches of
/// `heal_connectivity_gaps`, so together they cover every level.
pub open spec fn is_retained(link: LevelLink, inserted: nat) -> bool {
    match link.how {
        Retention::Edited { owners, edits, list } => {
            &&& owners.no_duplicates()
            &&& owners.contains(link.owner)
            &&& owners.len() <= link.limit
            &&& 0 < list.len() <= link.limit
            &&& list.last() == inserted
            &&& appended(edits).no_duplicates()
            &&& forall|id: nat| #[trigger] appended(edits).contains(id)
                    ==> owners.contains(id) && id != link.owner
            &&& never_removes(edits, inserted)
        },
        Retention::Found { list } => list.contains(inserted),
        Retention::Filled { list, .. } => 0 < link.limit && list.len() <= link.limit,
    }
}

proof fn final_list_links_new_node(link: LevelLink, inserted: nat)
    requires
        is_retained(link, inserted),
    ensures
        final_list(link, inserted).contains(inserted),
{
    match link.how {
        Retention::Edited { owners, edits, list } =>
            fallback_retained(list, owners, edits, link.limit, link.owner, inserted),
        Retention::Found { .. } => {},
        Retention::Filled { list, entry_only } =>
            entry_fallback_linked(list, link.limit, entry_only, inserted),
    }
}

/// `heal_connectivity_gaps`: cut each scanned list to its level's limit. A level
/// above the planned ones has an empty list, so there is nothing to cut.
pub open spec fn truncated(scanned: Seq<Seq<nat>>, links: Seq<LevelLink>) -> Seq<Seq<nat>> {
    Seq::new(scanned.len(), |level: int| if level < links.len() && scanned[level].len() > links[level].limit {
        scanned[level].take(links[level].limit as int)
    } else {
        scanned[level]
    })
}

/// Whether at most `limit` nodes can link to the new node at each level.
/// `linkers` names them: the update owners, or the entry in place of one.
pub open spec fn linkers_fit(
    slots: Slots, inserted: nat, linkers: Seq<Seq<nat>>, links: Seq<LevelLink>,
) -> bool {
    &&& linkers.len() == links.len()
    &&& forall|level: int| 0 <= level < links.len()
            ==> (#[trigger] linkers[level]).len() <= links[level].limit
    &&& forall|level: nat, node: nat|
            level < links.len() && node != inserted && #[trigger] links_to(slots, node, level, inserted)
                ==> linkers[level as int].contains(node)
}

/// Cutting the scanned lists to their limits loses no linking node.
proof fn truncation_drops_nothing(
    slots: Slots, inserted: nat, scanned: Seq<Seq<nat>>, linkers: Seq<Seq<nat>>, links: Seq<LevelLink>,
)
    requires
        scanned.len() >= links.len(),
        mirrors(slots, inserted, scanned),
        forall|level: int| 0 <= level < scanned.len() ==> (#[trigger] scanned[level]).no_duplicates(),
        linkers_fit(slots, inserted, linkers, links),
    ensures
        truncated(scanned, links) == scanned,
{
    assert forall|level: int| 0 <= level < scanned.len() implies
        truncated(scanned, links)[level] == #[trigger] scanned[level] by {
        if level < links.len() {
            let list = scanned[level];
            let able = linkers[level];
            assert forall|node: nat| list.to_set().contains(node)
                implies able.to_set().contains(node) by {
                assert(scanned[(level as nat) as int].contains(node));
                assert(links_to(slots, node, level as nat, inserted));
            }
            list.unique_seq_to_set();
            able.lemma_cardinality_of_set();
            vstd::set_lib::lemma_len_subset(list.to_set(), able.to_set());
        }
    }
    assert(truncated(scanned, links) =~= scanned);
}

/// One whole commit in the model: attach the new node, write the staged lists,
/// scan for the nodes that link back, cut to the limits and write the result.
///
/// Every step succeeds and one node is added. At every planned level the new
/// node has a link, and at every level it links to exactly the nodes that link to
/// it. `links` covers the planned levels, up to the lower of the new node's
/// `height` and the entry's. Any levels above those end empty.
///
/// The premises are what the Rust code must supply. `updates` find their lists.
/// Each level's chosen owner ends with the list that `Retention` describes, and
/// `scanned` lists each node that links to the new node once.
pub proof fn commit_links_new_node(
    slots: Slots, inserted: nat, height: nat, updates: Seq<Write>, links: Seq<LevelLink>,
    linkers: Seq<Seq<nat>>, scanned: Seq<Seq<nat>>,
)
    requires
        slots.dom().finite(),
        !slots.contains_key(inserted),
        links.len() <= height + 1,
        links.len() < height + 1 ==> forall|node: nat| #[trigger] slots.contains_key(node)
            ==> slots[node].len() <= links.len(),
        forall|i: int| 0 <= i < updates.len() && (#[trigger] updates[i]).required
            ==> has_level(slots, updates[i].node, updates[i].level),
        scanned.len() == height + 1,
        forall|level: int| 0 <= level < scanned.len() ==> (#[trigger] scanned[level]).no_duplicates(),
        ({
            let updated = write_all(attach(slots, inserted, height), updates)->0;
            &&& mirrors(updated, inserted, scanned)
            &&& linkers_fit(updated, inserted, linkers, links)
            &&& forall|level: int| 0 <= level < links.len() ==> {
                    let link = #[trigger] links[level];
                    &&& is_retained(link, inserted)
                    &&& link.owner != inserted
                    &&& has_level(updated, link.owner, level as nat)
                    &&& updated[link.owner][level] == final_list(link, inserted)
                }
        }),
    ensures
        ({
            let attached = attach(slots, inserted, height);
            let updated = write_all(attached, updates);
            let written = write_all(
                updated->0, new_node_writes(inserted, truncated(scanned, links), 0));
            &&& updated is Some
            &&& written is Some
            &&& (written->0).dom().len() == slots.dom().len() + 1
            &&& same_shape(attached, written->0)
            &&& forall|level: int| 0 <= level < links.len() ==>
                    links_to(written->0, inserted, level as nat, (#[trigger] links[level]).owner)
            &&& forall|level: int| links.len() <= level <= height ==>
                    (#[trigger] (written->0)[inserted][level]).len() == 0
            &&& forall|level: nat, node: nat| level <= height && node != inserted ==>
                    (#[trigger] links_to(written->0, inserted, level, node)
                        <==> links_to(written->0, node, level, inserted))
        }),
{
    let attached = attach(slots, inserted, height);
    commit_write_backs_succeed(slots, inserted, height, updates);
    let updated = write_all(attached, updates)->0;
    assert(attached.contains_key(inserted) && attached[inserted].len() == height + 1);
    assert(updated.contains_key(inserted) && updated[inserted].len() == height + 1);
    let owners = Seq::new(links.len(), |level: int| links[level].owner);
    assert forall|level: nat| level < owners.len() implies
        #[trigger] owners[level as int] != inserted
            && links_to(updated, owners[level as int], level, inserted) by {
        final_list_links_new_node(links[level as int], inserted);
    }
    truncation_drops_nothing(updated, inserted, scanned, linkers, links);
    new_node_links_are_mutual(updated, inserted, scanned, owners);
    new_node_lists_written(updated, inserted, scanned, 0);
    let written = updated.insert(inserted, scanned);
    assert(written.dom() =~= updated.dom());
    assert(same_shape(attached, written));
    assert forall|level: int| 0 <= level < links.len() implies
        links_to(written, inserted, level as nat, (#[trigger] links[level]).owner) by {
        assert(owners[(level as nat) as int] == links[level].owner);
    }
    assert forall|level: int| links.len() <= level <= height implies
        (#[trigger] written[inserted][level]).len() == 0 by {
        if scanned[level].len() > 0 {
            let node = scanned[level][0];
            assert(scanned[(level as nat) as int].contains(node));
            assert(has_level(updated, node, level as nat));
            assert(attached.contains_key(node) && slots.contains_key(node));
        }
    }
}

}
