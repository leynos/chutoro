//! Bounded linear-scan substitutes for hash collections under Kani.
//!
//! Kani makes the default hasher's random state symbolic even when every key
//! is concrete, so a real `HashMap`/`HashSet` on a proof path buys an
//! intractable `SipHash` formula before the insertion invariant is reached.
//! The types here preserve the small set of operations the staging and commit
//! paths call, using ordered vectors and linear scans. They are compiled only
//! for Kani and for the ordinary tests that pin their semantics; production
//! builds keep the standard collections.
//!
//! The substitute is deliberately not a general-purpose collection. It exists
//! for bounded proof fixtures whose staging and trim lists hold a handful of
//! entries. Adding an operation here requires a corresponding ordinary test
//! and, if it changes the semantics the insertion path relies on, a ledger
//! entry.

use std::iter::FromIterator;

/// Map with the subset of `HashMap` behaviour used by insertion staging.
///
/// Entries keep insertion order, so `drain` is deterministic. That is a
/// representation difference from `HashMap`, whose iteration order is
/// unspecified; the insertion paths must not depend on either order, and the
/// equivalence tests pin the operations they do rely on.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BoundedMap<K, V> {
    /// Key-value pairs in insertion order.
    entries: Vec<(K, V)>,
}

impl<K: PartialEq, V> BoundedMap<K, V> {
    /// Creates an empty map.
    pub(super) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns the number of entries.
    pub(super) const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Inserts a pair, replacing and returning the previous value for `key`.
    pub(super) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let Some((_, existing)) = self
            .entries
            .iter_mut()
            .find(|(candidate, _)| *candidate == key)
        else {
            self.entries.push((key, value));
            return None;
        };
        Some(std::mem::replace(existing, value))
    }

    /// Returns mutable access to the value stored for `key`.
    pub(super) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.entries
            .iter_mut()
            .find_map(|(candidate, value)| (candidate == key).then_some(value))
    }

    /// Removes and returns the value stored for `key`.
    pub(super) fn remove(&mut self, key: &K) -> Option<V> {
        let position = self
            .entries
            .iter()
            .position(|(candidate, _)| candidate == key)?;
        Some(self.entries.remove(position).1)
    }

    /// Removes every entry, yielding them in insertion order.
    pub(super) fn drain(&mut self) -> std::vec::Drain<'_, (K, V)> {
        self.entries.drain(..)
    }
}

impl<K: PartialEq, V> FromIterator<(K, V)> for BoundedMap<K, V> {
    /// Collects pairs with the same replace-on-duplicate semantics as
    /// `HashMap`.
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::new();
        for (key, value) in iter {
            let _ = map.insert(key, value);
        }
        map
    }
}

/// Set with the subset of `HashSet` behaviour used by insertion staging.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct BoundedSet<T> {
    /// Members in insertion order.
    items: Vec<T>,
}

impl<T: PartialEq> BoundedSet<T> {
    /// Creates an empty set.
    pub(super) const fn new() -> Self {
        Self { items: Vec::new() }
    }

    /// Returns the number of members.
    pub(super) const fn len(&self) -> usize {
        self.items.len()
    }

    /// Inserts `item`, returning whether it was newly added.
    pub(super) fn insert(&mut self, item: T) -> bool {
        if self.items.contains(&item) {
            return false;
        }
        self.items.push(item);
        true
    }

    /// Reports whether `item` is a member.
    pub(super) fn contains(&self, item: &T) -> bool {
        self.items.contains(item)
    }
}

impl<T: PartialEq> FromIterator<T> for BoundedSet<T> {
    /// Collects items, discarding repeats.
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut set = Self::new();
        for item in iter {
            let _ = set.insert(item);
        }
        set
    }
}

#[cfg(test)]
mod tests {
    //! Ordinary tests pinning the substitute's collection semantics.

    use super::{BoundedMap, BoundedSet};

    /// Pins map replacement, lookup, removal, drainage, and collection.
    #[test]
    fn bounded_map_matches_the_operations_insertion_uses() {
        let mut map: BoundedMap<(usize, usize), Vec<usize>> = BoundedMap::new();
        assert_eq!(map.insert((0, 1), vec![2]), None);
        assert_eq!(map.insert((0, 1), vec![3]), Some(vec![2]));
        assert_eq!(map.len(), 1);
        assert_eq!(map.get_mut(&(0, 1)), Some(&mut vec![3]));
        assert_eq!(map.get_mut(&(9, 9)), None);

        let mut collected: BoundedMap<usize, usize> =
            [(1, 2), (1, 3), (2, 4)].into_iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected.get_mut(&1), Some(&mut 3));

        let mut drained = map.drain().collect::<Vec<_>>();
        drained.sort_unstable();
        assert_eq!(drained, vec![((0, 1), vec![3])]);
        assert_eq!(map.len(), 0);

        assert_eq!(map.insert((4, 5), vec![6]), None);
        assert_eq!(map.remove(&(4, 5)), Some(vec![6]));
        assert_eq!(map.remove(&(4, 5)), None);
    }

    /// Pins set membership, duplicate rejection, and collection.
    #[test]
    fn bounded_set_matches_the_operations_insertion_uses() {
        let mut set = BoundedSet::new();
        assert!(set.insert(7));
        assert!(!set.insert(7));
        assert_eq!(set.len(), 1);
        assert!(set.contains(&7));
        assert!(!set.contains(&8));

        let collected: BoundedSet<usize> = [3, 3, 1].into_iter().collect();
        assert!(collected.contains(&3));
        assert!(collected.contains(&1));
    }
}
