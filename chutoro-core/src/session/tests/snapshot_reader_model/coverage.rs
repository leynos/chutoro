//! Pure coverage classification for generated publication histories.
//!
//! The classifier walks an operation history without running it. It mirrors
//! only the reader vector's length and each slot's origin, so it can decide
//! the three static coverage classes the suite requires; the fourth class, a
//! failing refresh that returned an error, is observed at run time.

use super::Op;

/// Coverage classes the suite must exercise at least once.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Coverage {
    /// A reader existed before at least two later successful refreshes.
    pub(super) reader_before_two_refreshes: bool,
    /// A retained snapshot was followed by a successful refresh.
    pub(super) snapshot_held_across_refresh: bool,
    /// A cloned reader loaded after a refresh published following the clone.
    pub(super) cloned_reader_observes_later_refresh: bool,
}

/// One simulated reader slot used by the pure coverage classifier.
#[derive(Clone, Copy, Debug)]
struct ReaderSlot {
    /// Whether the slot came from `CloneReader`.
    is_clone: bool,
    /// Refreshes that had succeeded when the slot was created.
    created_after_refreshes: u64,
}

/// Walk state for the pure coverage classifier.
#[derive(Debug, Default)]
struct ClassifierState {
    /// Coverage classes found so far.
    coverage: Coverage,
    /// Simulated reader slots, mirroring the runtime reader vector.
    readers: Vec<ReaderSlot>,
    /// Successful refreshes the history guarantees so far.
    refreshes: u64,
    /// Whether a retained snapshot is waiting for a later refresh.
    held_since_refresh: bool,
}

impl ClassifierState {
    /// Applies one operation to the walk state.
    fn observe(&mut self, op: &Op) {
        match op {
            Op::Refresh => self.refresh(),
            Op::NewReader => self.readers.push(ReaderSlot {
                is_clone: false,
                created_after_refreshes: self.refreshes,
            }),
            Op::CloneReader(index) => self.clone_reader(*index),
            Op::Load(index) => self.load(*index),
            Op::HoldSnapshot(_) => self.held_since_refresh = true,
            Op::AppendNext(_) | Op::FailingRefresh | Op::SessionRead => {}
        }
    }

    /// Records a guaranteed successful refresh.
    fn refresh(&mut self) {
        self.refreshes = self.refreshes.saturating_add(1);
        if self.held_since_refresh {
            self.coverage.snapshot_held_across_refresh = true;
        }
    }

    /// Records a clone of the selected reader, if one exists.
    fn clone_reader(&mut self, index: usize) {
        if self.select(index).is_some() {
            self.readers.push(ReaderSlot {
                is_clone: true,
                created_after_refreshes: self.refreshes,
            });
        }
    }

    /// Records a load through the selected reader and any clone observation.
    fn load(&mut self, index: usize) {
        let observed_later_refresh = self
            .select(index)
            .is_some_and(|slot| slot.is_clone && self.refreshes > slot.created_after_refreshes);
        if observed_later_refresh {
            self.coverage.cloned_reader_observes_later_refresh = true;
        }
    }

    /// Selects a simulated reader slot without dividing by zero.
    fn select(&self, index: usize) -> Option<&ReaderSlot> {
        self.readers.get(index.checked_rem(self.readers.len())?)
    }

    /// Returns the coverage classes the history exercised.
    fn finish(&self) -> Coverage {
        let mut coverage = self.coverage;
        if self
            .readers
            .iter()
            .any(|slot| self.refreshes >= slot.created_after_refreshes.saturating_add(2))
        {
            coverage.reader_before_two_refreshes = true;
        }
        coverage
    }
}

/// Assigns coverage classes to a generated history without running it.
pub(super) fn classify(ops: &[Op]) -> Coverage {
    let mut state = ClassifierState::default();
    for op in ops {
        state.observe(op);
    }
    state.finish()
}
