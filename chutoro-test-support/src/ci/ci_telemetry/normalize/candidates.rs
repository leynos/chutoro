//! Classify the lane artefacts a run attempt uploaded.
//!
//! A record counts only when its identity is one the run's inventory expects
//! and its run and attempt match. Duplicates and parse failures are recorded
//! so the observation can report why a lane has no usable evidence. This
//! module never builds an observation itself.

use std::collections::{BTreeMap, BTreeSet};

use super::super::inventory::Workflow;
use super::super::record::{LaneKey, LaneRecord, lenient_identity};
use super::super::rest::Run;
use super::{Artefact, Instance};

/// A valid record matched to its instance.
pub(super) struct Candidate {
    /// The parsed record.
    pub(super) record: LaneRecord,
    /// The sccache payload from the same artefact, when present.
    pub(super) sccache: Option<String>,
}

/// The records collected for one run, indexed by identity.
#[derive(Default)]
pub(super) struct Candidates {
    /// Identities the run's inventory lanes expect.
    expected: BTreeSet<LaneKey>,
    /// Records that parsed and matched an instance.
    pub(super) valid: BTreeMap<LaneKey, Candidate>,
    /// Identities whose only record failed to parse or match the attempt.
    pub(super) invalid: BTreeSet<LaneKey>,
    /// Identities claimed by more than one valid record.
    pub(super) duplicate: BTreeSet<LaneKey>,
}

impl Candidates {
    /// Collect and classify the artefacts against the expected identities.
    pub(super) fn collect(
        workflow: &Workflow,
        run: &Run,
        instances: &[Instance<'_>],
        artefacts: &[Artefact],
    ) -> Self {
        let mut candidates = Self {
            expected: instances
                .iter()
                .map(|instance| instance.key(workflow))
                .collect(),
            ..Self::default()
        };
        for artefact in artefacts {
            candidates.add(run, artefact);
        }
        candidates
    }

    /// Classify one artefact.
    fn add(&mut self, run: &Run, artefact: &Artefact) {
        match LaneRecord::parse(&artefact.record) {
            Ok(record) => self.add_valid(run, artefact, record),
            Err(_) => self.add_invalid(&artefact.record),
        }
    }

    /// Classify a record that parsed.
    fn add_valid(&mut self, run: &Run, artefact: &Artefact, record: LaneRecord) {
        let key = record.key();
        if !self.expected.contains(&key) {
            return;
        }
        if record.run_id != run.id || record.run_attempt != run.run_attempt {
            self.invalid.insert(key);
            return;
        }
        if self.valid.contains_key(&key) {
            self.duplicate.insert(key);
            return;
        }
        self.valid.insert(
            key,
            Candidate {
                record,
                sccache: artefact.sccache.clone(),
            },
        );
    }

    /// Attribute an unparseable record to its lane, if its identity survives.
    fn add_invalid(&mut self, record: &str) {
        let Some(identity) = lenient_identity(record) else {
            return;
        };
        let key = LaneKey {
            workflow: identity.workflow,
            job: identity.job,
            matrix_axis: identity.matrix_axis,
            matrix_value: identity.matrix_value,
        };
        if self.expected.contains(&key) && !self.valid.contains_key(&key) {
            self.invalid.insert(key);
        }
    }
}
