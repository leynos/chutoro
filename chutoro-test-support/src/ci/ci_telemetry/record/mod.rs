//! Parse and validate the bounded key/value record a paid lane uploads.
//!
//! The record is the only lane-authored input the collector trusts, and it is
//! still treated as hostile: every key must be known, every value must fit a
//! closed enumeration or a bounded integer, and no cache key is representable.
//! A record that fails any rule is rejected whole; the lane then appears as
//! `record-invalid` rather than contributing partial evidence.

use std::collections::BTreeMap;

use thiserror::Error;

use super::schema::{
    CacheKind, CacheReset, CacheRestore, Event, EventArm, MAX_RECORD_BYTES, RunnerClass,
    RunnerEnvironment, SCHEMA_VERSION, SccacheStatus, is_identifier,
};

/// One disk reading, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiskReading {
    /// Filesystem size in bytes.
    pub total_bytes: u64,
    /// Free bytes at the reading.
    pub available_bytes: u64,
}

/// The identity a lane record claims.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct LaneKey {
    /// Workflow file name.
    pub workflow: String,
    /// Job identifier.
    pub job: String,
    /// Matrix axis, or `none`.
    pub matrix_axis: String,
    /// Matrix value, or `none`.
    pub matrix_value: String,
}

/// A fully validated lane record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneRecord {
    /// Schema version, always [`SCHEMA_VERSION`] for an accepted record.
    pub schema_version: u32,
    /// Workflow file name.
    pub workflow: String,
    /// Job identifier.
    pub job: String,
    /// Matrix axis, or `none`.
    pub matrix_axis: String,
    /// Matrix value, or `none`.
    pub matrix_value: String,
    /// Event that started the run.
    pub event: Event,
    /// Runner-selection arm the lane took.
    pub event_arm: EventArm,
    /// Billing class implied by the runner environment.
    pub runner_class: RunnerClass,
    /// Runner environment GitHub reported.
    pub runner_environment: RunnerEnvironment,
    /// Run identifier.
    pub run_id: u64,
    /// Run attempt identifier.
    pub run_attempt: u32,
    /// Cache kind the lane recorded.
    pub cache_kind: CacheKind,
    /// Cache restore classification.
    pub cache_restore: CacheRestore,
    /// sccache counter-reset outcome.
    pub cache_reset: CacheReset,
    /// Whether sccache statistics were captured.
    pub sccache_status: SccacheStatus,
    /// Disk readings keyed by checkpoint name.
    pub disk: BTreeMap<String, DiskReading>,
}

/// A problem with a lane record.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RecordError {
    /// The record exceeds the byte bound.
    #[error("the lane record exceeds its byte bound")]
    TooLarge,
    /// A line is malformed.
    #[error("the lane record contains a malformed line")]
    MalformedLine,
    /// A key is not in the closed schema.
    #[error("the lane record contains the unknown key {0:?}")]
    UnknownKey(String),
    /// A key is repeated.
    #[error("the lane record repeats the key {0:?}")]
    DuplicateKey(String),
    /// A value is not bounded.
    #[error("the lane record value for {0:?} is not bounded")]
    InvalidValue(String),
    /// A required key is absent.
    #[error("the lane record is missing the key {0:?}")]
    MissingKey(&'static str),
    /// A closed enumeration has an unknown value.
    #[error("the lane record has an unknown value for {0:?}")]
    UnknownEnum(&'static str),
    /// Two fields disagree.
    #[error("the lane record is inconsistent: {0}")]
    Inconsistent(&'static str),
    /// A number is not representable.
    #[error("the lane record number for {0:?} is not valid")]
    InvalidNumber(String),
    /// A disk checkpoint is over the bound.
    #[error("the lane record declares too many disk checkpoints")]
    TooManyDiskCheckpoints,
    /// A disk label is not bounded.
    #[error("the lane record names an invalid disk checkpoint {0:?}")]
    InvalidDiskLabel(String),
    /// One side of a disk reading is absent.
    #[error("the lane record has an incomplete disk reading {0:?}")]
    IncompleteDiskReading(String),
    /// The disk reading is impossible.
    #[error("the lane record has an impossible disk reading {0:?}")]
    ImpossibleDiskReading(String),
    /// The schema version is unsupported.
    #[error("the lane record schema version is {0}")]
    SchemaVersion(u32),
}

impl LaneRecord {
    /// Parse and validate a lane record.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] for any malformed line, unknown or repeated
    /// key, unbounded value, inconsistent enumeration, or impossible disk
    /// reading.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_test_support::ci::ci_telemetry::record::LaneRecord;
    ///
    /// let record = "\
    /// schema_version=1
    /// workflow=ci.yml
    /// job=build-test
    /// matrix_axis=none
    /// matrix_value=none
    /// event=pull_request
    /// event_arm=pull-request
    /// runner_class=paid
    /// runner_environment=self-hosted
    /// run_id=42
    /// run_attempt=1
    /// cache_kind=none
    /// cache_restore=not-applicable
    /// cache_reset=not-applicable
    /// sccache_status=not-applicable
    /// ";
    /// assert_eq!(LaneRecord::parse(record).expect("record must parse").run_id, 42);
    /// ```
    pub fn parse(input: &str) -> Result<Self, RecordError> {
        if input.len() > MAX_RECORD_BYTES {
            return Err(RecordError::TooLarge);
        }
        let mut fields = BTreeMap::new();
        let mut disk_labels = Vec::new();
        for line in input.lines() {
            let (key, value) = parse_line(line)?;
            if fields.contains_key(key) {
                return Err(RecordError::DuplicateKey(key.to_owned()));
            }
            if let Some(label) = disk_label(key) {
                register_label(&mut disk_labels, label)?;
            } else if !is_known_key(key) {
                return Err(RecordError::UnknownKey(key.to_owned()));
            }
            fields.insert(key.to_owned(), value.to_owned());
        }
        Self::from_fields(&fields)
    }

    /// Return this record's claimed identity.
    #[must_use]
    pub fn key(&self) -> LaneKey {
        LaneKey {
            workflow: self.workflow.clone(),
            job: self.job.clone(),
            matrix_axis: self.matrix_axis.clone(),
            matrix_value: self.matrix_value.clone(),
        }
    }

    /// Build a record from the parsed field map.
    fn from_fields(fields: &BTreeMap<String, String>) -> Result<Self, RecordError> {
        let schema_version = number::<u32>(fields, "schema_version")?;
        if schema_version != SCHEMA_VERSION {
            return Err(RecordError::SchemaVersion(schema_version));
        }
        let event = parse_enum::<Event>(fields, "event", Event::parse)?;
        let event_arm = parse_enum::<EventArm>(fields, "event_arm", EventArm::parse)?;
        if !event_arm.matches_event(event) {
            return Err(RecordError::Inconsistent("event and event_arm disagree"));
        }
        let runner_environment = parse_enum::<RunnerEnvironment>(
            fields,
            "runner_environment",
            RunnerEnvironment::parse,
        )?;
        let runner_class = parse_enum::<RunnerClass>(fields, "runner_class", RunnerClass::parse)?;
        if runner_environment.runner_class() != runner_class {
            return Err(RecordError::Inconsistent(
                "runner_class does not match runner_environment",
            ));
        }

        let cache_kind = parse_enum::<CacheKind>(fields, "cache_kind", CacheKind::parse)?;
        let cache_restore =
            parse_enum::<CacheRestore>(fields, "cache_restore", CacheRestore::parse)?;
        let cache_reset = parse_enum::<CacheReset>(fields, "cache_reset", CacheReset::parse)?;
        let sccache_status =
            parse_enum::<SccacheStatus>(fields, "sccache_status", SccacheStatus::parse)?;
        validate_cache(cache_kind, cache_restore, cache_reset, sccache_status)?;

        let run_id = number::<u64>(fields, "run_id")?;
        let run_attempt = number::<u32>(fields, "run_attempt")?;
        if run_id == 0 || run_attempt == 0 {
            return Err(RecordError::InvalidNumber(
                "run_id or run_attempt".to_owned(),
            ));
        }

        let record = Self {
            schema_version,
            workflow: text(fields, "workflow")?,
            job: text(fields, "job")?,
            matrix_axis: text(fields, "matrix_axis")?,
            matrix_value: text(fields, "matrix_value")?,
            event,
            event_arm,
            runner_class,
            runner_environment,
            run_id,
            run_attempt,
            cache_kind,
            cache_restore,
            cache_reset,
            sccache_status,
            disk: disk_readings(fields)?,
        };
        record.validate_identity_values()?;
        Ok(record)
    }

    /// Validate the identifier-shaped fields.
    fn validate_identity_values(&self) -> Result<(), RecordError> {
        validate_identifier("workflow", &self.workflow)?;
        validate_identifier("job", &self.job)?;
        validate_identifier("matrix_axis", &self.matrix_axis)?;
        validate_identifier("matrix_value", &self.matrix_value)?;
        validate_matrix_pair(&self.matrix_axis, &self.matrix_value)?;
        validate_event_arm(self)
    }
}

/// Validate that a fallback arm was assigned a GitHub-hosted runner.
fn validate_event_arm(record: &LaneRecord) -> Result<(), RecordError> {
    let fallback = matches!(
        record.event_arm,
        EventArm::ForkFallback | EventArm::DependabotFallback
    );
    if !fallback {
        return Ok(());
    }
    if record.runner_environment == RunnerEnvironment::GitHubHosted {
        return Ok(());
    }
    Err(RecordError::Inconsistent(
        "a fallback arm must use GitHub hosting",
    ))
}

/// Validate one identifier-shaped field.
fn validate_identifier(name: &'static str, value: &str) -> Result<(), RecordError> {
    if is_identifier(value) {
        return Ok(());
    }
    Err(RecordError::InvalidValue(name.to_owned()))
}

/// Validate that the matrix axis and value agree about being absent.
fn validate_matrix_pair(axis: &str, value: &str) -> Result<(), RecordError> {
    if axis == "none" {
        if value == "none" {
            return Ok(());
        }
        return Err(RecordError::Inconsistent(
            "a non-matrix lane must use none for its matrix value",
        ));
    }
    if value == "none" {
        return Err(RecordError::Inconsistent(
            "a matrix lane must name its matrix value",
        ));
    }
    Ok(())
}

mod fields;

pub use fields::{LenientIdentity, lenient_identity};
use fields::{
    disk_label, disk_readings, is_known_key, number, parse_enum, parse_line, register_label, text,
    validate_cache,
};

#[cfg(test)]
mod tests;
