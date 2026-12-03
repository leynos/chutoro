//! Field-level parsing and validation for the lane record.
//!
//! The record is hostile input, so every helper here rejects rather than
//! repairs. Keys are closed, values are bounded, and the disk readings must
//! form complete and possible pairs.

use std::collections::BTreeMap;

use super::super::schema::{
    CacheKind, CacheReset, CacheRestore, MAX_DISK_CHECKPOINTS, MAX_FIELD_CHARS, MAX_RECORD_BYTES,
    SccacheStatus,
};
use super::{DiskReading, RecordError};

/// Register a disk checkpoint label, rejecting one over the bound.
pub(super) fn register_label(labels: &mut Vec<String>, label: String) -> Result<(), RecordError> {
    if labels.contains(&label) {
        return Ok(());
    }
    if labels.len() == MAX_DISK_CHECKPOINTS {
        return Err(RecordError::TooManyDiskCheckpoints);
    }
    labels.push(label);
    Ok(())
}

/// Parse one `key=value` line.
pub(super) fn parse_line(line: &str) -> Result<(&str, &str), RecordError> {
    if line.is_empty() || line.len() > MAX_FIELD_CHARS + 64 {
        return Err(RecordError::MalformedLine);
    }
    let (key, value) = line.split_once('=').ok_or(RecordError::MalformedLine)?;
    if !is_key(key) || !is_value(value) {
        return Err(RecordError::MalformedLine);
    }
    Ok((key, value))
}

/// Report whether `key` is a syntactically valid record key.
fn is_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 48
        && key.bytes().enumerate().all(|(index, byte)| match index {
            0 => byte.is_ascii_lowercase(),
            _ => byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-'),
        })
}

/// Report whether `value` is a syntactically valid record value.
fn is_value(value: &str) -> bool {
    !value.is_empty()
        && value.chars().count() <= MAX_FIELD_CHARS
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
}

/// Report whether `key` is one of the fixed schema keys.
pub(super) fn is_known_key(key: &str) -> bool {
    matches!(
        key,
        "schema_version"
            | "workflow"
            | "job"
            | "matrix_axis"
            | "matrix_value"
            | "event"
            | "event_arm"
            | "runner_class"
            | "runner_environment"
            | "run_id"
            | "run_attempt"
            | "cache_kind"
            | "cache_restore"
            | "cache_reset"
            | "sccache_status"
    ) || disk_label(key).is_some()
}

/// Return the checkpoint label for a disk key, if it is one.
pub(super) fn disk_label(key: &str) -> Option<String> {
    let rest = key.strip_prefix("disk_")?;
    let label = rest
        .strip_suffix("_total_bytes")
        .or_else(|| rest.strip_suffix("_available_bytes"))?;
    if label.is_empty()
        || label.len() > 24
        || !label.bytes().enumerate().all(|(index, byte)| match index {
            0 => byte.is_ascii_lowercase(),
            _ => byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-',
        })
    {
        return None;
    }
    Some(label.to_owned())
}

/// Read a required textual field.
pub(super) fn text(
    fields: &BTreeMap<String, String>,
    key: &'static str,
) -> Result<String, RecordError> {
    fields.get(key).cloned().ok_or(RecordError::MissingKey(key))
}

/// Read a required number field.
pub(super) fn number<T>(
    fields: &BTreeMap<String, String>,
    key: &'static str,
) -> Result<T, RecordError>
where
    T: std::str::FromStr,
{
    let raw = text(fields, key)?;
    raw.parse::<T>()
        .map_err(|_| RecordError::InvalidNumber(key.to_owned()))
}

/// Read a required closed enumeration field.
pub(super) fn parse_enum<T>(
    fields: &BTreeMap<String, String>,
    key: &'static str,
    parser: fn(&str) -> Option<T>,
) -> Result<T, RecordError> {
    let raw = text(fields, key)?;
    parser(&raw).ok_or(RecordError::UnknownEnum(key))
}

/// Validate the cache field combination.
pub(super) fn validate_cache(
    kind: CacheKind,
    restore: CacheRestore,
    reset: CacheReset,
    sccache: SccacheStatus,
) -> Result<(), RecordError> {
    let restore_ok = matches!(
        restore,
        CacheRestore::ExactHit
            | CacheRestore::PrefixHit
            | CacheRestore::Miss
            | CacheRestore::Failed
    );
    match kind {
        CacheKind::None => {
            if restore != CacheRestore::NotApplicable
                || reset != CacheReset::NotApplicable
                || sccache != SccacheStatus::NotApplicable
            {
                return Err(RecordError::Inconsistent(
                    "a lane without a cache must report no cache evidence",
                ));
            }
        }
        CacheKind::Archive => {
            if !restore_ok
                || reset != CacheReset::NotApplicable
                || sccache != SccacheStatus::NotApplicable
            {
                return Err(RecordError::Inconsistent(
                    "an archive cache carries restore evidence and no sccache evidence",
                ));
            }
        }
        CacheKind::Sccache => {
            if !restore_ok || sccache == SccacheStatus::NotApplicable {
                return Err(RecordError::Inconsistent(
                    "an sccache lane carries restore and sccache evidence",
                ));
            }
        }
    }
    Ok(())
}

/// Collect and validate the disk readings.
pub(super) fn disk_readings(
    fields: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, DiskReading>, RecordError> {
    let mut totals = BTreeMap::new();
    let mut available = BTreeMap::new();
    for (key, value) in fields {
        let Some(label) = disk_label(key) else {
            continue;
        };
        let parsed = value
            .parse::<u64>()
            .map_err(|_| RecordError::InvalidNumber(key.clone()))?;
        if key.ends_with("_total_bytes") {
            totals.insert(label, parsed);
        } else {
            available.insert(label, parsed);
        }
    }
    if totals.len() > MAX_DISK_CHECKPOINTS || available.len() > MAX_DISK_CHECKPOINTS {
        return Err(RecordError::TooManyDiskCheckpoints);
    }
    let mut readings = BTreeMap::new();
    for (label, total) in totals {
        let free = available
            .get(&label)
            .copied()
            .ok_or_else(|| RecordError::IncompleteDiskReading(label.clone()))?;
        if total == 0 || free > total {
            return Err(RecordError::ImpossibleDiskReading(label.clone()));
        }
        readings.insert(
            label,
            DiskReading {
                total_bytes: total,
                available_bytes: free,
            },
        );
    }
    if readings.len() != available.len() {
        let label = available
            .keys()
            .find(|label| !readings.contains_key(*label))
            .cloned()
            .unwrap_or_default();
        return Err(RecordError::IncompleteDiskReading(label));
    }
    Ok(readings)
}

/// An identity recovered from a malformed record, for attribution only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LenientIdentity {
    /// Workflow file name, when it was readable.
    pub workflow: String,
    /// Job identifier, when it was readable.
    pub job: String,
    /// Matrix axis, defaulted to `none`.
    pub matrix_axis: String,
    /// Matrix value, defaulted to `none`.
    pub matrix_value: String,
}

/// Recover enough identity from a malformed record to attribute the failure.
///
/// This never validates a record and never supplies evidence. It exists so a
/// corrupt record can make its own lane `record-invalid` instead of
/// disappearing, while an unattributable file is ignored.
#[must_use]
pub fn lenient_identity(input: &str) -> Option<LenientIdentity> {
    if input.len() > MAX_RECORD_BYTES {
        return None;
    }
    let mut workflow = None;
    let mut job = None;
    let mut matrix_axis = None;
    let mut matrix_value = None;
    for line in input.lines().take(64) {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if !is_value(value) {
            continue;
        }
        match key {
            "workflow" => workflow = Some(value.to_owned()),
            "job" => job = Some(value.to_owned()),
            "matrix_axis" => matrix_axis = Some(value.to_owned()),
            "matrix_value" => matrix_value = Some(value.to_owned()),
            _ => {}
        }
    }
    Some(LenientIdentity {
        workflow: workflow?,
        job: job?,
        matrix_axis: matrix_axis.unwrap_or_else(|| "none".to_owned()),
        matrix_value: matrix_value.unwrap_or_else(|| "none".to_owned()),
    })
}
