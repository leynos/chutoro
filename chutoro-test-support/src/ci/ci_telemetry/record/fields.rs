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
    let label = disk_suffix(rest)?;
    if !is_disk_label(label) {
        return None;
    }
    Some(label.to_owned())
}

/// Strip the total or available suffix from a disk key's remainder.
fn disk_suffix(rest: &str) -> Option<&str> {
    if let Some(label) = rest.strip_suffix("_total_bytes") {
        return Some(label);
    }
    rest.strip_suffix("_available_bytes")
}

/// Report whether a checkpoint label is bounded and lower-case.
fn is_disk_label(label: &str) -> bool {
    if label.is_empty() {
        return false;
    }
    if label.len() > 24 {
        return false;
    }
    label
        .bytes()
        .enumerate()
        .all(|(index, byte)| is_disk_label_byte(index, byte))
}

/// Report whether one byte is allowed at `index` in a checkpoint label.
const fn is_disk_label_byte(index: usize, byte: u8) -> bool {
    if byte.is_ascii_lowercase() {
        return true;
    }
    if byte == b'-' {
        return true;
    }
    index != 0 && byte.is_ascii_digit()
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
    match kind {
        CacheKind::None => validate_no_cache(restore, reset, sccache),
        CacheKind::Archive => validate_archive_cache(restore, reset, sccache),
        CacheKind::Sccache => validate_sccache_cache(restore, reset, sccache),
    }
}

/// Validate a lane that declares no cache.
fn validate_no_cache(
    restore: CacheRestore,
    reset: CacheReset,
    sccache: SccacheStatus,
) -> Result<(), RecordError> {
    if restore != CacheRestore::NotApplicable {
        return Err(no_cache_error());
    }
    if reset != CacheReset::NotApplicable {
        return Err(no_cache_error());
    }
    if sccache != SccacheStatus::NotApplicable {
        return Err(no_cache_error());
    }
    Ok(())
}

/// The inconsistency reported for a lane that declares no cache.
const fn no_cache_error() -> RecordError {
    RecordError::Inconsistent("a lane without a cache must report no cache evidence")
}

/// Validate a lane that restores a tool archive.
fn validate_archive_cache(
    restore: CacheRestore,
    reset: CacheReset,
    sccache: SccacheStatus,
) -> Result<(), RecordError> {
    validate_restore_evidence(
        restore,
        "an archive cache carries restore evidence and no sccache evidence",
    )?;
    if reset != CacheReset::NotApplicable {
        return Err(RecordError::Inconsistent(
            "an archive cache carries restore evidence and no sccache evidence",
        ));
    }
    if sccache != SccacheStatus::NotApplicable {
        return Err(RecordError::Inconsistent(
            "an archive cache carries restore evidence and no sccache evidence",
        ));
    }
    Ok(())
}

/// Validate a lane that restores an sccache compiler cache.
fn validate_sccache_cache(
    restore: CacheRestore,
    reset: CacheReset,
    sccache: SccacheStatus,
) -> Result<(), RecordError> {
    validate_restore_evidence(
        restore,
        "an sccache lane carries restore and sccache evidence",
    )?;
    if reset != CacheReset::Success {
        return Err(RecordError::Inconsistent(
            "an sccache lane must reset its counters before reporting",
        ));
    }
    if sccache == SccacheStatus::NotApplicable {
        return Err(RecordError::Inconsistent(
            "an sccache lane carries restore and sccache evidence",
        ));
    }
    Ok(())
}

/// Validate that a cache kind carries a real restore classification.
const fn validate_restore_evidence(
    restore: CacheRestore,
    message: &'static str,
) -> Result<(), RecordError> {
    let valid = matches!(
        restore,
        CacheRestore::ExactHit
            | CacheRestore::PrefixHit
            | CacheRestore::Miss
            | CacheRestore::Failed
    );
    if valid {
        return Ok(());
    }
    Err(RecordError::Inconsistent(message))
}

/// Collect and validate the disk readings.
pub(super) fn disk_readings(
    fields: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, DiskReading>, RecordError> {
    let (totals, available) = split_disk_values(fields)?;
    pair_disk_values(totals, &available)
}

/// One lane's total and available disk byte maps.
type DiskValues = (BTreeMap<String, u64>, BTreeMap<String, u64>);

/// Split the disk fields into total and available maps.
fn split_disk_values(fields: &BTreeMap<String, String>) -> Result<DiskValues, RecordError> {
    let mut totals = BTreeMap::new();
    let mut available = BTreeMap::new();
    for (key, value) in fields {
        let Some(label) = disk_label(key) else {
            continue;
        };
        let parsed = parse_disk_value(value, key)?;
        if key.ends_with("_total_bytes") {
            totals.insert(label, parsed);
        } else {
            available.insert(label, parsed);
        }
    }
    if totals.len() > MAX_DISK_CHECKPOINTS {
        return Err(RecordError::TooManyDiskCheckpoints);
    }
    if available.len() > MAX_DISK_CHECKPOINTS {
        return Err(RecordError::TooManyDiskCheckpoints);
    }
    Ok((totals, available))
}

/// Parse one disk value, naming the key on failure.
fn parse_disk_value(value: &str, key: &str) -> Result<u64, RecordError> {
    value
        .parse::<u64>()
        .map_err(|_| RecordError::InvalidNumber(key.to_owned()))
}

/// Pair each total with its available reading and validate the pair.
fn pair_disk_values(
    totals: BTreeMap<String, u64>,
    available: &BTreeMap<String, u64>,
) -> Result<BTreeMap<String, DiskReading>, RecordError> {
    let mut readings = BTreeMap::new();
    for (label, total) in totals {
        let Some(free) = available.get(&label).copied() else {
            return Err(RecordError::IncompleteDiskReading(label));
        };
        if total == 0 {
            return Err(RecordError::ImpossibleDiskReading(label));
        }
        if free > total {
            return Err(RecordError::ImpossibleDiskReading(label));
        }
        readings.insert(
            label,
            DiskReading {
                total_bytes: total,
                available_bytes: free,
            },
        );
    }
    ensure_all_paired(&readings, available)?;
    Ok(readings)
}

/// Reject an available reading that has no total.
fn ensure_all_paired(
    readings: &BTreeMap<String, DiskReading>,
    available: &BTreeMap<String, u64>,
) -> Result<(), RecordError> {
    if readings.len() == available.len() {
        return Ok(());
    }
    let label = available
        .keys()
        .find(|label| !readings.contains_key(*label))
        .cloned()
        .unwrap_or_default();
    Err(RecordError::IncompleteDiskReading(label))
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
    let bounded = bounded_prefix(input);
    let mut workflow = None;
    let mut job = None;
    let mut matrix_axis = None;
    let mut matrix_value = None;
    for line in bounded.lines().take(64) {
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

/// Return at most the first record bound, on a character boundary.
fn bounded_prefix(input: &str) -> &str {
    if input.len() <= MAX_RECORD_BYTES {
        return input;
    }
    let mut end = MAX_RECORD_BYTES;
    while !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or("")
}
