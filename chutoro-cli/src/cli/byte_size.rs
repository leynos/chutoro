//! Shared human-readable byte-size parsing for CLI configuration.
//!
//! The `--max-bytes` flag, TOML configuration files, and environment variables
//! all accept the same suffixes through [`ByteSize`]. Keeping the grammar in
//! one module prevents the three sources from drifting apart.

use std::fmt;
use std::str::FromStr;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A byte count that accepts human-readable suffixes in every configuration
/// source.
///
/// The command-line parser and the file and environment deserializers share
/// [`parse_byte_size`], so `2G`, `2GB`, `2GiB`, and `2147483648` all describe
/// the same value.
#[derive(Debug, Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ByteSize(u64);

impl ByteSize {
    /// Wrap a raw byte count.
    #[must_use]
    pub(crate) const fn new(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Return the raw byte count.
    #[must_use]
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

impl FromStr for ByteSize {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        parse_byte_size(value).map(Self)
    }
}

impl Serialize for ByteSize {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u64(self.0)
    }
}

impl<'de> Deserialize<'de> for ByteSize {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(ByteSizeVisitor)
    }
}

/// Visitor accepting either a raw integer or a suffixed size string.
struct ByteSizeVisitor;

impl Visitor<'_> for ByteSizeVisitor {
    type Value = ByteSize;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a byte count or a human-readable size such as `2G`")
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(ByteSize(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        u64::try_from(value)
            .map(ByteSize)
            .map_err(|_| E::custom("byte size must not be negative"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        parse_byte_size(value).map(ByteSize).map_err(E::custom)
    }
}

/// Parse a human-readable byte size such as `"512M"` or `"2G"` into a `u64`.
///
/// Recognized suffixes (case-insensitive): `K`/`KB`/`KiB`, `M`/`MB`/`MiB`,
/// `G`/`GB`/`GiB`, `T`/`TB`/`TiB`. Plain integers are treated as bytes.
///
/// # Errors
/// Returns a diagnostic when the value is empty, has no numeric prefix, names
/// an unknown suffix, or overflows `u64`.
pub(crate) fn parse_byte_size(value: &str) -> Result<u64, String> {
    let trimmed_value = value.trim();
    if trimmed_value.is_empty() {
        return Err("byte size must not be empty".to_owned());
    }

    // Split into leading digits and trailing suffix.
    let split = trimmed_value
        .find(|ch: char| !ch.is_ascii_digit())
        .unwrap_or(trimmed_value.len());
    let (num_part, suffix) = trimmed_value.split_at(split);

    let base: u64 = num_part
        .parse()
        .map_err(|err| format!("invalid byte size `{num_part}`: {err}"))?;

    let multiplier = suffix_multiplier(suffix)?;

    base.checked_mul(multiplier)
        .ok_or_else(|| "byte size overflows u64".to_owned())
}

/// Map a byte-size suffix to its multiplier in bytes.
fn suffix_multiplier(suffix: &str) -> Result<u64, String> {
    match suffix.trim().to_ascii_lowercase().as_str() {
        "" => Ok(1_u64),
        "k" | "kb" | "kib" => Ok(1024),
        "m" | "mb" | "mib" => Ok(1024 * 1024),
        "g" | "gb" | "gib" => Ok(1024 * 1024 * 1024),
        "t" | "tb" | "tib" => Ok(1024_u64 * 1024 * 1024 * 1024),
        other => Err(format!("unknown size suffix: `{other}`")),
    }
}
