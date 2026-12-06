//! Scalar-tolerant deserialization for the CLI's data-source name.
//!
//! `OrthoConfig`'s environment provider parses an unquoted `7` as a number
//! and `true` as a boolean. A source name is textual in every case, so this
//! module accepts those scalar forms and preserves their spelling instead of
//! failing the configuration load.

use std::fmt;

use serde::Deserializer;
use serde::de::{self, Visitor};

/// Deserialize an optional source name from any scalar representation.
///
/// `OrthoConfig`'s environment provider parses an unquoted `7` as a number and
/// `true` as a boolean. A source name is textual in every case, so accept
/// those scalar forms and preserve their spelling instead of failing the load.
pub(super) fn deserialize_name<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(NameOptionVisitor)
}

/// Visitor for an optional source name.
struct NameOptionVisitor;

impl<'de> Visitor<'de> for NameOptionVisitor {
    type Value = Option<String>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a source name string, number, or boolean")
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(None)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(NameVisitor).map(Some)
    }
}

/// Visitor rendering one scalar source-name value as text.
struct NameVisitor;

impl Visitor<'_> for NameVisitor {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a source name string, number, or boolean")
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_owned())
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_string())
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_string())
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_string())
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(value.to_string())
    }
}
