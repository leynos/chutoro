//! Parse the sccache statistics payload a compiler-cache lane uploads.
//!
//! The pinned sccache release reports compile requests and per-language hit
//! and miss maps as JSON. This module sums those maps, keeps the cache size
//! when the server reports one, and derives the hit rate from hits over hits
//! plus misses. The raw JSON stays an opaque artefact; only these bounded
//! numbers are published.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use super::schema::MAX_SCCACHE_BYTES;

/// The bounded figures read from one sccache statistics payload.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SccacheStats {
    /// Compile requests the server saw in this run.
    pub compile_requests: u64,
    /// Requests served from the cache.
    pub cache_hits: u64,
    /// Requests that missed the cache.
    pub cache_misses: u64,
    /// Bytes currently stored, when the server reports a size.
    pub size_bytes: Option<u64>,
    /// Configured cache bound in bytes, when the server reports one.
    pub max_size_bytes: Option<u64>,
    /// `cache_hits / (cache_hits + cache_misses)`, or `None` for a zero
    /// denominator.
    pub hit_rate: Option<f64>,
}

/// A problem with an sccache statistics payload.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SccacheError {
    /// The payload exceeds the byte bound.
    #[error("the sccache statistics payload exceeds its byte bound")]
    TooLarge,
    /// The payload is not JSON.
    #[error("the sccache statistics payload is not JSON")]
    NotJson,
    /// The payload lacks the `stats` object.
    #[error("the sccache statistics payload has no stats object")]
    NoStats,
    /// A counter is not a non-negative integer.
    #[error("the sccache statistics payload has an invalid {0} counter")]
    InvalidCounter(&'static str),
}

impl SccacheStats {
    /// Parse one statistics payload.
    ///
    /// # Errors
    ///
    /// Returns [`SccacheError`] when the payload is too large, is not JSON,
    /// lacks `stats`, or carries a counter that is not a non-negative
    /// integer.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_test_support::ci::ci_telemetry::sccache::SccacheStats;
    ///
    /// let payload = r#"{"stats":{"compile_requests":4,
    ///   "cache_hits":{"counts":{"Rust":3}},
    ///   "cache_misses":{"counts":{"Rust":1}}},"cache_size":1024}"#;
    /// let stats = SccacheStats::parse(payload).expect("payload must parse");
    /// assert_eq!(stats.cache_hits, 3);
    /// assert_eq!(stats.hit_rate, Some(0.75));
    /// ```
    pub fn parse(input: &str) -> Result<Self, SccacheError> {
        if input.len() > MAX_SCCACHE_BYTES {
            return Err(SccacheError::TooLarge);
        }
        let document: Value = serde_json::from_str(input).map_err(|_| SccacheError::NotJson)?;
        let stats = document
            .get("stats")
            .and_then(Value::as_object)
            .ok_or(SccacheError::NoStats)?;
        let compile_requests = counter(stats.get("compile_requests"), "compile_requests")?;
        let cache_hits = counter(stats.get("cache_hits"), "cache_hits")?;
        let cache_misses = counter(stats.get("cache_misses"), "cache_misses")?;
        let denominator = cache_hits
            .checked_add(cache_misses)
            .ok_or(SccacheError::InvalidCounter("cache_hits"))?;
        Ok(Self {
            compile_requests,
            cache_hits,
            cache_misses,
            size_bytes: optional_counter(document.get("cache_size"), "cache_size")?,
            max_size_bytes: optional_counter(document.get("max_cache_size"), "max_cache_size")?,
            hit_rate: hit_rate(cache_hits, denominator),
        })
    }
}

/// Read a required counter, which may be a number or a per-tool map.
fn counter(value: Option<&Value>, name: &'static str) -> Result<u64, SccacheError> {
    match value {
        Some(Value::Number(number)) => number.as_u64().ok_or(SccacheError::InvalidCounter(name)),
        Some(Value::Object(map)) => {
            let counts = map
                .get("counts")
                .and_then(Value::as_object)
                .ok_or(SccacheError::InvalidCounter(name))?;
            counts.values().try_fold(0u64, |total, entry| {
                let number = entry.as_u64().ok_or(SccacheError::InvalidCounter(name))?;
                total
                    .checked_add(number)
                    .ok_or(SccacheError::InvalidCounter(name))
            })
        }
        // A counter the server omits is a zero, not a parse failure: older
        // payloads leave an unused counter out entirely.
        None => Ok(0),
        Some(_) => Err(SccacheError::InvalidCounter(name)),
    }
}

/// Read an optional counter, treating `null` as absent.
fn optional_counter(
    value: Option<&Value>,
    name: &'static str,
) -> Result<Option<u64>, SccacheError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or(SccacheError::InvalidCounter(name)),
        Some(_) => Err(SccacheError::InvalidCounter(name)),
    }
}

/// Derive the hit rate, or `None` when nothing was consulted.
#[expect(
    clippy::cast_precision_loss,
    clippy::float_arithmetic,
    reason = "the published field is a JSON ratio; compile counters are far below 2^53"
)]
fn hit_rate(hits: u64, denominator: u64) -> Option<f64> {
    if denominator == 0 {
        return None;
    }
    Some(hits as f64 / denominator as f64)
}

#[cfg(test)]
mod tests {
    //! Tests for the sccache statistics parser.

    use super::*;

    #[test]
    fn per_language_maps_are_summed() {
        let stats = SccacheStats::parse(
            r#"{"stats":{"compile_requests":10,
                "cache_hits":{"counts":{"Rust":7,"C/C++":1}},
                "cache_misses":{"counts":{"Rust":2}}},"cache_size":2048,
                "max_cache_size":4096}"#,
        )
        .expect("payload must parse");
        assert_eq!(stats.compile_requests, 10);
        assert_eq!(stats.cache_hits, 8);
        assert_eq!(stats.cache_misses, 2);
        assert_eq!(stats.size_bytes, Some(2048));
        assert_eq!(stats.max_size_bytes, Some(4096));
        assert_eq!(stats.hit_rate, Some(0.8));
    }

    #[test]
    fn a_zero_denominator_has_no_hit_rate() {
        let stats = SccacheStats::parse(
            r#"{"stats":{"compile_requests":0,"cache_hits":{"counts":{}},
                "cache_misses":{"counts":{}}},"cache_size":null}"#,
        )
        .expect("payload must parse");
        assert_eq!(stats.hit_rate, None);
        assert_eq!(stats.size_bytes, None);
    }

    #[test]
    fn absent_counters_are_zero() {
        let stats =
            SccacheStats::parse(r#"{"stats":{"compile_requests":0}}"#).expect("payload must parse");
        assert_eq!(stats.cache_hits, 0);
        assert_eq!(stats.cache_misses, 0);
    }

    #[test]
    fn an_overflowing_hit_and_miss_total_is_rejected() {
        let payload = r#"{"stats":{"compile_requests":1,
            "cache_hits":{"counts":{"Rust":18446744073709551615}},
            "cache_misses":{"counts":{"Rust":1}}}}"#;
        assert_eq!(
            SccacheStats::parse(payload),
            Err(SccacheError::InvalidCounter("cache_hits"))
        );
    }

    #[test]
    fn malformed_payloads_are_rejected() {
        assert_eq!(SccacheStats::parse("{}"), Err(SccacheError::NoStats));
        assert_eq!(
            SccacheStats::parse(r#"{"stats":null}"#),
            Err(SccacheError::NoStats)
        );
        assert_eq!(
            SccacheStats::parse(r#"{"stats":[]}"#),
            Err(SccacheError::NoStats)
        );
        assert_eq!(SccacheStats::parse("not json"), Err(SccacheError::NotJson));
        assert_eq!(
            SccacheStats::parse(r#"{"stats":{"compile_requests":-1}}"#),
            Err(SccacheError::InvalidCounter("compile_requests"))
        );
    }

    #[test]
    fn an_oversized_payload_is_rejected_before_parsing() {
        let input = "x".repeat(MAX_SCCACHE_BYTES + 1);
        assert_eq!(SccacheStats::parse(&input), Err(SccacheError::TooLarge));
    }
}
