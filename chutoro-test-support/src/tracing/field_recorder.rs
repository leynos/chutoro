//! Visitor that writes tracing fields into a string-valued map.
//!
//! Kept beside the recording layer rather than inside it so the layer module
//! stays within the repository's per-file length limit.

use std::{collections::HashMap, fmt};

use tracing::field::{Field, Visit};

/// Visitor that writes tracing fields into a string-valued map.
pub(super) struct FieldRecorder<'a> {
    /// Map receiving the serialized field values.
    fields: &'a mut HashMap<String, String>,
}

impl<'a> FieldRecorder<'a> {
    /// Bind a recorder to the map that will receive the field values.
    pub(super) const fn new(fields: &'a mut HashMap<String, String>) -> Self {
        Self { fields }
    }
}

impl Visit for FieldRecorder<'_> {
    fn record_bytes(&mut self, field: &Field, value: &[u8]) {
        let encoded = value.iter().fold(
            String::with_capacity(value.len() * 2),
            |mut encoded, byte| {
                use std::fmt::Write as _;
                let _write_result = write!(&mut encoded, "{byte:02x}");
                encoded
            },
        );
        self.fields.insert(field.name().to_owned(), encoded);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_i128(&mut self, field: &Field, value: i128) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_u128(&mut self, field: &Field, value: u128) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}
