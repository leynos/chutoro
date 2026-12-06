//! Durable runner-placement telemetry for the paid CI lanes.
//!
//! The module is the pure core of the telemetry pipeline. [`schema`] holds the
//! closed vocabulary and bounds, [`inventory`] parses the paid-lane inventory,
//! [`record`] validates what a lane uploads, [`sccache`] reads compiler-cache
//! statistics, [`rest`] reads GitHub's authoritative job data, [`normalize`]
//! joins them, [`health`] says whether a run reported, and [`series`] selects
//! the rows a placement question needs.
//!
//! Nothing here reads a file, an environment variable, or a process. The
//! binary `chutoro-test-support/src/bin/ci_telemetry.rs` owns those boundaries,
//! so a hostile artefact is parsed in one small, tested place and the join
//! itself is a pure function.

pub mod health;
pub mod inventory;
pub mod normalize;
pub mod observation;
pub mod record;
pub mod rest;
pub mod sccache;
pub mod schema;
pub mod series;
pub mod shape;
pub mod time;
