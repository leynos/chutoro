//! Command, input and observation helpers for the dense-distance benchmark.
//!
//! The `dense_distance` benchmark target owns process setup and measurement;
//! this module owns the argument grammar, deterministic data generation, pair
//! construction and observation serialization. These helpers live in the
//! library so `cargo test -p chutoro-benches --lib` can exercise them: a
//! `harness = false` bench target has no libtest harness of its own.

use std::{
    error::Error,
    io::{self, Write},
    time::Duration,
};

use chutoro_core::PointPair;
use rand::{Rng, SeedableRng, rngs::SmallRng};

/// Seed shared by the benchmark protocol, the data generator, and the driver.
pub const DEFAULT_SEED: u64 = 228;
/// Warmup repetitions discarded before a fixed-work sample is timed.
pub const WARMUP_REPETITIONS: usize = 5;
/// Failure type shared by the benchmark's command and fixture helpers.
pub type BenchResult<T> = Result<T, Box<dyn Error>>;

/// Which dense boundary the fixed-work mode measures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Public batch entry with a shared query, including packing.
    Complete,
    /// Packed kernel and dispatch only, with a prepared view.
    Packed,
    /// Public batch entry with alternating pair orientations, no packing.
    Mixed,
}

impl Mode {
    /// Parses the command-line spelling of a mode.
    ///
    /// # Errors
    /// Returns an invalid-input error for any spelling other than `complete`,
    /// `packed`, or `mixed`.
    pub fn parse(value: &str) -> BenchResult<Self> {
        match value {
            "complete" => Ok(Self::Complete),
            "packed" => Ok(Self::Packed),
            "mixed" => Ok(Self::Mixed),
            other => Err(invalid_input(format!(
                "unknown mode {other:?}; expected complete, packed, or mixed"
            ))),
        }
    }

    /// Returns the stable name written to the observation.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Packed => "packed",
            Self::Mixed => "mixed",
        }
    }
}

/// One fixed-work command line.
#[derive(Clone, Copy, Debug)]
pub struct FixedWork {
    /// Number of candidate rows to score for each query call.
    pub candidates: usize,
    /// Number of coordinates in every row.
    pub dimensions: usize,
    /// Number of timed batch calls in the sample.
    pub repetitions: usize,
    /// Seed for the deterministic input generator.
    pub seed: u64,
    /// Boundary being measured.
    pub mode: Mode,
    /// Backend the run requires, or `any` for discovery smoke tests.
    pub expect_backend: &'static str,
}

/// One timed observation, written as a single JSON object.
#[derive(Clone, Copy, Debug)]
pub struct Observation {
    /// Measured boundary.
    pub mode: &'static str,
    /// Candidate count.
    pub candidates: usize,
    /// Coordinate count per row.
    pub dimensions: usize,
    /// Timed repetitions in the sample.
    pub repetitions: usize,
    /// Elapsed wall time for the timed repetitions.
    pub elapsed_ns: u64,
    /// Order-sensitive digest of every output the sample produced.
    pub checksum: u64,
    /// Backend the selector chose for this process.
    pub backend: &'static str,
}

/// Parses one fixed-work command line, rejecting unknown or missing arguments.
///
/// # Errors
/// Returns an invalid-input error for an unknown option, a missing option
/// value, a malformed integer, or an unknown mode or backend.
pub fn parse_fixed_work(args: &[String]) -> BenchResult<FixedWork> {
    let mut candidates = None;
    let mut dimensions = None;
    let mut repetitions = None;
    let mut seed = DEFAULT_SEED;
    let mut mode = Mode::Complete;
    let mut expect_backend = "avx2";
    let mut arguments = args.iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            // Cargo appends `--bench` to a benchmark harness's arguments. The
            // fixed-work mode ignores it so the smoke test can drive this
            // binary through `cargo bench`, which is how Cargo's artifact
            // discovery finds it.
            "--fixed-work" | "--bench" => {}
            "--candidates" => candidates = Some(parse_usize(next_value(&mut arguments)?)?),
            "--dimensions" => dimensions = Some(parse_usize(next_value(&mut arguments)?)?),
            "--repetitions" => repetitions = Some(parse_usize(next_value(&mut arguments)?)?),
            "--seed" => seed = parse_u64(next_value(&mut arguments)?)?,
            "--mode" => mode = Mode::parse(next_value(&mut arguments)?)?,
            "--expect-backend" => expect_backend = parse_backend(next_value(&mut arguments)?)?,
            other => return Err(invalid_input(format!("unknown argument {other:?}"))),
        }
    }
    Ok(FixedWork {
        candidates: candidates.ok_or_else(|| invalid_input("--candidates is required"))?,
        dimensions: dimensions.ok_or_else(|| invalid_input("--dimensions is required"))?,
        repetitions: repetitions.ok_or_else(|| invalid_input("--repetitions is required"))?,
        seed,
        mode,
        expect_backend,
    })
}

/// Returns the value following an option, or an invalid-input error.
fn next_value<'a>(arguments: &mut impl Iterator<Item = &'a String>) -> BenchResult<&'a str> {
    arguments
        .next()
        .map(String::as_str)
        .ok_or_else(|| invalid_input("option requires a value"))
}

/// Parses a decimal `usize`.
fn parse_usize(value: &str) -> BenchResult<usize> {
    value
        .parse::<usize>()
        .map_err(|_| invalid_input(format!("{value:?} is not a valid non-negative integer")))
}

/// Parses a decimal `u64`.
fn parse_u64(value: &str) -> BenchResult<u64> {
    value
        .parse::<u64>()
        .map_err(|_| invalid_input(format!("{value:?} is not a valid non-negative integer")))
}

/// Accepts `any` or one of the selector's stable backend names.
fn parse_backend(value: &str) -> BenchResult<&'static str> {
    ["any", "scalar", "avx2", "avx512", "neon", "portable_simd"]
        .into_iter()
        .find(|backend| *backend == value)
        .ok_or_else(|| {
            invalid_input(format!(
                "unknown backend {value:?}; expected any or a selector backend name"
            ))
        })
}

/// Builds an invalid-input error without a panic.
#[must_use]
pub fn invalid_input(message: impl Into<String>) -> Box<dyn Error> {
    io::Error::other(message.into()).into()
}

/// Generates deterministic values in `[-1, 1)` from `seed`.
///
/// # Errors
/// Returns an invalid-input error when `rows * dimensions` overflows `usize`.
pub fn generate_rows(rows: usize, dimensions: usize, seed: u64) -> BenchResult<Vec<f32>> {
    let value_count = rows
        .checked_mul(dimensions)
        .ok_or_else(|| invalid_input("workload shape overflows usize"))?;
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut values = Vec::with_capacity(value_count);
    for _ in 0..value_count {
        values.push(rng.gen_range(-1.0_f32..1.0_f32));
    }
    Ok(values)
}

/// Builds one pair per candidate with the query as the shared left endpoint.
#[must_use]
pub fn shared_query_pairs(candidates: usize) -> Vec<PointPair> {
    (1..=candidates)
        .map(|candidate| PointPair::new(0, candidate))
        .collect()
}

/// Builds one pair per candidate, alternating which endpoint holds the query.
#[must_use]
pub fn alternating_pairs(candidates: usize) -> Vec<PointPair> {
    let mut query_on_left = true;
    (1..=candidates)
        .map(|candidate| {
            let pair = if query_on_left {
                PointPair::new(0, candidate)
            } else {
                PointPair::new(candidate, 0)
            };
            query_on_left = !query_on_left;
            pair
        })
        .collect()
}

/// Prime used by the 64-bit FNV-1a checksum.
const CHECKSUM_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Folds every output's bit pattern into an order-sensitive digest.
///
/// The multiplication after each XOR makes the digest sensitive to the whole
/// sequence, including repeated identical batches at large repetition counts;
/// a rotate-and-XOR fold can otherwise cancel distinct outputs to the same
/// value.
#[must_use]
pub fn fold_checksum(values: &[f32], seed: u64) -> u64 {
    values.iter().fold(seed, |checksum, value| {
        (checksum ^ u64::from(value.to_bits())).wrapping_mul(CHECKSUM_PRIME)
    })
}

/// Converts an elapsed duration to `u64` nanoseconds.
///
/// # Errors
/// Returns an invalid-input error when the duration exceeds `u64` nanoseconds.
pub fn elapsed_nanoseconds(elapsed: Duration) -> BenchResult<u64> {
    u64::try_from(elapsed.as_nanos())
        .map_err(|_| invalid_input("elapsed time exceeds u64 nanoseconds"))
}

/// Formats one observation as a single JSON object without a trailing newline.
#[must_use]
pub fn observation_json(observation: &Observation) -> String {
    format!(
        concat!(
            "{{\"mode\":\"{}\",\"candidates\":{},\"dimensions\":{},",
            "\"repetitions\":{},\"elapsed_ns\":{},\"checksum\":\"{:016x}\",",
            "\"backend\":\"{}\"}}",
        ),
        observation.mode,
        observation.candidates,
        observation.dimensions,
        observation.repetitions,
        observation.elapsed_ns,
        observation.checksum,
        observation.backend,
    )
}

/// Writes one observation as a single JSON line.
///
/// # Errors
/// Returns the standard-output write or flush error.
pub fn write_observation(observation: &Observation) -> BenchResult<()> {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    writeln!(handle, "{}", observation_json(observation))?;
    handle.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests;
