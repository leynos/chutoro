//! Fixed-work and Criterion benchmarks for the dense query-to-points kernel.
//!
//! The fixed-work mode measures the public dense batch boundary, including
//! validation, candidate packing, allocation, and result transfer. It is the
//! acceptance instrument for the Fearless SIMD evaluation; an external paired
//! driver runs two binaries built from the same source and compares their
//! observations. The Criterion mode measures the packed kernel alone, with
//! packing and allocation outside the timed loop, and is diagnostic only.
//!
//! Both modes assert the selector's backend. A decision run requires `avx2`;
//! `--expect-backend any` exists for discovery smoke tests on other hosts.
//! Every fixed-work observation is one JSON object on standard output.

use std::{
    error::Error,
    hint::black_box,
    io::{self, Write},
    process::ExitCode,
    time::{Duration, Instant},
};

use chutoro_core::{DataSource, PointPair};
use chutoro_providers_dense::{
    DenseMatrixProvider,
    testing::{PackedQueryBatch, provider_from_rows, selected_backend_name},
};
use criterion::Criterion;
use rand::{Rng, SeedableRng, rngs::SmallRng};

/// Seed shared by the benchmark protocol, the data generator, and the driver.
const DEFAULT_SEED: u64 = 228;
/// Warmup repetitions discarded before a fixed-work sample is timed.
const WARMUP_REPETITIONS: usize = 5;
/// Candidate count used by the Criterion packed diagnostic.
const PACKED_BENCH_CANDIDATES: usize = 32;
/// Dimension used by the Criterion packed diagnostic.
const PACKED_BENCH_DIMENSIONS: usize = 128;
/// Failure type shared by the benchmark's fixed-work path.
type BenchResult<T> = Result<T, Box<dyn Error>>;

/// Which dense boundary the fixed-work mode measures.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    /// Public batch entry with a shared query, including packing.
    Complete,
    /// Packed kernel and dispatch only, with a prepared view.
    Packed,
    /// Public batch entry with alternating pair orientations, no packing.
    Mixed,
}

impl Mode {
    /// Parses the command-line spelling of a mode.
    fn parse(value: &str) -> BenchResult<Self> {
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
    const fn name(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Packed => "packed",
            Self::Mixed => "mixed",
        }
    }
}

/// One fixed-work command line.
#[derive(Clone, Copy, Debug)]
struct FixedWork {
    /// Number of candidate rows to score for each query call.
    candidates: usize,
    /// Number of coordinates in every row.
    dimensions: usize,
    /// Number of timed batch calls in the sample.
    repetitions: usize,
    /// Seed for the deterministic input generator.
    seed: u64,
    /// Boundary being measured.
    mode: Mode,
    /// Backend the run requires, or `any` for discovery smoke tests.
    expect_backend: &'static str,
}

/// One timed observation, written as a single JSON object.
#[derive(Clone, Copy, Debug)]
struct Observation {
    /// Measured boundary.
    mode: &'static str,
    /// Candidate count.
    candidates: usize,
    /// Coordinate count per row.
    dimensions: usize,
    /// Timed repetitions in the sample.
    repetitions: usize,
    /// Elapsed wall time for the timed repetitions.
    elapsed_ns: u64,
    /// Order-sensitive digest of every output the sample produced.
    checksum: u64,
    /// Backend the selector chose for this process.
    backend: &'static str,
}

/// Runs the fixed-work or Criterion mode selected by the arguments.
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let stderr = io::stderr();
            let mut handle = stderr.lock();
            // Reporting already failed if this write fails; the failure exit
            // status is the remaining signal available to the caller.
            drop(writeln!(handle, "dense_distance: {error}"));
            ExitCode::FAILURE
        }
    }
}

/// Dispatches between the two benchmark modes.
fn run() -> BenchResult<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|argument| argument == "--fixed-work") {
        run_fixed_work(&parse_fixed_work(&args)?)
    } else {
        run_criterion();
        Ok(())
    }
}

/// Parses one fixed-work command line, rejecting unknown or missing arguments.
fn parse_fixed_work(args: &[String]) -> BenchResult<FixedWork> {
    let mut candidates = None;
    let mut dimensions = None;
    let mut repetitions = None;
    let mut seed = DEFAULT_SEED;
    let mut mode = Mode::Complete;
    let mut expect_backend = "avx2";
    let mut arguments = args.iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--fixed-work" => {}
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
fn invalid_input(message: impl Into<String>) -> Box<dyn Error> {
    io::Error::other(message.into()).into()
}

/// Runs one fixed-work sample and writes its observation.
fn run_fixed_work(workload: &FixedWork) -> BenchResult<()> {
    let backend = selected_backend_name();
    if workload.expect_backend != "any" && workload.expect_backend != backend {
        return Err(invalid_input(format!(
            "benchmark requires backend {:?} but the selector chose {backend:?}",
            workload.expect_backend
        )));
    }
    let rows = workload
        .candidates
        .checked_add(1)
        .ok_or_else(|| invalid_input("candidate count overflows the row count"))?;
    let values = generate_rows(rows, workload.dimensions, workload.seed)?;
    let (elapsed_ns, checksum) = match workload.mode {
        Mode::Complete => measure_complete(&values, rows, workload)?,
        Mode::Packed => measure_packed(&values, rows, workload)?,
        Mode::Mixed => measure_mixed(&values, rows, workload)?,
    };
    write_observation(&Observation {
        mode: workload.mode.name(),
        candidates: workload.candidates,
        dimensions: workload.dimensions,
        repetitions: workload.repetitions,
        elapsed_ns,
        checksum,
        backend,
    })
}

/// Measures the public batch entry with every pair sharing the query row.
fn measure_complete(values: &[f32], rows: usize, workload: &FixedWork) -> BenchResult<(u64, u64)> {
    let provider =
        provider_from_rows("dense-distance", rows, workload.dimensions, values.to_vec())?;
    let pairs = shared_query_pairs(workload.candidates);
    measure_batch(&provider, &pairs, workload.repetitions)
}

/// Measures the public batch entry with alternating pair orientations.
fn measure_mixed(values: &[f32], rows: usize, workload: &FixedWork) -> BenchResult<(u64, u64)> {
    let provider =
        provider_from_rows("dense-distance", rows, workload.dimensions, values.to_vec())?;
    let pairs = alternating_pairs(workload.candidates);
    measure_batch(&provider, &pairs, workload.repetitions)
}

/// Times repeated public batch calls and folds their outputs into a digest.
fn measure_batch(
    provider: &DenseMatrixProvider,
    pairs: &[PointPair],
    repetitions: usize,
) -> BenchResult<(u64, u64)> {
    let mut out = vec![0.0_f32; pairs.len()];
    for _ in 0..WARMUP_REPETITIONS {
        provider.distance_batch(pairs, &mut out)?;
    }
    let start = Instant::now();
    let mut checksum = 0_u64;
    for _ in 0..repetitions {
        provider.distance_batch(black_box(pairs), black_box(&mut out))?;
        checksum = fold_checksum(&out, checksum);
    }
    Ok((elapsed_nanoseconds(start.elapsed())?, checksum))
}

/// Measures the packed kernel alone with a view prepared outside the loop.
fn measure_packed(values: &[f32], rows: usize, workload: &FixedWork) -> BenchResult<(u64, u64)> {
    let candidates = (1..=workload.candidates).collect::<Vec<_>>();
    let batch = PackedQueryBatch::new(values, rows, workload.dimensions, &candidates)?;
    let query = values
        .get(..workload.dimensions)
        .ok_or_else(|| invalid_input("query row lies outside the generated values"))?;
    let mut out = vec![0.0_f32; batch.point_count()];
    for _ in 0..WARMUP_REPETITIONS {
        batch.score(query, &mut out)?;
    }
    let start = Instant::now();
    let mut checksum = 0_u64;
    for _ in 0..workload.repetitions {
        batch.score(black_box(query), black_box(&mut out))?;
        checksum = fold_checksum(&out, checksum);
    }
    Ok((elapsed_nanoseconds(start.elapsed())?, checksum))
}

/// Builds one pair per candidate with the query as the shared left endpoint.
fn shared_query_pairs(candidates: usize) -> Vec<PointPair> {
    (1..=candidates)
        .map(|candidate| PointPair::new(0, candidate))
        .collect()
}

/// Builds one pair per candidate, alternating which endpoint holds the query.
fn alternating_pairs(candidates: usize) -> Vec<PointPair> {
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

/// Generates deterministic values in `[-1, 1)` from `seed`.
fn generate_rows(rows: usize, dimensions: usize, seed: u64) -> BenchResult<Vec<f32>> {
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

/// Folds every output's bit pattern into an order-sensitive digest.
fn fold_checksum(values: &[f32], seed: u64) -> u64 {
    values.iter().fold(seed, |checksum, value| {
        checksum.rotate_left(1) ^ u64::from(value.to_bits())
    })
}

/// Converts an elapsed duration to `u64` nanoseconds.
fn elapsed_nanoseconds(elapsed: Duration) -> BenchResult<u64> {
    u64::try_from(elapsed.as_nanos())
        .map_err(|_| invalid_input("elapsed time exceeds u64 nanoseconds"))
}

/// Writes one observation as a single JSON line.
fn write_observation(observation: &Observation) -> BenchResult<()> {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    writeln!(
        handle,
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
    )?;
    handle.flush()?;
    Ok(())
}

/// Runs the Criterion packed-kernel diagnostic.
fn run_criterion() {
    let mut criterion = Criterion::default().configure_from_args();
    packed_benchmark(&mut criterion);
    criterion.final_summary();
}

/// Registers the packed query-to-points diagnostic benchmark.
fn packed_benchmark(criterion: &mut Criterion) {
    let rows = PACKED_BENCH_CANDIDATES.saturating_add(1);
    let values = match generate_rows(rows, PACKED_BENCH_DIMENSIONS, DEFAULT_SEED) {
        Ok(values) => values,
        Err(_) => return,
    };
    let candidates = (1..=PACKED_BENCH_CANDIDATES).collect::<Vec<_>>();
    let Ok(batch) = PackedQueryBatch::new(&values, rows, PACKED_BENCH_DIMENSIONS, &candidates)
    else {
        return;
    };
    let Some(query) = values.get(..PACKED_BENCH_DIMENSIONS) else {
        return;
    };
    let mut out = vec![0.0_f32; batch.point_count()];
    let mut group = criterion.benchmark_group("dense_distance");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(1));
    group.bench_function("packed_query_points", |bencher| {
        bencher.iter(|| {
            if let Err(error) = batch.score(black_box(query), black_box(&mut out)) {
                panic!("packed benchmark fixture is invalid: {error}");
            }
            black_box(&out);
        });
    });
    group.finish();
}
