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
    hint::black_box,
    io::{self, Write},
    process::ExitCode,
    time::{Duration, Instant},
};

use chutoro_benches::dense_distance::{
    BenchResult, DEFAULT_SEED, FixedWork, Mode, Observation, WARMUP_REPETITIONS, alternating_pairs,
    elapsed_nanoseconds, fold_checksum, generate_rows, invalid_input, parse_fixed_work,
    shared_query_pairs, write_observation,
};
use chutoro_core::{DataSource, PointPair};
use chutoro_providers_dense::{
    DenseMatrixProvider,
    testing::{PackedQueryBatch, provider_from_rows, selected_backend_name},
};
use criterion::Criterion;

/// Candidate count used by the Criterion packed diagnostic.
const PACKED_BENCH_CANDIDATES: usize = 32;
/// Dimension used by the Criterion packed diagnostic.
const PACKED_BENCH_DIMENSIONS: usize = 128;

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
    for _ in 0..repetitions {
        provider.distance_batch(black_box(pairs), black_box(&mut out))?;
        // Observe each result without folding a checksum inside the timed
        // region: a serial pass over every output would dilute a batch
        // regression. The final output is checksummed once, below.
        black_box(&out);
    }
    let elapsed_ns = elapsed_nanoseconds(start.elapsed())?;
    Ok((elapsed_ns, fold_checksum(&out, 0)))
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
    for _ in 0..workload.repetitions {
        batch.score(black_box(query), black_box(&mut out))?;
        black_box(&out);
    }
    let elapsed_ns = elapsed_nanoseconds(start.elapsed())?;
    Ok((elapsed_ns, fold_checksum(&out, 0)))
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
    let Ok(values) = generate_rows(rows, PACKED_BENCH_DIMENSIONS, DEFAULT_SEED) else {
        return;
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
