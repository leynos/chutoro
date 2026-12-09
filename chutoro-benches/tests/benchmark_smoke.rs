//! Executable smoke checks for Criterion benchmark discovery paths.

use std::{error::Error, io, process::Command, str};

use cap_std::{ambient_authority, fs_utf8::Dir};
use chutoro_benches::dense_distance::{
    DEFAULT_SEED, alternating_pairs, fold_checksum, generate_rows, shared_query_pairs,
};
use chutoro_benches::neighbour_scoring::{LANE_REPORT, REPORT_DIR_NAME, report_path};
use chutoro_core::DataSource;
use chutoro_providers_dense::testing::{
    PackedQueryBatch, provider_from_rows, selected_backend_name,
};

const HNSW_EXACT_BENCH: &str = "hnsw_build/n=100,M=8,ef=16";
const MST_EXACT_BENCH: &str = "parallel_kruskal/n=100";
const PIPELINE_EXACT_BENCH: &str = "pipeline/n=1000";
const DENSE_EXACT_BENCH: &str = "dense_distance/packed_query_points";
const DENSE_SMOKE_CANDIDATES: usize = 8;
const DENSE_SMOKE_DIMENSIONS: usize = 16;
const DENSE_SMOKE_REPETITIONS: usize = 2;
const SMOKE_RAYON_THREADS: &str = "2";
type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn cargo_bench_output(bench: &str, criterion_args: &[&str]) -> TestResult<String> {
    // One chain, offline, so the estate's nested-cargo rule can see that the
    // call stays off the network.
    let output = Command::new(env!("CARGO"))
        .args([
            "bench",
            "--offline",
            "--locked",
            "-p",
            "chutoro-benches",
            "--bench",
            bench,
            "--",
        ])
        .args(criterion_args)
        .env("CARGO_NET_OFFLINE", "true")
        .env("CHUTORO_BENCH_HNSW_MEMORY_PROFILE", "0")
        .env("CHUTORO_BENCH_HNSW_RECALL_REPORT", "0")
        .env("CHUTORO_BENCH_HNSW_CLUSTER_QUALITY_REPORT", "0")
        .env("CHUTORO_BENCH_NEIGHBOUR_PROFILE", "0")
        // The two-worker pool completes the bounded HNSW probe without turning
        // this discovery test into a contention benchmark on larger hosts.
        .env("RAYON_NUM_THREADS", SMOKE_RAYON_THREADS)
        .output()?;
    let stdout = str::from_utf8(&output.stdout)?;
    let stderr = str::from_utf8(&output.stderr)?;
    let combined_output = format!("{stdout}{stderr}");

    if !output.status.success() {
        return Err(io::Error::other(format!(
            "cargo bench for {bench} failed:\n{combined_output}"
        ))
        .into());
    }

    Ok(combined_output)
}

/// Asserts that `haystack` contains `needle`, reporting the full haystack on
/// failure. Written as a macro rather than a function so panic locations
/// point at the assertion's call site.
macro_rules! assert_contains {
    ($haystack:expr, $needle:expr $(,)?) => {{
        let haystack = $haystack;
        let needle = $needle;
        assert!(
            haystack.contains(needle),
            "expected output to contain {needle:?}, got:\n{haystack}"
        );
    }};
}

/// Asserts that `haystack` does not contain `needle`, reporting the full
/// haystack on failure. Written as a macro rather than a function so panic
/// locations point at the assertion's call site.
macro_rules! assert_absent {
    ($haystack:expr, $needle:expr $(,)?) => {{
        let haystack = $haystack;
        let needle = $needle;
        assert!(
            !haystack.contains(needle),
            "expected output not to contain {needle:?}, got:\n{haystack}"
        );
    }};
}

/// Pure assertion over a `--list` discovery output: every entry in
/// `expected_entries` must be present, and `absent_benchmark` (an exact-run
/// marker that discovery must not trigger) must be absent. Kept separate from
/// the fallible [`cargo_bench_output`] query so no `Result`-returning
/// function contains an assertion.
fn assert_discovery_entries(output: &str, expected_entries: &[String], absent_benchmark: &str) {
    for entry in expected_entries {
        assert_contains!(output, entry);
    }
    assert_absent!(output, absent_benchmark);
}

/// Runs one dense fixed-work mode and returns its JSON observation.
fn dense_fixed_work_output(mode: &str) -> TestResult<String> {
    let candidates = DENSE_SMOKE_CANDIDATES.to_string();
    let dimensions = DENSE_SMOKE_DIMENSIONS.to_string();
    let repetitions = DENSE_SMOKE_REPETITIONS.to_string();
    cargo_bench_output(
        "dense_distance",
        &[
            "--fixed-work",
            "--candidates",
            candidates.as_str(),
            "--dimensions",
            dimensions.as_str(),
            "--repetitions",
            repetitions.as_str(),
            "--seed",
            "228",
            "--mode",
            mode,
            "--expect-backend",
            "any",
        ],
    )
}

/// Returns the checksum the benchmark should report for one fixed-work mode.
fn expected_dense_checksum(mode: &str) -> TestResult<u64> {
    let candidates = DENSE_SMOKE_CANDIDATES;
    let rows = candidates.saturating_add(1);
    let values = generate_rows(rows, DENSE_SMOKE_DIMENSIONS, DEFAULT_SEED)?;
    let mut checksum = 0_u64;
    match mode {
        "complete" | "mixed" => {
            let provider = provider_from_rows("smoke", rows, DENSE_SMOKE_DIMENSIONS, values)?;
            let pairs = if mode == "complete" {
                shared_query_pairs(candidates)
            } else {
                alternating_pairs(candidates)
            };
            let mut out = vec![0.0_f32; pairs.len()];
            for _ in 0..DENSE_SMOKE_REPETITIONS {
                provider.distance_batch(&pairs, &mut out)?;
                checksum = fold_checksum(&out, checksum);
            }
        }
        "packed" => {
            let indices = (1..=candidates).collect::<Vec<_>>();
            let batch = PackedQueryBatch::new(&values, rows, DENSE_SMOKE_DIMENSIONS, &indices)?;
            let query = values
                .get(..DENSE_SMOKE_DIMENSIONS)
                .ok_or_else(|| io::Error::other("query row lies outside the generated values"))?;
            let mut out = vec![0.0_f32; batch.point_count()];
            for _ in 0..DENSE_SMOKE_REPETITIONS {
                batch.score(query, &mut out)?;
                checksum = fold_checksum(&out, checksum);
            }
        }
        other => return Err(io::Error::other(format!("unknown smoke mode {other}")).into()),
    }
    Ok(checksum)
}

/// Asserts one fixed-work observation's fields and exact checksum.
fn assert_dense_observation(output: &str, mode: &str) -> TestResult<()> {
    let checksum = expected_dense_checksum(mode)?;
    assert_contains!(output, &format!("\"mode\":\"{mode}\""));
    assert_contains!(output, &format!("\"candidates\":{DENSE_SMOKE_CANDIDATES}"));
    assert_contains!(output, &format!("\"dimensions\":{DENSE_SMOKE_DIMENSIONS}"));
    assert_contains!(
        output,
        &format!("\"repetitions\":{DENSE_SMOKE_REPETITIONS}")
    );
    assert_contains!(output, &format!("\"checksum\":\"{checksum:016x}\""));
    assert_contains!(
        output,
        &format!("\"backend\":\"{}\"", selected_backend_name()),
    );
    Ok(())
}

/// Asserts a mismatched backend expectation makes the benchmark fail.
fn assert_dense_backend_mismatch_fails() -> TestResult<()> {
    let selected = selected_backend_name();
    let wrong = if selected == "scalar" {
        "avx2"
    } else {
        "scalar"
    };
    let candidates = DENSE_SMOKE_CANDIDATES.to_string();
    let dimensions = DENSE_SMOKE_DIMENSIONS.to_string();
    let repetitions = DENSE_SMOKE_REPETITIONS.to_string();
    let outcome = cargo_bench_output(
        "dense_distance",
        &[
            "--fixed-work",
            "--candidates",
            candidates.as_str(),
            "--dimensions",
            dimensions.as_str(),
            "--repetitions",
            repetitions.as_str(),
            "--mode",
            "complete",
            "--expect-backend",
            wrong,
        ],
    );
    let error = match outcome {
        Ok(_) => {
            return Err(io::Error::other("a mismatched backend unexpectedly succeeded").into());
        }
        Err(error) => error,
    };
    let message = error.to_string();
    assert!(
        message.contains("requires backend"),
        "unexpected failure message: {message}"
    );
    Ok(())
}

/// Asserts the dense-distance benchmark's discovery and fixed-work modes.
fn assert_dense_distance_benchmark_smoke() -> TestResult {
    let list_output = cargo_bench_output("dense_distance", &["--list"])?;
    assert_discovery_entries(
        &list_output,
        &[format!("{DENSE_EXACT_BENCH}: benchmark")],
        &format!("Benchmarking {DENSE_EXACT_BENCH}"),
    );
    for mode in ["complete", "mixed", "packed"] {
        let output = dense_fixed_work_output(mode)?;
        assert_dense_observation(&output, mode)?;
    }
    assert_dense_backend_mismatch_fails()
}

#[test]
fn benchmark_binaries_cover_discovery_and_exact_smoke_paths() -> TestResult {
    let hnsw_list_output = cargo_bench_output("hnsw", &["--list"])?;
    assert_discovery_entries(
        &hnsw_list_output,
        &[
            format!("{HNSW_EXACT_BENCH}: benchmark"),
            "hnsw_build_with_edges/n=5000,M=24,ef=48: benchmark".to_owned(),
        ],
        &format!("Benchmarking {HNSW_EXACT_BENCH}"),
    );

    let mst_list_output = cargo_bench_output("mst", &["--list"])?;
    assert_discovery_entries(
        &mst_list_output,
        &[
            format!("{MST_EXACT_BENCH}: benchmark"),
            "parallel_kruskal/n=1000: benchmark".to_owned(),
        ],
        &format!("Benchmarking {MST_EXACT_BENCH}"),
    );

    let pipeline_list_output = cargo_bench_output("pipeline", &["--list"])?;
    assert_discovery_entries(
        &pipeline_list_output,
        &[
            format!("{PIPELINE_EXACT_BENCH}: benchmark"),
            "pipeline/n=10000: benchmark".to_owned(),
        ],
        &format!("Benchmarking {PIPELINE_EXACT_BENCH}"),
    );

    let neighbour_scoring_list_output = cargo_bench_output("neighbour_scoring", &["--list"])?;
    assert_discovery_entries(
        &neighbour_scoring_list_output,
        &[
            "neighbour_scoring/realistic/dim_32_candidates_8: benchmark".to_owned(),
            "neighbour_scoring/diagnostic/dim_768_candidates_1024: benchmark".to_owned(),
        ],
        "Benchmarking neighbour_scoring/realistic/dim_32_candidates_8",
    );

    let lane_target = report_path(LANE_REPORT);
    let report_parent =
        Dir::open_ambient_dir(lane_target.report_parent_dir(), ambient_authority())?;
    let report = report_parent
        .open_dir(REPORT_DIR_NAME)?
        .read_to_string(lane_target.filename())?;
    assert_contains!(
        &report,
        "bucket_kind,candidate_count,padded_lanes,wasted_lanes,lane_utilisation_basis_points\n",
    );
    assert_contains!(&report, "realistic,8,16,8,5000\n");

    assert_dense_distance_benchmark_smoke()?;

    let hnsw_exact_output = cargo_bench_output("hnsw", &[HNSW_EXACT_BENCH, "--exact"])?;
    assert_contains!(
        &hnsw_exact_output,
        &format!("Benchmarking {HNSW_EXACT_BENCH}"),
    );
    assert_contains!(&hnsw_exact_output, "time:");

    let mst_exact_output = cargo_bench_output("mst", &[MST_EXACT_BENCH, "--exact"])?;
    assert_contains!(
        &mst_exact_output,
        &format!("Benchmarking {MST_EXACT_BENCH}"),
    );
    assert_contains!(&mst_exact_output, "time:");

    let pipeline_exact_output = cargo_bench_output("pipeline", &[PIPELINE_EXACT_BENCH, "--exact"])?;
    assert_contains!(
        &pipeline_exact_output,
        &format!("Benchmarking {PIPELINE_EXACT_BENCH}"),
    );
    assert_contains!(&pipeline_exact_output, "time:");

    Ok(())
}
