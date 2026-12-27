//! Instruction-count benchmarks for the single-threaded hot paths.
//!
//! Gungraun runs each function once under Valgrind's Callgrind and counts the
//! instructions it retires, which do not depend on how busy the host is. These
//! counts are the pass or fail signal of the benchmark gate (ADR 0022); the
//! Criterion benchmarks report wall time for information.
//!
//! Only the benchmark function is counted. Input construction, including the
//! Rayon-backed edge preparation, happens in uncounted setup. Keep Rayon,
//! other threads and AVX-512 out of the counted functions: Valgrind serializes
//! threads and emulates AVX-512 incompletely.
#![expect(
    missing_docs,
    reason = "Gungraun macros generate items without doc comments"
)]

use std::hint::black_box;
use std::num::NonZeroUsize;

use chutoro_core::bench_internals::{PreparedMstEdges, accept_mst_edges, prepare_mst_edges};
use chutoro_core::{
    CandidateEdge, EdgeHarvest, HierarchyConfig, MstEdge, extract_labels_from_mst, parallel_kruskal,
};
use chutoro_providers_dense::testing::{CountedKernel, PackedQueryBatch, kernel_distance};
use gungraun::{library_benchmark, library_benchmark_group};

/// Coordinates per vector in the distance kernels.
const DIMENSION: usize = 128;
/// Vectors compared against the query in the distance kernels.
const VECTORS: usize = 256;
/// Nodes in the synthetic graph used by the graph kernels.
const NODES: usize = 2_000;
/// Candidate edges each node contributes to the synthetic graph.
const EDGES_PER_NODE: usize = 8;

/// Deterministic pseudo-random whole-number coordinates below 65,536.
fn coordinates(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let bits = u16::try_from(state >> 48).unwrap_or(u16::MAX);
            f32::from(bits)
        })
        .collect()
}

/// Stop before counting when this host or build lacks the forced kernel.
///
/// A missing kernel would otherwise count only the code that reports it.
fn require(kernel: CountedKernel) -> CountedKernel {
    assert!(
        kernel_distance(kernel, &[0.0], &[0.0]).is_some(),
        "the {kernel:?} kernel is unavailable",
    );
    kernel
}

/// A forced kernel, its query and the candidate rows laid out row by row.
struct PairwiseInput {
    /// Kernel to run.
    kernel: CountedKernel,
    /// Query vector.
    query: Vec<f32>,
    /// Candidate rows, row-major.
    rows: Vec<f32>,
}

/// Build the inputs of the pairwise distance kernel.
fn pairwise_input(kernel: CountedKernel) -> PairwiseInput {
    PairwiseInput {
        kernel: require(kernel),
        query: coordinates(DIMENSION, 1),
        rows: coordinates(DIMENSION * VECTORS, 2),
    }
}

/// A forced kernel with its query and packed candidate batch.
struct PackedInput {
    /// Kernel to run.
    kernel: CountedKernel,
    /// Query vector.
    query: Vec<f32>,
    /// Packed candidates.
    batch: PackedQueryBatch,
}

/// Build the inputs of the packed query kernel.
fn packed_input(kernel: CountedKernel) -> PackedInput {
    let values = coordinates(DIMENSION * VECTORS, 2);
    let candidates: Vec<usize> = (0..VECTORS).collect();
    let Ok(batch) = PackedQueryBatch::new(&values, VECTORS, DIMENSION, &candidates) else {
        panic!("the generated matrix must pack");
    };
    PackedInput {
        kernel: require(kernel),
        query: coordinates(DIMENSION, 1),
        batch,
    }
}

/// Edges joining each node to its successors, with repeated weights.
fn harvest() -> EdgeHarvest {
    let weights = coordinates(NODES * EDGES_PER_NODE, 3);
    let edges = weights
        .iter()
        .zip(0_u64..)
        .zip((0..NODES).flat_map(|node| (1..=EDGES_PER_NODE).map(move |step| (node, step))))
        .map(|((&weight, sequence), (node, step))| {
            let target = node.saturating_add(step * step).checked_rem(NODES);
            CandidateEdge::new(node, target.unwrap_or(0), weight, sequence)
        })
        .collect();
    EdgeHarvest::new(edges)
}

/// Prepare the graph's edges, leaving only acceptance to be counted.
fn prepared_edges() -> PreparedMstEdges {
    let Ok(prepared) = prepare_mst_edges(NODES, &harvest()) else {
        panic!("the generated graph must be valid");
    };
    prepared
}

/// Build the spanning forest whose hierarchy is extracted.
fn spanning_edges(min_cluster_size: usize) -> (Vec<MstEdge>, HierarchyConfig) {
    let Ok(forest) = parallel_kruskal(NODES, &harvest()) else {
        panic!("the generated graph must be valid");
    };
    let size = NonZeroUsize::new(min_cluster_size).unwrap_or(NonZeroUsize::MIN);
    (forest.edges().to_vec(), HierarchyConfig::new(size))
}

/// Score every candidate row against the query with the forced kernel.
///
/// This is a separate function because Gungraun toggles collection on symbols
/// matching the benchmark function, which would include its closures and so
/// switch counting off inside the loop.
fn score_rows(input: &PairwiseInput) -> Vec<Option<f32>> {
    input
        .rows
        .as_chunks::<DIMENSION>()
        .0
        .iter()
        .map(|row| kernel_distance(input.kernel, black_box(&input.query), row))
        .collect()
}

// Count one pairwise distance per candidate row.
#[library_benchmark]
#[bench::scalar(pairwise_input(CountedKernel::Scalar))]
#[bench::avx2(pairwise_input(CountedKernel::Avx2))]
fn pairwise_distance(input: PairwiseInput) -> Vec<Option<f32>> {
    black_box(score_rows(&input))
}

// Count one packed query-to-points scoring pass.
#[library_benchmark]
#[bench::scalar(packed_input(CountedKernel::Scalar))]
#[bench::avx2(packed_input(CountedKernel::Avx2))]
fn packed_query_distance(input: PackedInput) -> (bool, Vec<f32>) {
    let mut out = vec![0.0_f32; input.batch.point_count()];
    let scored = input
        .batch
        .score_with(input.kernel, black_box(&input.query), &mut out);
    black_box((scored, out))
}

// Count the sequential union-find acceptance step of Kruskal.
#[library_benchmark]
#[bench::ring(prepared_edges())]
fn mst_acceptance(prepared: PreparedMstEdges) -> usize {
    black_box(accept_mst_edges(black_box(&prepared))).map_or(0, |forest| forest.edges().len())
}

// Count forest condensing, stability scoring and label extraction.
#[library_benchmark]
#[bench::size_5(spanning_edges(5))]
#[bench::size_25(spanning_edges(25))]
fn hierarchy_extraction((edges, config): (Vec<MstEdge>, HierarchyConfig)) -> usize {
    black_box(extract_labels_from_mst(NODES, black_box(&edges), config))
        .map_or(0, |labels| labels.len())
}

library_benchmark_group!(
    name = distance,
    benchmarks = [pairwise_distance, packed_query_distance]
);
library_benchmark_group!(
    name = graph,
    benchmarks = [mst_acceptance, hierarchy_extraction]
);

mod harness {
    //! Gungraun's generated entry point.

    use super::{distance, graph};
    use gungraun::main;

    main!(library_benchmark_groups = distance, graph);

    /// Hand the benchmarks to `gungraun-runner`.
    pub(super) fn run() {
        main();
    }
}

/// Run the benchmarks, or report no tests when a test runner asks.
///
/// Cargo test runners list every target under `--all-targets`, benches
/// included. Gungraun would start `gungraun-runner` to answer, which only a
/// host that runs the counted tier has.
fn main() {
    if !std::env::args().any(|argument| argument == "--list") {
        harness::run();
    }
}
