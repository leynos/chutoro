# Migrating to v0.1.0

This guide covers the changes in the v0.1.0 release series. v0.1.0-alpha1 was
the first release published to crates.io, and v0.1.0-alpha2 is the latest. A
section that begins "From v0.1.0-alpha3" describes a change that v0.1.0-alpha2
does not contain.

New users can skip it and start with the [users' guide](users-guide.md)
instead. The guide applies to applications that depended on Chutoro through a
Git or path dependency before v0.1.0-alpha1, and to applications that upgrade
from v0.1.0-alpha1 to v0.1.0-alpha2. Most applications need only the dependency
change below; the remaining sections apply only when the API or behaviour they
name is used.

Applications that already depend on v0.1.0-alpha1 need only the sections that
alpha2 changed:

- [Depend on the published prerelease][alpha2-dependency];
- [Optionally depend on the `chutoro` facade][alpha2-facade];
- [Opt in to a single cluster][alpha2-single-cluster], which changes default
  labels; and
- [Expect edge equality to follow distance bits][alpha2-edge-equality], which
  changes `==` on edges.

[alpha2-dependency]: #depend-on-the-published-prerelease
[alpha2-facade]: #optionally-depend-on-the-chutoro-facade
[alpha2-single-cluster]: #opt-in-to-a-single-cluster
[alpha2-edge-equality]: #expect-edge-equality-to-follow-distance-bits

## Depend on the published prerelease

Replace the Git or path dependency with the published crate. A plain `"0.1.0"`
requirement does not match a prerelease, so name the alpha explicitly:

<!-- tested-example: migration-dependency -->

```toml
[dependencies]
chutoro-core = "0.1.0-alpha2"
```

The data-source crates and the command-line tool follow the same version:
`chutoro-providers-dense`, `chutoro-providers-text`, and `chutoro-cli`.

## Optionally depend on the `chutoro` facade

This change is additive. From v0.1.0-alpha2, the `chutoro` crate re-exports the
public API of `chutoro-core` at its root, and offers the providers as
`chutoro::dense` and `chutoro::text` behind features of the same names. Its
`cpu`, `metrics`, and `gpu` features match those of `chutoro-core`. Existing
`chutoro_core::` imports keep working, so nothing needs to change. See
[Choose the crates](users-guide.md#choose-the-crates).

## Build batch distances from `PointPair`

`DataSource::distance_batch` no longer accepts `&[(usize, usize)]`. A pair is
now the semantic `PointPair` type, whose `left()` and `right()` accessors name
the direction of the computation. Build pairs with the constructor, or convert
an existing tuple collection with `PointPair::from`:

<!-- tested-example: migration-point-pair-construction -->

```rust
use chutoro_core::PointPair;

let pairs = [PointPair::new(0, 1), PointPair::new(2, 0)];

let raw_pairs = vec![(0, 1), (2, 0)];
let converted: Vec<PointPair> = raw_pairs.into_iter().map(PointPair::from).collect();

assert_eq!(converted, pairs);
assert_eq!((pairs[1].left(), pairs[1].right()), (2, 0));
```

Implementations that override `distance_batch` change the parameter type to
`&[PointPair]` and read each endpoint through its accessor. A kernel that still
expects tuples converts at its own boundary, preserving each pair's order:

<!-- tested-example: migration-point-pair-override -->

```rust
use chutoro_core::{DataSource, DataSourceError, PointPair};

struct Line(Vec<f32>);

impl DataSource for Line {
    fn len(&self) -> usize { self.0.len() }
    fn name(&self) -> &str { "line" }
    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
        let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok((a - b).abs())
    }
    fn distance_batch(&self, pairs: &[PointPair], out: &mut [f32]) -> Result<(), DataSourceError> {
        if pairs.len() != out.len() {
            return Err(DataSourceError::OutputLengthMismatch {
                out: out.len(),
                expected: pairs.len(),
            });
        }
        let mut distances = Vec::with_capacity(pairs.len());
        for pair in pairs {
            distances.push(self.distance(pair.left(), pair.right())?);
        }
        out.copy_from_slice(&distances);
        Ok(())
    }
}

fn main() -> Result<(), DataSourceError> {
    let pairs = [PointPair::new(0, 1), PointPair::new(2, 0)];
    let mut out = [0.0; 2];
    Line(vec![1.0, 4.0, 9.0]).distance_batch(&pairs, &mut out)?;
    assert_eq!(out, [3.0, 8.0]);
    Ok(())
}
```

## Construct results with `try_from_assignments`

The public `ClusteringResult::from_assignments` constructor has been removed.
Code that builds a result from externally supplied assignments uses the fallible
`ClusteringResult::try_from_assignments` and handles `NonContiguousClusterIds`:

<!-- tested-example: migration-try-from-assignments -->

```rust
use chutoro_core::{ClusterId, ClusteringResult, NonContiguousClusterIds};

fn main() -> Result<(), NonContiguousClusterIds> {
    let result = ClusteringResult::try_from_assignments(vec![
        ClusterId::new(0),
        ClusterId::new(1),
        ClusterId::new(0),
    ])?;
    assert_eq!(result.cluster_count(), 2);

    let gap = ClusteringResult::try_from_assignments(vec![ClusterId::new(0), ClusterId::new(2)]);
    assert!(gap.is_err(), "identifiers must be contiguous from zero");
    Ok(())
}
```

The error's variants identify a missing zero, gaps, and identifiers that exceed
or reach the host pointer-width limit.

## Run batches through `Chutoro::run`

The public `run_cpu_pipeline` entry point has been removed. Build a `Chutoro`
from `ChutoroBuilder` and call `run`, which applies the same validated
configuration, preconditions, memory guard, and instrumentation:

<!-- tested-example: migration-run-pipeline -->

```rust
use chutoro_core::{ChutoroBuilder, ChutoroError, DataSource, DataSourceError};

struct Line(Vec<f32>);

impl DataSource for Line {
    fn len(&self) -> usize { self.0.len() }
    fn name(&self) -> &str { "line" }
    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
        let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok((a - b).abs())
    }
}

fn main() -> Result<(), ChutoroError> {
    let source = Line(vec![0.0, 0.1, 0.2, 0.3, 9.0, 9.1, 9.2, 9.3]);
    let result = ChutoroBuilder::new().with_min_cluster_size(3).build()?.run(&source)?;
    assert_eq!(result.cluster_count(), 2);
    Ok(())
}
```

## Allow for new error codes

`ChutoroErrorCode`, `DataSourceErrorCode`, `HnswErrorCode`, `MstErrorCode`, and
`HierarchyErrorCode` are all `#[non_exhaustive]`. A `match` that lists every
variant without a catch-all arm no longer compiles; add one. Each code enum
also implements `Display`, rendering the same string as `as_str()`, and lists
its variants in an `ALL` slice, which may grow in a minor release:

<!-- tested-example: migration-error-code-match -->

```rust
use chutoro_core::{EdgeHarvest, MstError, MstErrorCode, parallel_kruskal};

fn describe(error: &MstError) -> &'static str {
    match error.code() {
        MstErrorCode::EmptyGraph => "empty graph",
        _ => "other MST failure",
    }
}

fn main() {
    let error = parallel_kruskal(0, &EdgeHarvest::from_unsorted(Vec::new())).expect_err("there are no nodes");
    assert_eq!(describe(&error), "empty graph");
    assert_eq!(error.code().to_string(), "EMPTY_GRAPH");
    assert!(MstErrorCode::ALL.contains(&MstErrorCode::EmptyGraph));
}
```

`parallel_kruskal` now validates edges in a fixed order, so when several edges
are invalid it always reports the first. The users' guide lists
[every subsystem code](users-guide.md#subsystem-error-codes).

## Handle Euclidean distance overflow

From v0.1.0-alpha3, `euclidean_distance` returns
`DistanceError::DistanceOverflow` when finite inputs are so far apart that the
computed `f64` distance rounds to infinity as `f32`. Earlier releases returned
an infinite distance in that case. Code that checked the result for infinity
should handle the error instead.

`DistanceError` is also `#[non_exhaustive]` from that release, so a `match` on
it outside `chutoro-core` needs a wildcard arm. See the
[users' guide](users-guide.md#compute-distances-directly) for the errors each
helper returns.

## Expect HNSW parameters to apply to batch runs

`ChutoroBuilder::with_hnsw_params` now configures one-shot `run` calls as well
as sessions. Earlier snapshots built the batch index with default parameters,
so a run that set non-default `HnswParams` may now take a different amount of
time and memory.

## Expect larger memory estimates

The estimate behind `with_max_bytes` now counts more of what a run really
allocates, so a limit that admitted a run before may now reject it with
`ChutoroError::MemoryLimitExceeded`:

- the configured distance-cache capacity;
- the candidate edges harvested from every expected index layer, which grow
  with `ef_construction` and `max_level`; and
- one search state per thread of the Rayon pool that runs the batch, sized by
  `min_cluster_size` as well as by `ef_construction`.

Raise the limit, or lower `ef_construction`, `max_level`, or the distance-cache
capacity. `estimate_peak_bytes_for_hnsw_params_with_concurrency` returns the
figure `run` checks, and `batch_search_width` the width each search uses.
`estimate_peak_bytes_for_hnsw_params` and `estimate_peak_bytes` keep their
signatures and their single-search meaning. See
[Bound memory use](users-guide.md#bound-memory-use).

## Expect parallel core-distance searches

Batch runs now search for every item's neighbours in parallel on the calling
thread's Rayon pool. Results and reported errors do not depend on the thread
count, but a run uses more threads than before. Set `RAYON_NUM_THREADS`, or run
inside an explicit pool, to restrict it. See
[Control parallelism](users-guide.md#control-parallelism).

Incremental sessions use the same pool for `recompute_core_distances` and
`recompute_core_distances_full`. The incremental pass writes nothing unless
every search succeeds, so a failure leaves every dirty cell for a retry. It
searches every target in the active stage even after an early failure, but a
failed new-point search returns before existing-point targets are derived or
searched. The full pass searches every inserted point, then applies the
successful prefix before returning the error at the lowest failing index. A
failing pass can therefore perform more work than before. The extra searches
record query metrics and can emit failure warnings and error-counter increments
when the `metrics` feature is enabled, and they populate the distance cache.
None of these side effects changes clustering output.

## Expect separate clusters on exact stability ties

Cluster selection now keeps the child clusters when a parent's stability
exactly equals the sum of its children's, as the
[design document](chutoro-design.md) specifies. Earlier snapshots kept the
parent, which merged well-separated groups whenever an integer-valued metric,
such as Levenshtein distance, produced an exact tie. Some datasets therefore
report more clusters than before: the eight words in the
[README example](../README.md#try-it-from-the-command-line) used to form one
cluster and now form two. Regenerate any stored cluster counts or labels for
integer-valued metrics; continuous metrics rarely tie.

## Opt in to a single cluster

Chutoro no longer returns the whole dataset as one cluster by default, which
matches `hdbscan`, scikit-learn and the FISHDBC reference implementation.
Datasets that used to form one cluster now report separate groups, or noise
when no smaller cluster qualifies. To allow a single cluster again, call
`with_allow_single_cluster(true)` on `ChutoroBuilder` or `HierarchyConfig`, or
pass `--allow-single-cluster` to `chutoro-cli run`. Code that builds
`RunCommand` or `ResolvedRunSettings` directly must also set the new
`allow_single_cluster` field.

Even then, items that leave the whole dataset before its last split are now
noise instead of members. Regenerate stored labels and cluster counts. The
[users' guide](users-guide.md#allow-a-single-cluster) shows both settings.

## Expect edge equality to follow distance bits

`CandidateEdge`, `Neighbour`, and `MstEdge` now compare distances with
`f32::total_cmp` in `==`, as their ordering already did. Earlier snapshots
compared the `f32` values. Two results change:

- edges that differ only in the sign of a zero distance are unequal;
- edges with the same NaN bit pattern are equal, where they can be constructed.

Equality for every other distance is unchanged. Code that treats `-0.0` and
`0.0` as the same distance should compare the `f32` values themselves:

<!-- tested-example: migration-edge-equality -->

```rust
use chutoro_core::CandidateEdge;

let negative = CandidateEdge::new(0, 1, -0.0, 0);
let positive = CandidateEdge::new(0, 1, 0.0, 0);

assert_ne!(negative, positive);
assert!(negative.distance() == positive.distance());
```

## Expect stricter HNSW invariant checks

`HnswInvariantChecker::check_all` and `collect_all` now also report self-loops,
repeated neighbours within a layer, an entry point below the highest level, and
nodes that level-0 links alone cannot reach. A graph that passed earlier
snapshots can therefore fail. `HnswInvariant` gains the matching
`NeighbourIntegrity`, `MaximalEntry` and `BaseReachability` variants, so
`HnswInvariant::all` returns seven entries instead of four. To keep the earlier
scope, pass the required invariants to `check_many`.

`HnswInvariant` and `HnswInvariantViolation` are also `#[non_exhaustive]` now,
so a `match` on either outside `chutoro-core` needs a wildcard arm. See
[Work with the HNSW index directly](users-guide.md#work-with-the-hnsw-index-directly).

## Note the quieter command-line defaults

`chutoro-cli` no longer prints a spurious "structured logging already
configured elsewhere" warning on every invocation. Two defaults also changed:

- `--metric` on the `text` source is optional and defaults to `levenshtein`,
  its only value. Scripts that pass it keep working.
- Diagnostics default to the `warn` level, so a successful run writes only its
  summary. Set `RUST_LOG` to restore the earlier span trace:

<!-- tested-example: migration-cli-verbose -->

```sh
RUST_LOG=info chutoro-cli run --min-cluster-size 2 text words.txt
```

Embedders of the `chutoro_cli` library crate should note that
`LoggingError::InstallFailed` now carries a
`tracing::subscriber::SetGlobalDefaultError` rather than a
`tracing_subscriber::util::TryInitError`.

## Build with Rust 1.89.0 or later

`chutoro-core`, `chutoro-providers-dense`, `chutoro-providers-text` and
`chutoro-cli` now declare `rust-version = "1.89.0"`. Earlier prereleases of the
library and provider crates declared no minimum, so a consumer on an older
toolchain must upgrade before it can depend on them. A dedicated workflow
checks the published crates on stable Rust 1.89.0, so the floor holds for
consumers who do not use the nightly the repository itself builds on. See
[Choose the crates](users-guide.md#choose-the-crates).

## Configure the CLI from files and the environment

`chutoro-cli run` now reads `[cmds.run]`, `[cmds.parquet]`, and `[cmds.text]`
settings from a TOML configuration file and from `CHUTORO_CMDS_*` environment
variables. The change is additive: when no file or configuration variable is
set, existing flags, defaults, output, streams, and exit statuses are
unchanged. Precedence is built-in defaults, configuration files, the
environment, then explicit command-line arguments. See
[layered configuration](users-guide.md#layered-configuration) in the users'
guide for the file locations, variable names, and examples.

The `chutoro-cli` package now declares a minimum supported Rust version of
1.89.0, matching its `ortho_config` dependency.

## Prefer `EdgeHarvest::as_slice` for parallel consumers

This change is additive. `EdgeHarvest::as_slice` returns the harvested
candidate edges as a `&[CandidateEdge]`, so a Rayon consumer can split the list
without first collecting a vector of references. Existing callers of `iter`,
`into_iter`, and `into_inner` need no changes.

## Drop the `skeleton` feature

`chutoro-core` no longer declares the `skeleton` feature, which had no effect.
Cargo rejects a dependency that requests an undeclared feature, so remove
`"skeleton"` from any `features` list for `chutoro-core`. Nothing else changes.

## Use the new helpers and metrics

These changes are additive and need no migration:

- `ClusteringSession::refresh` publishes cluster labels for the items
  appended so far, and `ClusteringSession::labels` returns them as an
  `Arc<Vec<usize>>`. Existing session code needs no change.
- `ClusteringSession::snapshot_reader` returns a cloneable `SnapshotReader`
  that reads the latest publication without borrowing the session, and
  `ClusteringSession::snapshot` returns an `Arc<ClusteringSnapshot>`. `labels`
  keeps its signature. `snapshot_version` is no longer a `const fn`; nothing in
  the repository called it in a constant context. See
  [Read snapshots from other threads](users-guide.md#read-snapshots-from-other-threads).
- `core_distance_from_neighbours` exposes the rule that `run` and sessions use
  to pick a core distance from a sorted neighbour list.
- `CandidateEdge::canonicalize` is the Oxford spelling of `canonicalise`, which
  remains as an alias.
- The dense provider's `testing` feature exposes Arrow and Parquet fixture
  builders for tests; enable it only under `[dev-dependencies]`.
- With the `metrics` feature, `chutoro.cpu_pipeline.stage_seconds` gains the
  `core_distances` stage, and HNSW insertion records
  `chutoro.hnsw.trim.jobs_submitted_total` and
  `chutoro.hnsw.trim.duration_seconds`. None adds an unbounded label.
- With the `metrics` feature, `chutoro.hnsw.constructor.duration_seconds` is a
  new histogram labelled by `operation` and `outcome`; see
  [Observe a run](users-guide.md#observe-a-run).
- HNSW insertion commit now enforces base-layer reachability globally. When a
  commit removes a level-0 edge, it runs a bounded cut check over the removed
  pairs; if one lost its alternate path, it reconnects the split component. A
  commit that removes no level-0 edge and leaves the new node and entry with a
  neighbour skips the check entirely. If the new node or the entry has no
  base-layer neighbour, it skips the bounded check and runs a full scan
  instead, even when level-0 edges were removed. This widens the earlier
  guarantee, which only re-linked an item that lost its last base-layer
  neighbour. It guarantees structural reachability, not approximate-search
  quality: a level-0 search can now reach every indexed item from the entry
  point, but the repair can change adjacency, so it does not promise any
  particular recall. No public API changes. See
  [Work with the HNSW index directly](users-guide.md#work-with-the-hnsw-index-directly).
  With the `metrics` feature, the repair records
  `chutoro.hnsw.base_connectivity.repairs_total` (labelled `outcome`),
  `chutoro.hnsw.base_connectivity.links_total`, and
  `chutoro.hnsw.base_connectivity.evictions_total`; none adds an unbounded
  label.
- The `hnsw.constructor` INFO span is a new diagnostic and is opt-in through
  `RUST_LOG=info`. The `chutoro::poison_recovery` WARN events are also new, and
  the CLI's default `warn` filter shows them; see
  [Observe a run](users-guide.md#observe-a-run).
- `init_logging` writes a poison-recovery diagnostic to standard error when it
  recovers a poisoned initialization guard; see
  [Observe a run](users-guide.md#observe-a-run).

The users' guide describes each one in context.

## From v0.1.0-alpha3, check refresh errors

In alpha2, configuring `SessionRefreshPolicy::with_refresh_every_n` had no
effect. With a threshold set, `append` now calls `refresh()` once at the end of
a batch when enough unpublished points have accumulated. The default manual
policy is unchanged.

A refresh error can reach the caller after `append` has inserted the entire
batch. Compare `point_count()` before and after the call. If the count grew by
the batch length, correct the refresh failure and retry with `append(&[])`
instead of resubmitting the batch. To keep explicit control over publication,
remove the threshold.

See [Refresh automatically](users-guide.md#refresh-automatically) for recovery
steps and [ADR 0023](adrs/adr-0023-count-triggered-session-refresh.md) for the
decision.

## Update benchmark dataset recipes

`chutoro-bench-datasets` is contributor tooling and is not published, but
recipes written against an earlier snapshot need these changes:

- `CacheKey` and `ObjectKey` are opaque string identifiers. `new` accepts any
  `impl Into<Arc<str>>`, and `to_path_buf` and `into_inner` are removed. Read a
  key with `as_ref()` or `Display`, and let a storage adapter derive a path
  from it, for example with `Utf8PathBuf::from(key.as_ref())`.
- `Checksum` now holds a value. `Checksum::parse` reads `sha256:<hex>` in either
  case and displays the lowercase form.
- `RecipeError::ChecksumUnsupported` is removed. A malformed checksum returns
  `RecipeError::Integrity`, which boxes an `IntegrityFailure` naming the cause.
- `PartialState::orphaned_cache_key` is removed. The driver never populated it,
  so delete any branch that read it; a recipe that must remove partial output
  records or derives the `CacheKey` values it writes.
- When a phase and its cleanup both fail, `RecipeError::Cleanup` retains both
  errors in a `CleanupFailure`. Read them with `RecipeError::cleanup_failure`
  instead of parsing the display text. Existing matches need no change.
- The optional `http` feature adds `StagingLock` and its policy types, with
  four new `RecipeError` variants for lock failures. `RecipeError` is
  `#[non_exhaustive]`, so existing matches already have a catch-all arm.

<!-- tested-example: migration-bench-datasets -->

```rust
use chutoro_bench_datasets::{CacheKey, Checksum, DigestAlgorithm, IntegrityFailure, RecipeError};

fn main() -> Result<(), RecipeError> {
    let key = CacheKey::new("cache/mnist/raw.gz");
    assert_eq!(key.as_ref(), "cache/mnist/raw.gz");

    let text = concat!("sha256:", "0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdef");
    let checksum = Checksum::parse(text)?;
    assert_eq!(checksum.algorithm(), DigestAlgorithm::Sha256);
    assert_eq!(checksum.to_string(), text);

    let error = RecipeError::integrity(IntegrityFailure::MissingAlgorithmPrefix);
    assert!(matches!(error, RecipeError::Integrity(_)));
    Ok(())
}
```

The [developers' guide](developers-guide.md#benchmark-dataset-recipes) covers
the recipe model and the staging lock.
