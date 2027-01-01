# A framework for invariant-based correctness verification in the `chutoro` library

## Executive summary

This document presents a comprehensive design for a property-based testing
(PBT) framework for the `chutoro` library, leveraging the `proptest` and
`test-strategy` crates. The initial implementation targets three
performance-critical and algorithmically complex components: the CPU HNSW graph
implementation, the Candidate Edge Harvest algorithm, and the Parallel
Kruskal's MST implementation. This framework is designed to move beyond
traditional example-based unit testing towards a more rigorous, invariant-based
verification model.

This document details the core invariants that define correctness for each
algorithm. It proposes sophisticated data generation strategies engineered to
uncover subtle edge-case bugs and provides a complete architectural blueprint
for a two-tiered Continuous Integration (CI) system using GitHub Actions. This
CI architecture balances the need for rapid developer feedback on pull requests
with the necessity for deep, exhaustive verification performed on a weekly
basis. The goal of this initiative is to establish a rigorous, automated
correctness backstop for the `chutoro` library. This will empower developers to
perform aggressive optimizations, conduct large-scale refactoring, and add new
features with a high degree of confidence in the system's stability and
correctness.

## Section 1: Foundational principles of property-based testing with `proptest`

This section establishes the conceptual groundwork for the property-based
testing framework. A shared understanding of these principles is essential for
the engineering team to effectively implement, maintain, and derive maximum
value from the proposed verification suite. The focus is on the philosophical
shift from testing specific examples to verifying universal properties, and the
powerful tooling provided by the Rust ecosystem to facilitate this shift.

### 1.1. The paradigm shift: From example-based to invariant-based verification

Traditional unit testing, while valuable, is fundamentally limited by the
developer's imagination. A test case such as `assert_eq!(my_func(2), 4)`
verifies that the system works for a single, hand-picked input. This approach
can effectively catch simple regressions but is notoriously poor at discovering
"unknown unknowns"---bugs that occur under complex, unforeseen, or esoteric
conditions. The developer is burdened with the task of manually identifying all
relevant edge cases (zero, negative numbers, empty lists, inputs with more than
1e6 elements), a task that is difficult for simple functions and nearly
impossible for complex algorithms like HNSW or parallel MST.

Property-based testing (PBT) inverts this model. Instead of asserting the
output for a specific input, the developer specifies a universal truth, or an
*invariant*, that must hold true for *all* valid inputs. The PBT framework then
takes on the burden of searching for a counterexample. It does this by
generating hundreds, thousands, or even millions of random inputs and checking
if the invariant holds for each one. The developer's role shifts from picking
inputs to defining properties.

The primary entry point for this in the `proptest` crate is the `proptest!`
macro. A property is defined as a function or closure that accepts randomly
generated arguments. The macro executes this function repeatedly. A failure
occurs if the function panics, returns an `Err` variant, or if a `prop_assert!`
macro within it evaluates to false. This mechanism transforms the test from a
passive check into an active search for bugs.

This paradigm shift has a profound impact beyond bug discovery. The collection
of properties for a given module becomes a form of executable documentation. A
property like
`fn search_is_at_least_as_good_as_brute_force(index: Hnsw, query: Vector)` is a
precise, machine-verifiable specification of the HNSW index's contract. Unlike
prose comments, which can become outdated, this specification is continuously
validated against the implementation by the CI system. It serves as a durable,
reliable guide for future developers seeking to understand the algorithm's
guaranteed behaviours.

### 1.2. The `proptest` ecosystem: Core primitives and the `Strategy` trait

The central abstraction in the `proptest` ecosystem is the `Strategy` trait. A
value of type `impl Strategy<Value = T>` is an object that encapsulates the
logic for both generating random values of type `T` and "shrinking" a failing
value of type `T` to a minimal counterexample. The framework provides a rich
set of primitive strategies for common types. For instance, `any::<u32>()`
generates arbitrary `u32` values, `0..100` generates integers within a specific
range, and `prop::collection::vec(any::<u8>(), 0..100)` generates vectors of
bytes with a length between 0 and 100.

The true power of `proptest` lies in the ability to compose these primitive
strategies into more complex ones. The `Strategy` trait provides a suite of
combinator methods, such as `.map()`, `.prop_map()`, `.and_then()`, and
`.prop_flat_map()`, that allow developers to build sophisticated data
generators from simple building blocks. For example, one could start with a
strategy that generates a tuple of `(width, height)` and use `.map()` to
transform it into a strategy that generates a `Rectangle` struct.

Furthermore, `proptest` offers strategies for controlling the distribution of
generated data. The `prop_oneof!` macro and the `Union` strategy allow for the
creation of a new strategy that picks from several alternatives. This is not
merely a convenience; it is a critical tool for effective testing. The efficacy
of a PBT suite is causally linked to the quality and complexity of its data
generation strategies. A simple strategy that only generates uniform,
"well-behaved" data is unlikely to uncover deep bugs. In contrast, a
sophisticated, composite strategy designed to produce pathological or "spiky"
data---for instance, a graph strategy that 95% of the time generates a random
graph but 5% of the time generates a graph with many nodes of degree zero---has
a much higher probability of discovering subtle flaws. The engineering
investment in designing these complex strategies has a direct and significant
return in the form of bugs found and system robustness gained. This approach
embodies a form of white-box testing, where knowledge of the algorithm's
potential weaknesses is used to guide the random data generator towards the
most problematic regions of the input space.

### 1.3. Accelerating strategy creation with `test-strategy`

While `proptest`'s combinators are powerful, manually implementing the
`Strategy` trait for every custom struct and enum in a large codebase like
`chutoro` can be tedious and boilerplate-intensive. The `test-strategy` crate
provides a high-level solution to this problem in the form of a derive macro,
`Arbitrary`.

By deriving this macro on a custom data structure, developers can instruct
`test-strategy` to automatically generate a corresponding `proptest::Strategy`
implementation. The macro inspects the fields of the struct or the variants of
the enum and combines the strategies for each component into a strategy for the
whole type. For example, given the following struct:

```rust
use test_strategy::Arbitrary;

#[derive(Arbitrary, Debug)]
struct MyStruct {
    #[strategy(1..=100u32)]
    val: u32,
    name: String,
}

```

The `#[derive(Arbitrary)]` macro will generate a strategy that produces
`MyStruct` instances where `val` is an integer between 1 and 100, and `name` is
an arbitrary `String`. This dramatically reduces the amount of manual effort
required to make the library's domain models testable, allowing engineers to
focus on defining properties rather than writing data generators.

### 1.4. The power of shrinking: Debugging with minimal counterexamples

Perhaps the single most important feature of `proptest` for debugging complex
systems is *shrinking*. When a property fails, it often does so on a large,
complex, randomly generated input---for example, a 10,000-node graph with a
specific topological feature. Attempting to debug a failure with such an input
is often intractable.

Shrinking is the process by which `proptest` takes the initial failing input
and systematically simplifies it, searching for a smaller, simpler input that
still causes the property to fail. It might try making numbers smaller,
removing elements from a collection, or picking an earlier variant of an enum.
This process continues iteratively until it finds a "minimal"
counterexample---the simplest possible input that reproduces the bug.

The result is that instead of a bug report like "Test failed on a 10,000-node
graph (seed: 12345)," the developer receives a report like "Test failed on a
3-node graph where two nodes are disconnected from the third." This minimal
counterexample is vastly easier to reason about and allows the developer to
quickly pinpoint the logical flaw in the code. The `ProptestConfig` struct
allows for the configuration of test execution parameters, such as the number of
`cases` to run. While increasing the number of cases improves the *coverage*
of the input space, it is the shrinking mechanism that makes that coverage
*practical* from a debugging and maintenance perspective. Without effective
shrinking, property-based testing in complex domains would be far less viable.

## Section 2: Invariant-based testing for the CPU HNSW graph

This section provides a detailed testing plan for the HNSW (Hierarchical
Navigable Small World) graph implementation. HNSW is a probabilistic data
structure with a set of complex structural invariants that are critical to its
performance and correctness. The goal of this PBT suite is to rigorously verify
these invariants under a wide range of data distributions and operational
sequences.

### 2.1. Characterizing the HNSW input space

The primary inputs for constructing an HNSW index are a set of high-dimensional
vectors, a distance metric (e.g., Euclidean, Cosine), and a set of construction
parameters (e.g., `M`, the maximum number of neighbours per layer, and
`ef_construction`, the size of the dynamic candidate list during insertion).
The PBT strategies must be designed to explore this input space thoroughly.

A `proptest` strategy will be developed to generate the input `Vec<Vec<f32>>`.
Crucially, this strategy must not be limited to generating uniformly random
vectors. Real-world data is often highly structured, and ANN algorithms like
HNSW can exhibit performance or correctness degradation on such data.
Therefore, the vector generation strategy will be a composite one, using
`prop_oneof!`, designed to produce varied distributions:

- **Uniformly Random Vectors:** Points scattered randomly within a hypercube.
    This serves as a baseline case.

- **Clustered Vectors:** A strategy that first generates `k` random centroid
    vectors and then generates points with a Gaussian or normal distribution
    around each centroid. This tests the algorithm's ability to handle dense
    regions in the vector space.

- **Low-Dimensional Manifold Vectors:** A strategy that generates points that
    lie on or near a lower-dimensional subspace (e.g., a plane or sphere)
    embedded within the high-dimensional space. This can challenge the
    layer-assignment heuristic in HNSW.

- **Vectors with Duplicates:** A strategy that explicitly introduces multiple
    copies of the same vector to test for correct handling of duplicate points.

Explicitly generating these "pathological" datasets proactively tests the
algorithm's robustness at its known weak points. That proactive strategy is far
more effective than waiting for failures to emerge from specific user data.

For the HNSW construction parameters, a struct like `HnswConfig` can derive
`Arbitrary`. This will allow `proptest` to automatically explore how the
algorithm behaves with different values for `M`, `ef_construction`, and other
tuning parameters, potentially uncovering bugs that only manifest under
specific configurations.

### 2.2. Core structural invariants of a valid HNSW graph

A correctly constructed HNSW graph must adhere to several structural invariants
at all times. The PBT suite will include functions to check these invariants,
which will be called within properties after construction or mutation
operations. The list below separates the normative insertion contract from the
checks the repository currently implements; where the two differ, the
difference is stated rather than implied.

- **Invariant 1: Layer Consistency:** For any node `u` that exists at a layer
    `L > 0`, that same node `u` must also exist at all lower layers `l` where
    `$0 \le l < L$`. A violation of this invariant would break the navigational
    structure of the graph.

- **Invariant 2: Neighbourhood size constraints:** The number of neighbours for
    any node at a layer `L > 0` must be less than or equal to the parameter
    `M`. The number of neighbours at the base layer (`L = 0`) must be less than
    or equal to `$2 \times M$`. These constraints are fundamental to the "Small
    World" property and keep the graph sparse.

- **Invariant 3: Entry Point Reachability:** Every node in the graph must be
    reachable from the designated global entry point. The insertion contract
    requires *base-layer* reachability through level-0 edges alone, because the
    level-0 best-first search produces the result set and upper layers only
    direct the descent to it. A graph with base edges `0`–`1` and `2`–`3`
    joined only by an upper-layer edge `0`–`2` satisfies cross-layer
    reachability while its base layer has two components. Greedy descent can
    cross that bridge, so nodes in the second component may still be returned
    when descent lands there, but level-0 search cannot leave the component it
    starts in. Insertion commit detects and repairs this split through a bounded
    level-0 cut check and component repair, described in
    `docs/chutoro-design.md` §6.5.1. The checker has two traversals:
    `HnswInvariant::Reachability` follows neighbours at every layer and accepts
    the bridged split, while `HnswInvariant::BaseReachability` follows level-0
    edges only and rejects it, so `check_all()` rejects it too. Broader
    enforcement evidence remains
    [issue #495](https://github.com/leynos/chutoro/issues/495). The test-only
    oracle in `chutoro-core/src/hnsw/tests/base_layer_reachability.rs` performs
    an independent base-layer-only breadth-first traversal. A node that becomes
    disconnected is no longer reliably searchable, violating the core purpose
    of the index.

- **Invariant 4: Bidirectional Links and permitted upper-layer isolation:**
    Many HNSW implementations rely on symmetric edges for efficient traversal.
    If the `chutoro` implementation assumes that an edge `$(u, v)$` implies the
    existence of an edge `$(v, u)$`, this property must be rigorously verified
    across the entire graph. Reciprocity is required at every layer for every
    retained edge. Isolation is not symmetric between layers: a node may hold
    an empty neighbour list at level 1 or above after an eviction, but an empty
    level-0 list violates the contract once the graph holds more than one
    populated node. The first insertion necessarily leaves its only node with
    no non-self neighbour, and the base-layer oracle accepts that singleton, so
    the non-isolation requirement applies from the second node onwards. See
    `docs/chutoro-design.md` §6.5.1 and
    [ADR 0012](adrs/adr-0012-upper-layer-isolation.md) for the policy and its
    search-quality trade-off.

- **Invariant 5: Neighbour integrity:** No node links to itself, and no target
    occurs twice in one neighbour list. A target may recur across layers.

- **Invariant 6: Maximal entry:** The entry point occupies the highest
    populated level. Ties at that level are permitted.

The checker enumerates seven invariants: layer consistency, degree bounds,
reachability, bidirectional links, neighbour integrity, maximal entry, and base
reachability.

The sequential-insertion property
`sequential_insertions_preserve_base_layer_invariants` generates small uniform
fixtures and asserts, after every public insert, that the base-layer oracle
reports no unreachable node, that every populated node beyond the first has a
non-empty level-0 list, and that level-0 edges are reciprocal. It also runs the
complete invariant suite before any test-side repair, including neighbour
integrity, maximum entry level and upper-layer degree and symmetry. Upper
layers may contain isolated nodes. Fixtures cover up to 20 points, one to four
dimensions and fan-out from 3 to 16 with construction width twice the fan-out.
The commit-level repair covers global splits. Focused tests exercise its
cut-check, spare-degree, and non-bridge eviction paths. The fixed-fixture
bootstrap and isolation tests remain in place alongside it, including the exact
issue #269 manifold counterexample.

The stateful mutation harness asserts the oracle after bootstrap before its
cross-layer test healing, and runs the complete suite after bootstrap. After
each mutation step it runs the complete suite until a deletion has been
applied, and from then on every invariant except `BaseReachability`. Test-only
deletion reconnects former neighbours only where degree limits allow, and the
healing helper follows every layer, so a deletion can leave a base-layer split
bridged by an upper layer that nothing repairs. A later insertion inherits that
split. The test `delete_then_healing_can_leave_a_bridged_base_split` pins a
deterministic witness. The harness records the base-layer state before and
after healing at debug level as diagnostic evidence rather than a connectivity
assertion. Enforcement lives in the insertion commit, the sequential-insertion
property, the issue #269 regression, its discoverability companion, and the
fixed bootstrap test, whose scopes are stated above.

### 2.3. Property-based tests for HNSW

With the input strategies and invariant checkers in place, the following
properties will be implemented.

#### 2.3.1. Property 1: Search correctness (oracle-based testing)

This is the most critical property for the HNSW component. It directly verifies
that the index fulfils its primary function: finding approximate nearest
neighbours efficiently.

- **Description:** The property will first generate a set of vectors and HNSW
    construction parameters. It will then build an HNSW index from these
    vectors. Subsequently, it will generate a random query vector and a value
    for `k`. The test will find the `k` nearest neighbours to the query vector
    using two different methods:

    1. The `chutoro` HNSW index's search function.

    2. A simple, trusted, brute-force linear scan that computes the distance
        to every point in the dataset and sorts the results. This linear scan
        acts as the "oracle."

- **Assertion:** The property will assert that the set of neighbours returned
    by the HNSW search is identical to the set returned by the brute-force
    oracle. For an ANN algorithm, this can be relaxed to assert a minimum
    recall percentage (e.g., `recall >= 0.99`), especially for larger datasets
    where perfect recall may not be guaranteed.

- **Justification:** This property provides an end-to-end correctness check.
    It validates not only the graph structure, but it also covers the search
    algorithm that navigates it. Furthermore, this test serves a dual purpose.
    By timing both the HNSW search and the brute-force search within the
    property, the test can log the performance speedup. Aggregating this data
    across a CI run provides a statistical distribution of the algorithm's
    performance on varied data. A sudden drop in the average speedup ratio can
    signal a performance regression, transforming the PBT suite into a
    lightweight performance monitoring tool and providing early warnings
    without the overhead of a dedicated benchmarking framework for every pull
    request.

#### 2.3.2. Property 2: Structural integrity after operations

This property tests the robustness of the graph's mutation logic, which is a
common source of subtle bugs like dangling pointers or inconsistent state.

- **Description:** This will be a stateful property test. The `proptest`
    strategy will generate an initial set of vectors and a sequence of
    subsequent operations. The `Operation` enum will include variants like
    `Add(Vector)`, `Delete(NodeId)`, and potentially `Reconfigure(HnswConfig)`.

- **Execution Flow:**

    1. Build an initial HNSW index from the starting vectors.

    2. Verify that all core structural invariants from section 2.2 hold.

    3. Iterate through the generated sequence of operations, applying each one
        to the index.

    4. After *every* operation, re-verify that the structural invariants still
        hold. Base reachability is excluded once a deletion has been applied,
        because test-only deletion does not guarantee it (section 2.2).

- **Justification:** This property targets bugs that arise from the complex
    state transitions involved in adding or removing nodes from the
    multi-layered graph structure. A deletion, for example, must correctly
    update neighbour lists across multiple layers without violating degree
    constraints or creating disconnected components.

##### Debugging proptest failures

Property failures are reproducible and diagnosable with deterministic seeds.

1. Reproduce the failure locally with the reported seed:

   ```sh
   cargo test --seed <SEED> -p chutoro-core \
     hnsw_mutations_preserve_invariants_proptest --exact --nocapture
   ```

2. Enable verbose logging to trace each mutation and invariant check:

   ```sh
   RUST_LOG=debug cargo test --seed <SEED> -p chutoro-core \
     hnsw_mutations_preserve_invariants_proptest --exact --nocapture
   ```

3. Interpreting violations:

   - `MissingBacklink { origin, target, layer }` means the forward edge was
     retained, but the reverse link was trimmed or never added
   - `LayerConsistency { .. }` indicates that a node references a neighbour
     slot that is missing, or the neighbour exists but exposes too few layers
   - Use `collect_all_with_logging()` from the invariant checker to capture
     and log multiple violations before shrinking.

4. Shrinking: proptest will minimize the failing sequence; inspect the printed
   "minimal failing input" to focus on the smallest reproducing plan.

5. Common patterns: high fan-out trims that evict the new node, deletes that
   disconnect the entry point, and mixed reconfigure + delete sequences that
   shrink lower layers before reciprocity is restored.

#### 2.3.3. Property 3: Idempotency of insertion

This property verifies that the insertion logic correctly handles duplicate
data and avoids unintended side effects.

- **Description:** The strategy will generate a set of vectors and select one
    vector to be the "duplicate." It will then construct two HNSW indices. The
    first index will be built from the original set of vectors. The second
    index will be built from the same set, but with the "duplicate" vector
    added multiple times. The property will assert that the final graph
    structures of both indices are identical.

- **Justification:** A robust system should produce the same result
    regardless of how many times the same piece of data is inserted. This test
    ensures that repeated insertions do not corrupt the graph state, for
    example by creating duplicate nodes or exceeding degree constraints.

##### Implementation notes

The idempotency property is implemented in `idempotency_property.rs` and
validates that:

1. Duplicate insertions are rejected with `HnswError::DuplicateNode`
2. The graph state remains unchanged after rejection
3. Structural equality is verified by comparing entry points, node presence,
   and sorted neighbour sets at each level

Key design decisions:

- **Snapshot-based comparison:** Rather than comparing two separately built
  indices (which can differ due to Rayon parallelism), the test snapshots the
  graph before duplicate attempts and verifies no change occurred afterwards.
- **Sequence numbers excluded:** Node sequence numbers are excluded from
  comparison as they are insertion order artefacts.
- **Neighbour lists compared as sorted sets:** Order-independent comparison
  ensures equivalence regardless of internal ordering.
- **Early rejection verification:** Each duplicate insertion attempt must
  return `DuplicateNode` error; any other error or success indicates a bug.

## Section 3: Verifying the candidate edge harvest algorithm

This section details the testing strategy for the Candidate Edge Harvest
algorithm. This algorithm is likely a heuristic used during graph construction
(e.g., for NN-Descent or a similar neighbour-graph refinement process). Testing
heuristics with PBT presents a different challenge than testing algorithms with
a single, well-defined correct answer. The focus shifts from verifying a
specific output to ensuring the output adheres to a set of desirable properties
and behavioural bounds.

### 3.1. Characterizing the input and output space

- **Input:** The primary input is a graph, likely represented as an adjacency
    list, where each node has a set of "candidate" neighbours. This graph is
    the result of a prior, possibly noisy, neighbour-finding step.

- **Output:** The output is a refined graph where the harvesting heuristic
    has been applied. This typically involves pruning some edges and adding
    others to improve the graph's quality (e.g., for subsequent search
    operations).

The `proptest` strategy for this component must generate a wide variety of
input graphs to test the heuristic's behaviour under different topological
conditions. A composite strategy using `prop_oneof!` will be designed to
generate graphs with distinct characteristics:

- **Random Graphs:** Erdos-Renyi style graphs where edges exist with a
    uniform probability.

- **Scale-Free Graphs:** Graphs exhibiting a power-law degree distribution,
    with a few high-degree "hub" nodes and many low-degree nodes. These are
    known to be challenging for many graph algorithms.

- **Grid or Lattice Graphs:** Highly structured graphs with uniform local
    connectivity.

- **Graphs with Disconnected Components:** To test how the heuristic behaves
    when the input is not fully connected.

By systematically generating these varied topologies, it becomes possible to
establish connections between the input structure and the heuristic's
behaviour. If, for example, a property consistently fails only on scale-free
graphs, it provides a powerful clue that the heuristic's logic is flawed in its
handling of high-degree nodes. This targeted diagnostic information is far more
valuable than a single, isolated failure on a random input and can guide
developers directly to the logical flaw.

### 3.2. Defining heuristic invariants and properties

Since there is no single "correct" output, the properties for the harvesting
algorithm will verify its behavioural characteristics.

- **Property 1: Determinism:** For a given input graph and a fixed random
    seed, the output of the harvesting algorithm must be identical across
    multiple runs. Many heuristics involve choices, and it is critical to
    ensure these choices are made deterministically (e.g., by sorting
    candidates before selection) rather than being subject to uncontrolled
    sources of randomness like `HashMap` iteration order. This property ensures
    the algorithm is repeatable and debuggable.

- **Property 2: Adherence to Degree Constraints:** The heuristic is often
    responsible for managing the graph's density. This property will assert
    that the degree of any node in the output graph is within a specified,
    acceptable range (e.g., `prop_assert!(graph.degree(node) <= MAX_DEGREE)`).
    This verifies that the edge pruning logic is working correctly and not
    creating overly dense nodes that would harm search performance.

- **Property 3: Connectivity Preservation (or Bounded Destruction):** A good
    refinement heuristic should not catastrophically degrade the graph's
    connectivity. This property will check that if the input graph is
    connected, the output graph is also connected. If the heuristic is
    intentionally aggressive, the property can be relaxed to assert that the
    number of connected components does not increase by more than a small,
    bounded amount.

- **Property 4: Reverse nearest neighbour (RNN) inclusion:** A common
    heuristic in neighbour graph construction is based on the idea of
    strengthening symmetric connections. The property can verify that the
    heuristic is working as intended by asserting that the proportion of
    symmetric (RNN) edges in the output graph is significantly higher than in
    the input graph. This provides a quantitative measure of the heuristic's
    effectiveness.

These properties do more than just pass or fail; they provide quantitative
measurements of the output graph's characteristics (degree distribution,
connectivity, symmetry). By logging these metrics during PBT runs, the test
suite becomes an analysis tool. Engineers can observe how the heuristic behaves
across thousands of generated graph topologies. This data can then be used to
make informed, data-driven decisions when tuning the heuristic's internal
parameters for optimal real-world performance.

#### 3.2.1. Additions (2026-01-25)

**Note:** The initial implementation focused on validating the topology
generators. The following proposals extend Section 3.2 to cover the *harvested
output graph* directly and are tracked in the roadmap.

- **Output edge validity:** Assert the harvested graph contains no self-loops
  and no edges that reference nodes outside the input graph.
- **Output degree constraints:** Re-check per-topology degree ceilings *after*
  harvesting to ensure pruning and insertion logic stays within bounds.
- **Connectivity preservation or bounded destruction:** When the input graph is
  connected, assert the harvested graph remains connected (or does not exceed a
  bounded increase in connected components for aggressive modes).
- **RNN uplift relative to input:** Require the harvested graph to improve
  symmetric neighbour ratios compared to the input (or exceed a minimum delta),
  rather than only meeting an absolute floor.

Implementation note (2026-01-26): the harvested-output suite defines the
harvested graph as the union of mutual top-k neighbour edges and the minimum
spanning forest of the input graph. The top-k value is derived from the
topology degree ceiling as `min(max_k, max(2, ceiling - 1))`, then clamped to
`node_count - 1`. `max_k` is 5 for most topologies and 2 for disconnected
fixtures, keeping degree limits intact while boosting symmetry and preserving
connectivity.

## Section 4: Ensuring correctness in the parallel Kruskal's MST implementation

This section addresses the verification of the parallel implementation of
Kruskal's algorithm for finding a Minimum Spanning Tree (MST). Testing a
parallel algorithm requires a dual focus: ensuring the final result is correct
according to the mathematical definition of an MST, and ensuring the
implementation is free from concurrency bugs like race conditions and
non-determinism.

### 4.1. Defining the invariants of a minimum spanning tree (MST)

Any graph claiming to be an MST of a given input graph must satisfy a set of
strict mathematical invariants. These form the basis of the property tests.

- **Invariant 1: Acyclicity:** The output graph must be a forest (or a tree
    if the input is connected), meaning it must not contain any cycles. This
    can be verified with a cycle detection algorithm (e.g., using a Disjoint
    Set Union data structure).

- **Invariant 2: Connectivity:** If the input graph is connected, the output
    graph must span all vertices and must also be connected. This ensures it is
    a *spanning* tree.

- **Invariant 3: Minimality (The Cut Property):** This is the defining
    property of an MST. For any "cut" that partitions the graph's vertices into
    two disjoint sets, if an edge `$(u, v)$` from the MST crosses that cut, its
    weight must be less than or equal to the weight of any other edge that also
    crosses the cut. While difficult to check directly, this property is
    implicitly verified by comparing the total weight of the tree against an
    oracle.

- **Invariant 4: Edge Count:** For a connected input graph with `$V$`
    vertices, the resulting MST must contain exactly `$V - 1$` edges.

### 4.2. Strategies for generating pathological graphs

The correctness and stability of a parallel algorithm are most effectively
tested by feeding it inputs designed to stress its concurrency logic. The
`proptest` strategy for generating the input weighted, undirected graph will
therefore be the most critical component of this test suite. It will be a
composite strategy using `prop_oneof!` to generate graphs specifically designed
to probe for weaknesses.

- **Graphs with Unique Edge Weights:** This is the simplest case, where the
    MST is unique and the greedy choices made by Kruskal's algorithm are
    unambiguous. This serves as a baseline correctness check.

- **Graphs with Many Identical Edge Weights:** This is the most important and
    challenging case. When multiple edges have the same weight, there can be
    multiple valid MSTs with the same total weight. A parallel implementation
    must handle the ambiguity of which edge to select next in a correct and
    deterministic manner. This scenario is designed to create contention and
    flush out race conditions in the logic that merges components or selects
    edges in parallel.

- **Disconnected Graphs:** The algorithm should correctly produce a minimum
    spanning *forest*, one MST for each connected component of the input graph.

- **Dense vs. Sparse Graphs:** The test suite will generate graphs at both
    extremes of edge density to ensure the algorithm's performance and
    correctness are not dependent on the graph's sparsity.

### 4.3. Property-based tests for parallel Kruskal's

The following properties will be implemented to verify the parallel Kruskal's
implementation against the invariants and pathological inputs.

______________________________________________________________________

## Appendix A: Verus candidates for edge harvest proofs

The following edge-harvest behaviours are deterministic and bounded enough to
be verifiable with Verus at reasonable effort. These proposals complement the
proptest coverage and focus on pure helpers with well-scoped inputs.

Verus and Kani complement `proptest`. For an invariant over a range of inputs,
either `proptest` or Kani satisfies the requirement, while introduced lemmas
and contractual business logic independently require a substantive Verus proof,
even when `proptest` can exercise the rule. Verus is also the tool for
unbounded properties that resist both. Each tool checks a different artefact
and carries a different cost at review time; see
[Choosing a verification tool](developers-guide.md#choosing-a-verification-tool)
and
[ADR 002 § Complementary Testing Strategy](adrs/adr-0002-adoption-of-kani-formal-verification.md#complementary-testing-strategy).

### A1: `extract_candidate_edges` invariants

Location: `chutoro-core/src/hnsw/insert/mod.rs`

Prove that for any `InsertionPlan`:

- All edges have `source == source_node`.
- No self-edges are emitted (`target != source_node`).
- The `sequence` field is preserved (`sequence == source_sequence`).
- Edge count equals total neighbours across layers minus any self-neighbours.

This helper is pure, deterministic, and bounded by the plan input, making it a
strong Verus target.

### A2: `CandidateEdge::canonicalize` properties[^1]

Location: `chutoro-core/src/hnsw/types.rs`

Prove that:

- The returned edge satisfies `source <= target`.
- `distance` and `sequence` fields are preserved.

### A3: `EdgeHarvest::from_unsorted` ordering

Location: `chutoro-core/src/hnsw/types.rs`

Prove that:

- The output is a permutation of the input.
- The output is sorted by `(sequence, Ord)`.

This is feasible if a trusted `sort_unstable_by` specification is accepted or
the sort is replaced with a verified routine.

[^1]: The preferred method uses Oxford spelling. The legacy
    `CandidateEdge::canonicalise` alias remains available for API compatibility.

#### 4.3.1. Property 1: Equivalence with a sequential oracle

This is the primary correctness check for the algorithm.

- **Description:** For any generated input graph, the test will compute the
    MST using two methods:

    1. The `chutoro` parallel Kruskal's implementation.

    2. A simple, trusted, sequential implementation of Kruskal's algorithm,
        which can be implemented directly in the test suite. This sequential
        version serves as the oracle.

- **Assertion:** The property will assert that the *total weight* of the MST
    produced by the parallel implementation is identical to the total weight of
    the MST produced by the sequential oracle. It is crucial to compare total
    weights rather than the set of edges, as multiple valid MSTs with the same
    weight can exist if the graph contains duplicate edge weights.

- **Justification:** This property provides a strong guarantee of correctness
    against a known-good implementation. This test also implicitly enforces a
    deterministic tie-breaking rule. The sequential oracle, by sorting edges,
    has a stable, implicit rule for which edge to pick first among those with
    equal weight. By comparing results, the PBT suite pressures the parallel
    implementation to conform to a similarly deterministic behaviour, making
    the algorithm's output fully predictable even in ambiguous cases.

#### 4.3.2. Property 2: Structural invariant verification

This property provides a secondary correctness check that does not rely on the
oracle.

- **Description:** For any MST or minimum spanning forest produced by the
    parallel algorithm, this test will directly verify the structural
    invariants defined in section 4.1. It will run a cycle detection algorithm,
    check for connectivity on the appropriate vertex sets, and verify that the
    number of edges is correct (`$V - C$`, where `$C$` is the number of
    connected components).

- **Justification:** This test ensures that the output is a structurally
    valid spanning tree/forest, guarding against bugs that might lead to a
    graph with the correct weight but an invalid structure (e.g., containing a
    cycle). It provides a safety net in the unlikely event that the sequential
    oracle itself has a bug.

#### 4.3.3. Property 3: Concurrency safety

This property is specifically designed to detect non-determinism arising from
race conditions.

- **Description:** Within a single `proptest!` execution, this property will
    run the parallel Kruskal's algorithm on the *same input graph* multiple
    times in a loop (e.g., 5-10 times). It will then assert that the total
    weight, component count, and exact edge list of the resulting forest are
    identical in every run.

- **Justification:** This is a repeatability check at the configured worker
    count. It complements the explicit thread-count determinism property below
    and the direct `ConcurrentUnionFind::try_union` stress test, which exercise
    concurrency through dedicated workers and pools.

#### 4.3.4. Property 4: Thread-count determinism

- **Description:** Execute parallel Kruskal on the same `EdgeHarvest` fixture
    in dedicated Rayon thread pools configured with one and eight worker
    threads. Compare the complete `MinimumSpanningForest` values produced by
    both pools.

- **Justification:** The property verifies that the MST result is independent
    of the Rayon worker count. It uses explicit `ThreadPoolBuilder` pools so
    the coverage does not depend on, or mutate, the ambient
    `RAYON_NUM_THREADS` setting used by CI.

### Table 4.1: Summary of core properties and invariants

| **Component**          | **Property Name**         | **Invariant(s) Protected**                          | **Test Method**                           |
| ---------------------- | ------------------------- | --------------------------------------------------- | ----------------------------------------- |
| HNSW                   | Search Correctness        | Returns the true (or near-true) k-NN set            | Oracle (Brute-Force Linear Scan)          |
| HNSW                   | Structural Integrity      | Layer Consistency, Neighbourhood Size, Reachability | Stateful Invariant Checks After Mutations |
| HNSW                   | Idempotency of Insertion  | State is unaffected by duplicate insertions         | Comparison of graph states                |
| Candidate Edge Harvest | Determinism               | Repeatable output for a given input                 | Multiple runs and comparison              |
| Candidate Edge Harvest | Degree Constraints        | Node degrees remain within specified bounds         | Direct graph traversal and degree check   |
| Candidate Edge Harvest | Connectivity Preservation | Graph connectivity is not catastrophically degraded | Comparison of connected components        |
| Parallel Kruskal's MST | Equivalence with Oracle   | MST Minimality (Correct Total Weight)               | Oracle (Sequential Kruskal's)             |
| Parallel Kruskal's MST | Structural Integrity      | Acyclicity, Connectivity, Edge Count                | Direct Invariant Checks                   |
| Parallel Kruskal's MST | Concurrency Safety        | Determinism, Freedom from Race Conditions           | Repeated Execution & Comparison           |
| Parallel Kruskal's MST | Thread-Count Determinism  | Identical output at one and eight Rayon threads     | Explicit ThreadPoolBuilder Pools          |

## Section 5: A two-tiered CI architecture with GitHub Actions

To effectively integrate this PBT framework into the development lifecycle, a
two-tiered CI architecture will be implemented using GitHub Actions. This
architecture is designed to balance two competing needs: the need for rapid,
low-friction feedback for developers during the pull request process, and the
need for deep, exhaustive verification to catch rare and subtle bugs.

### 5.1. The lightweight PR suite: Rapid feedback

The primary goal of this suite is to provide essential correctness checks on
every pull request without imposing a significant delay on the development
workflow.

- **Trigger:** This workflow will be triggered on every push to a pull
    request targeting the main branch, using the `on: [pull_request]` event.

- **Configuration:**

  - **Test Cases:** The `ProptestConfig` will be set to a relatively low
        number of test cases (e.g., `cases: 250`). This provides a reasonable
        level of coverage to catch common regressions and simple bugs quickly.
        The HNSW mutation property caps non-forked PR runs at its default
        64-case budget because each generated case can rebuild and revalidate
        the graph after multiple mutation steps.

  - **Timeout:** A hard timeout will be enforced on the job using
        `timeout-minutes: 20` in the GitHub Actions workflow configuration.
        This sits above the longest PR-tier `nextest` slow-timeout, so checkout,
        setup, and earlier property tests cannot exhaust the whole job budget.
        It still prevents a misbehaving or non-terminating test from blocking
        the entire CI queue.

  - **Runner:** The workflow uses a 2-core Ubicloud executor. What the paid
        runner buys is the queue, not the cores: GitHub's hosted queue can
        stretch to hours during busy periods, while the suites themselves
        were measured at 21 to 24 seconds of compilation and 250 cases on
        eight cores, so eight cores bought nothing worth paying for. Wall
        times before and after the change are in the developers guide.

- **Optimization via selective execution:** To minimize CI costs and feedback
    time, the workflow will be structured into separate jobs for each major
    component (HNSW, Kruskal, etc.). Path-based filtering will be used to
    ensure that only the relevant test suite is run. For example, a change to
    files within `src/hnsw/` will only trigger the HNSW PBT job. This prevents
    redundant test runs and provides more targeted feedback.

The weekly HNSW mutation run divides its 25,000 cases into 25 batches of 1,000.
The first uses the original fixed seed and subsequent batches increment it.
Each starts with a seed and elapsed-time line in the mutation log and ends with
a summary line, which is marked `incomplete` if the batch fails or is stopped.
The weekly job uploads the log and the batches' case records whether it passes
or fails. Replay a whole batch with the logged `PROPTEST_RNG_SEED` and the
environment and exact nextest selector in
`scripts/run-hnsw-mutation-batches.sh`.

A case record identifies the exact case within a batch. Before each case, the
property stores the input in `last-case.json`, with every float as its bit
pattern. It then logs the time and peak memory at each phase of the case, and
on completion the outcome and duration. The summary can therefore separate a
stalled case from time spent outside the cases. After a case fails or exceeds
its limit, proptest tries smaller inputs, so the record first sets the original
case aside. A replay prefers that case. An ignored test replays the stored
input; the script's header gives the command. Neither replay fixes the graph
built from the input, because insertion staging visits its updates in hash-map
order (issue #570). The replay test therefore repeats the case 20 times, and a
pass does not clear the case. The replay stops after 200 seconds, the weekly
limit of ten seconds for each attempt, and fails if every attempt is rejected.

A batch allows ten seconds per case. proptest enforces that limit in two ways.
A case that returns late is marked as failed, and its process carries on. For a
case that does not return, the parent checks every ten seconds whether its
child has made progress. It kills the child if there was none, and then starts
another. A stalled case can therefore run for longer than ten seconds, and a
timeout does not always mean that a process was killed.
`PROPTEST_MAX_SHRINK_TIME` stops the search for a smaller failing case after
thirty seconds, but it does not interrupt a case that is already running. The
batch script stops after 1,800 seconds plus fifteen seconds for termination. On
termination it prints the partial summary first, then waits for the test
runner, so that a runner that ignores the signal is still killed. The other
HNSW properties then run in the same step under their own limits. A timeout
fails the lane. What made the original mutation run stall is not known. The
separate manifold regression runs without the weekly draw.

The weekly job also runs `sequential_insertions_preserve_base_layer_invariants`
at 25,000 forked cases. It had no allowance of its own, so the 60-second
default stopped it on 6, 13 and 20 December 2026. It took 164 seconds on a busy
32-core host, and the `ci` profile now allows it 600 seconds. Any property
added to the weekly job needs an allowance measured at that case count.

### Table 5.1: Comparison of CI suite configurations

| **Parameter**          | **PR Suite (Lightweight)**       | **Weekly Suite (Exhaustive)**           |
| ---------------------- | -------------------------------- | --------------------------------------- |
| **Trigger**            | `on: pull_request`               | `on: schedule` (e.g., weekly)           |
| **`Proptest` Cases**   | `250` (default)                  | `25,000` (via env var `PROGTEST_CASES`) |
| **`Proptest` Forking** | `false`                          | `true`                                  |
| **Runner**             | `ubicloud-standard-2`, see below | `ubuntu-latest`                         |
| **Job Timeout**        | `20 minutes`                     | `120 minutes`                           |
| **Execution Scope**    | Path-filtered (selective jobs)   | Full repository test suite              |
| **Failure Action**     | Block PR merge                   | Alert team & upload failure artefact    |

A fork's pull request cannot obtain an Ubicloud runner, so the PR suite's
runner is selected from the event rather than named outright. The failure
without the fallback is not a slow lane but an unassignable job: it waits
forever and the pull request never reports. Every paid lane in this repository
carries the same fork-fallback rule, in the form the pull-request lanes use and
shown in the blueprints below. A lane that also serves a schedule composes that
rule with an event guard, so its expression is longer while the rule is the
same:

```yaml
runs-on: >-
  ${{ github.event.pull_request.head.repo.fork
      && 'ubuntu-latest' || 'ubicloud-standard-2' }}
```

`docs/developers-guide.md` holds the placement rule, the composed form the
lanes that also serve a schedule use, and the contract that pins both arms. The
weekly suite is unaffected: it is off the developer feedback path and runs on
GitHub-hosted runners, where a public repository's Linux minutes are free.

### 5.2. The weekly deep-coverage analysis: Exhaustive verification

The goal of this suite is to perform a much more intensive search for bugs that
are too computationally expensive to run on every PR. This is where the true
power of PBT to find deep, rare bugs is realized.

- **Trigger:** This workflow will run on a fixed schedule, for example, every
    Sunday at 2:00 AM UTC, using the `on: schedule: - cron: '0 2 * * 0'` syntax.

- **Configuration:**

  - **Test Cases:** The number of test cases will be significantly
        increased. This will be managed via an environment variable,
        `PROGTEST_CASES=25000`, which the test runner code will be configured
        to read. This allows the same test code to be used in both suites, with
        behaviour configured at the CI level.

  - **Forking:** `proptest` will be configured with `fork: true`. This runs
        each set of test cases for a property in a separate process. It
        provides better isolation, preventing a crash or memory corruption bug
        in one test from bringing down the entire test suite.

  - **Timeout:** The job timeout will be extended significantly, for
        example, to `timeout-minutes: 120`, to accommodate the much longer run
        time.

- **Failure Management:** Failures in the weekly run require a robust
    reporting mechanism.

  - **Artefacts:** When a `proptest` test fails, it reports the seed that
        can be used to reproduce the failure. The CI workflow will be
        configured to capture this seed from the test logs and upload it as a
        build artefact. This allows a developer to download the seed and
        reproduce the exact failing test case locally without needing to re-run
        the entire 25,000-case suite.

  - **Notifications:** The workflow will be configured to send an automated
        notification (e.g., to a designated Slack channel or mailing list) upon
        failure, ensuring that the team is promptly alerted to any regressions
        discovered by the deep analysis.

#### 5.2.1. What forking actually requires (2026-09-15)

`fork: true` was configured as above and the weekly lane ran no cases at all
for months. proptest re-executes the test binary to run the cases in a child
process and selects the child's test with libtest's `--exact`, so it needs
`Config::test_name` to hold that test's own path. Suites written with the
`proptest!` macro get one for free, because the macro derives it from the
function it is generating. The four suites here that build a `TestRunner` by
hand did not, and proptest refuses to fork without one: each panicked in six to
seven milliseconds before drawing a case. Run 34744512753 stopped the
`edge_harvest` leg at seven of forty-two tests. See issue #260.

Two remedies apply, and which one is right depends on whether the suite reasons
about a single case or about the whole run.

- **Supply the path.** The HNSW mutation and search suites assert per case,
  so a child process is exactly the isolation forking is for. They now take
  their own libtest path from the `forked_proptest!` macro in
  `chutoro-core/src/hnsw/tests/property/tests.rs`, which derives it from the
  generated function's identifier. A handwritten string would survive a rename
  and send the child to select a test that no longer exists, and a child that
  selects nothing reports nothing.

- **Refuse to fork.** The harvested-output suite collects one metrics record
  per case and then asserts over the collection, taking a median RNN delta and
  a percentage of connected cases that stayed connected. Those pushes would
  land in the child, and the parent would assert over an empty vector. It pins
  `fork: false` regardless of what the profile asks for, with the reason
  recorded at the function. Forking there would convert a loud abort into a
  wrong answer.

The HNSW idempotency suite already pinned `fork: false`, for cost rather than
correctness; it now carries a path as well, so that re-enabling forking cannot
reintroduce the defect.

`a_forked_run_executes_at_least_one_case` in
`chutoro-core/src/hnsw/tests/property/test_runner_support/runner_wrappers_tests.rs`
holds the whole mechanism up. It forks a property that fails on every input,
and then discriminates twice.

That a case ran at all is the difference between `Fail` and `Abort`: proptest
returns `Abort` when the child appended nothing to its replay file, which is
what naming a test that does not exist produces, while a missing path does not
get that far because proptest refuses to fork without one.

That the case ran in a child is the difference between the two `Fail` reasons.
A child's failure travels back through the replay file, which records that the
case failed and not what it said, so the parent reports its own wording. Seeing
the property's own message back would mean the opposite of what is wanted: that
the run never left the parent process and `fork` was not in effect. Each
outcome is reported by name, so a regression says which it was instead of
leaving a panic in a log nobody reads.

### 5.3. YAML configuration blueprints

The following provides skeleton YAML configurations for the two GitHub Actions
workflows.

#### 5.3.1. `pr-checks.yml`

```yaml
name: PR Checks

on:
  pull_request:
    branches: [ main ]

jobs:
  test-hnsw:
    if: |
      github.event.pull_request.draft == false &&
      (contains(github.event.pull_request.labels.*.name, 'run-ci'))
    runs-on: >-
      ${{ github.event.pull_request.head.repo.fork
          && 'ubuntu-latest' || 'ubicloud-standard-2' }}
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v3
      - name: Setup Rust toolchain
        uses: actions-rs/toolchain@v1
        with:
          toolchain: stable
          override: true
      - name: Run HNSW PBT Suite
        run: cargo test --package chutoro --test hnsw_pbt -- --nocapture

  test-kruskal:
    if: |
      github.event.pull_request.draft == false &&
      (contains(github.event.pull_request.labels.*.name, 'run-ci'))
    runs-on: >-
      ${{ github.event.pull_request.head.repo.fork
          && 'ubuntu-latest' || 'ubicloud-standard-2' }}
    timeout-minutes: 20
    steps:
      - uses: actions/checkout@v3
      - name: Setup Rust toolchain
        uses: actions-rs/toolchain@v1
        with:
          toolchain: stable
          override: true
      - name: Run Kruskal PBT Suite
        run: cargo test --package chutoro --test kruskal_pbt -- --nocapture

```

*(Note: The above uses labels for triggering as a robust alternative to path
filtering, which can be complex with workspace dependencies.)*

#### 5.3.2. `weekly-deep-test.yml`

```yaml
name: Weekly Deep Coverage Analysis

on:
  schedule:
    - cron: '0 2 * * 0' # Every Sunday at 2 AM UTC
  workflow_dispatch: # Allows manual triggering

jobs:
  deep-test:
    # Weekly work is off the feedback path, so it never runs on a paid
    # runner; see the developers guide's placement rule.
    runs-on: ubuntu-latest
    timeout-minutes: 120
    steps:
      - uses: actions/checkout@v3
      - name: Setup Rust toolchain
        uses: actions-rs/toolchain@v1
        with:
          toolchain: stable
          override: true
      - name: Run Full PBT Suite (Deep)
        env:
          PROGTEST_CASES: "25000"
          RUST_BACKTRACE: "1"
        run: |
          cargo test --workspace -- --nocapture || \
            (echo "PROGTEST_FAILURE_SEED=$(grep -o 'proptest-seed: [0-9]*' test_output.log \
              | cut -d' ' -f2)" >> $GITHUB_ENV && exit 1 \
            )
        continue-on-error: true
      - name: Upload Failure Seed
        if: failure()
        uses: actions/upload-artifact@v3
        with:
          name: proptest-failure-seed
          path: |
            **/proptest-regressions/*
      - name: Notify on Failure
        if: failure()
        run: |
          # Add notification script here (e.g., curl to Slack webhook)
          echo "Weekly deep test failed. See artefacts for failure seed."

```

## Section 6: Strategic implementation and best practices

The successful adoption of this PBT framework requires more than just technical
implementation; it requires a strategic rollout plan, a commitment to best
practices, and a clear understanding of how to leverage the framework for
debugging and design improvement.

### 6.1. An incremental rollout plan

Adopting a new and powerful testing paradigm like PBT can have a learning
curve. To ensure successful adoption and build team expertise incrementally, a
phased rollout is recommended. This approach is fundamentally a risk mitigation
strategy. By starting with the most straightforward component, the team can
build confidence and familiarity with the tools and concepts before tackling
the more nuanced and complex testing challenges.

- **Phase 1: Foundations & Parallel Kruskal's.** This is the ideal starting
    point. Kruskal's algorithm has a clear, binary definition of correctness
    and a simple oracle (a sequential implementation). This allows the team to
    focus on learning the `proptest` API, writing basic strategies, and
    understanding the test-failure-debug cycle in a controlled environment.

- **Phase 2: HNSW Integration.** With the fundamentals established, the team
    can move on to the HNSW component. This will introduce the challenges of
    testing a probabilistic data structure, requiring the implementation of
    more complex properties like approximate recall and stateful invariant
    checking. The strategies for generating varied vector distributions will
    also be a key learning objective.

- **Phase 3: Heuristic Verification & CI Integration.** The final
    implementation phase involves tackling the Candidate Edge Harvest
    algorithm. This will require the team to fully embrace the concept of
    testing for behavioural properties rather than a single correct answer.
    Once all three test suites are implemented and stable, they will be
    integrated into the two-tiered CI pipeline described in Section 5.

### 6.2. Writing effective and maintainable properties

- **Focus:** Each `proptest!` block should test a single, well-defined
    property or invariant. Avoid creating monolithic tests that check multiple
    unrelated things.

- **Composability:** Data generation logic should be encapsulated in
    standalone functions that return an `impl Strategy`. These functions should
    be placed in a dedicated, shared module (e.g., `tests/strategies.rs`) to
    promote reuse across different test suites.

- **Clarity:** Use the `prop_assert!` macros with descriptive failure
    messages (e.g.,
    `prop_assert!(is_acyclic, "The generated MST contains a cycle")`). This
    provides immediate context when a test fails.

### 6.3. Debugging `proptest` failures

When a test fails, `proptest` provides a detailed report. The key piece of
information is the failure seed. To debug, a developer can set the
`PROGTEST_SOURCE_FILE` environment variable to point to the failing test file
and run the test again. `proptest` will automatically pick up the failure from
the regression directory and deterministically reproduce it. The most important
step is to analyse the *shrunken* counterexample provided in the report. This
minimal input is the key to understanding the root cause of the bug, as
described in Section 1.4.

### 6.4. Performance profiling of the test suite

The test suite itself is code and can have performance bottlenecks,
particularly in complex data generation strategies. If the weekly CI run time
becomes unacceptably long, tools like `cargo-flamegraph` should be used to
profile the test execution. This can identify slow strategies that may need
optimization.

### 6.5. Future work: Extending the framework

The PBT framework established here for the core algorithms can and should be
extended to other parts of the `chutoro` library. Potential future targets
include:

- **Serialization/Deserialization:** Properties can be written to assert that
    for any generated `Hnsw` graph, `deserialize(serialize(graph)) == graph`.
    This is a classic "round-trip" property test.

- **Data Ingestion Pipelines:** Test that the data processing pipeline is
    robust to malformed or unexpected input formats.

- **Other Graph Algorithms:** Apply the same principles of invariant-based
    testing to any other graph algorithms within the library.

Ultimately, this PBT suite should be promoted as a key quality feature of the
`chutoro` project, providing a strong, verifiable guarantee of correctness to
its users.

The process of building this framework will also yield a significant, positive
side effect on the library's design. As engineers attempt to write `proptest`
strategies for the library's data structures, they will inevitably find that
APIs which are stateful, highly coupled, or have complex setup requirements are
difficult to test. For instance, if creating a data structure for a test
requires five separate method calls, it signals a design smell. This difficulty
provides strong, direct feedback that the API could be improved. The effort to
make the code more testable---for example, by creating a simple `::new()` or
`::from_vectors()` constructor---often leads to a cleaner, more modular, and
more ergonomic public API for the library's end-users. In this way, the PBT
suite acts as an evolutionary pressure, driving the entire codebase towards a
higher standard of quality and design.
