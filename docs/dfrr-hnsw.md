# DFRR/HNSW (Experimental)

## Status

`semantic-code-dfrr-hnsw` is an experimental kernel scaffold.
The production default remains `hnsw_rs` in `semantic-code-vector`.

## Current Scope

- Typed primitives:
  - `NodeId` (`u32` newtype with bounds checks; `u32::MAX` reserved sentinel)
  - `DfrrConfig` defaults and validation
- Typed error boundaries:
  - `GraphError`
  - `SnapshotError`
- Flat graph milestone:
  - `LevelGraph` and `FlatGraph` with contiguous adjacency layout
  - Per-level neighbor rows via `neighbor_slice`
  - `set_neighbor`, `degree`, and node growth with sentinel initialization
  - Bounds-aware level/node/slot validation with typed errors
- Vector storage milestone:
  - `VectorStore` trait for u8-quantized (`Sq8`) and native `f32` payloads
  - `QuantizedVectors` and `Float32Vectors` implementations with validated accessors
  - Typed vector-boundary errors and contiguous growth checks
  - Module scaffolding for upcoming milestones:
    - `graph`
    - `snapshot`
    - `mmap`

- Snapshot milestone:
  - `snapshot.rs` defines a three-file snapshot layout:
    - `manifest.json` for typed metadata
    - `graph.bin` for flat adjacency bytes
    - `vectors.bin` for flattened vector payload bytes
  - Snapshot writers support both `Sq8` and `F32` vector stores and emit CRC32 checksums for payload verification.
  - Snapshot readers verify exact byte counts, checksum matches, and geometry consistency before exposing any mapped bytes.
  - When hosted inside SCA v2 collection snapshots, the kernel can also persist full ready state under `dfrr/`, reusing the graph/vector snapshot layout plus companion files for binary vectors, rank index, node mapping, and state metadata.

## Cache locality rationale (Phase 03 Milestone 2)

- `LevelGraph` stores neighbor slots as a flat `Vec<u32>` so all rows for a node are contiguous.
- Lookup and traversal are aligned to predictable offsets (`node_index * max_neighbors + slot`), reducing pointer-chasing versus nested vectors.
- Sentinel-filled rows let append-only growth be `O(max_neighbors)` per node while retaining dense memory footprint.
- The same `NodeId` indexing scheme is carried across levels in `FlatGraph`, enabling deterministic per-level row mapping during traversal.

## Cache locality rationale (Phase 03 Milestone 3)

- Vector payloads remain contiguous per vector (`node_index * dimension + component`) so dequantization
  and copy-based scan paths walk memory predictably.
- Quantized u8 rows are compact enough to improve scan density; metadata is kept small and separate,
  so distance scoring can stream both arrays with stable stride.
- Future snapshot layouts can persist these exact contiguous rows without layout translation.

## Cache locality rationale (Phase 03 Milestone 4)

- Snapshot payloads stay in fixed-width, contiguous on-disk arrays:
  - adjacency stores as flat `u32` rows (`node_count × level_count × max_neighbors`).
  - vector payloads as contiguous slabs (`u32`-aligned `graph.bin` and typed vector bytes).
- Validation is performed in ascending-cost order (shape checks before checksum checks) so rejected snapshots fail fast without expensive decoding work.
- Cross-file determinism (same `NodeId` indexing across graph and vectors) makes round-trip and restart paths simple: load once, validate once, then reuse a single `NodeId` namespace across modules.

## Phase 05 — DFRR search loop with rank-based frontier

### Milestone 1: `RankIndex` — per-cluster rank computation

- `ClusterId` newtype (u32) with bounds validation (sentinel reserved as with `NodeId`).
- `RankIndex` maintains per-cluster `BTreeMap<OrderedFloat<f32>, Vec<NodeId>>` distance distributions.
- At query time, `percentile_rank(cluster_id, raw_distance)` converts a raw distance to a `[0.0, 1.0]` percentile by counting the fraction of cluster members with strictly lower distance.
- **Why ranks over raw distances**: In high-dimensional spaces, raw distances concentrate — most pairwise distances cluster near the same value, making raw distance bins useless for discrimination. Rank-based normalization is distribution-invariant: "10th percentile" always means "better than 90% of candidates in this cluster" regardless of the raw distance scale. When the codebase evolves and distance distributions shift, ranks shift automatically. No anchor CDF is needed.
- Single-node clusters always return rank 0.0 (degenerate case).
- Distance ties are handled: multiple nodes at the same distance share the same rank.
- Full serde support for snapshot persistence.

### Milestone 2: `BucketedFrontier` — rank-based bucketed frontier

- `BucketedFrontier` with N rank-percentile buckets (default 8).
- `push()` converts raw distance to rank via `RankIndex`, assigns to bucket.
- `pull_small(k)` drains from lowest-rank (best) non-complete bucket.
- `too_big()` / `median_split()` for oversized bucket management.
- `prune_complete(threshold)` marks buckets whose min_rank ≥ threshold as complete.
- `FrontierConfig` struct: `bucket_count`, `pull_size`, `split_threshold`.

### Milestone 3: `IndexState` — three-lane query architecture

- `IndexState` enum: `Staging` (flat brute-force), `Building` (background HNSW build), and `Ready` (HNSW).
- `FlatCosineIndex` for Lane 1 brute-force queries during HNSW build.
- `try_promote()` is async/polling: `Staging -> Building -> Ready` with in-flight query gating.
- Completeness tracks build progress as `indexed_count / total_count` while building.
- Staging + Building queries use flat cosine; Ready uses HNSW.
- Hard cutover design: no two-tier merge, clean state transition.
- `PromoteConfig` struct for threshold tuning.

### Milestone 4: Pivot Selection

- `choose_pivots()` from graph enterpoint + nearest neighbors.
- Deterministic ordering: distance ascending, then `NodeId` ascending.
- `select_descent_pivots()` from frontier entries for level-to-level transitions.
- `seed_frontier()` helper for rank-based pivot insertion.
- `PivotConfig` struct with `pivot_count` validation.
- Stub for future landmark/PQ pivots (Phase 09+).

### Milestone 5: DFRR Search Loop

- Full `dfrr_search()` loop using rank-based `BucketedFrontier`.
- Per-level: seed → expand → prune → select descent pivots.
- `best_true` distance tracking alongside best rank.
- Completeness pruning: buckets where `min_rank ≥ best_percentile` are marked complete.
- Deterministic stop condition: frontier empty OR all buckets complete OR budget exhausted.
- `DfrrLoopConfig` composing `FrontierConfig` + `PivotConfig` + search params.
- `DfrrSearchResult` includes results + expansion count for diagnostics.

## Phase 07 M2 — DFRR Observability Metrics

### `DfrrSearchMetrics`

Structured metrics collected during each DFRR search:

- `expansions` — total distance evaluations (neighbor visits)
- `pulls` — frontier pull operations from bucketed frontier
- `rank_pruned_count` — buckets pruned because `min_rank >= best_percentile`
- `peak_bucket_utilization` — highest ratio of active non-empty buckets
- `total_splits` — median-split operations on oversized buckets
- `levels_traversed` — graph levels traversed during multi-level descent

Metrics are populated on every search regardless of config flags. The
`DfrrSearchResult` carries both the legacy `expansions` field and the full
`metrics: DfrrSearchMetrics` struct for backwards compatibility.

### Kernel wiring

`DfrrKernel` in `dfrr_hnsw/src/kernel.rs` implements `VectorKernel` with
lazy-initialized state via `OnceLock<DfrrReadyState>`. On the first search
call, it either restores persisted state from a configured snapshot directory
or builds DFRR structures (graph, vectors, rank index) from the `VectorIndex`
data. Subsequent searches reuse cached state (lock-free reads).

The kernel is injected via trait object dispatch: `LocalVectorDb` holds
`Arc<dyn VectorKernel + Send + Sync>`, and the infra factory creates the
concrete kernel instance based on `vectorDb.vectorKernel` config.

When `set_snapshot_dir()` is called before the first search, `ensure_ready()`
uses the host collection's v2 snapshot directory as a kernel-private cache:

- `dfrr/manifest.json`
- `dfrr/graph.bin`
- `dfrr/vectors.bin`
- `dfrr/binary_vectors.bin`
- `dfrr/rank_index.json`
- `dfrr/node_to_id.json`
- `dfrr/dfrr_state.json`

The restore path validates checksum/shape metadata and confirms that cached
node count + dimension still match the active `VectorIndex`. Missing, stale, or
invalid cached state falls back to a rebuild, then persists the refreshed state
for later processes.

### Tracing spans and build events

- `kernel.dfrr.search` — per-query span with `dfrr.expansions`, `dfrr.pulls`,
  `dfrr.rank_pruned`, `dfrr.peak_bucket_util`, `dfrr.splits`, `dfrr.levels`
- `kernel.dfrr.build_state` — one-time initialization span with
  `active_records` and `dimension`
- `kernel.dfrr.build_graph` — graph-build span plus explicit
  `started` / `still running` / `completed` events with `elapsed_ms`
- `kernel.dfrr.reorder_graph` — reorder span plus explicit
  `started` / `still running` / `completed` events with `elapsed_ms`
- clustering build events — explicit `started` / `still running` /
  `completed` events with `elapsed_ms`, and clustering completion includes
  `cluster_count`
- `kernel.dfrr.build_rank_index` — rank-index build span plus explicit
  `started` / `still running` / `completed` events with `elapsed_ms`
- `vector.snapshot.read_v2_with_options` — snapshot load timing (`load_ms`)

## Phase 06 C1 — Profile-driven borrowing + typestate hotpath

`P06.C1` is now active for the DFRR search internals because profiling showed
materialization/bookkeeping overhead above the configured trigger threshold.

### Trigger gate

- `C1_MATERIALIZATION_TRIGGER_PCT = 3.0`
- `C1_ALLOCATION_TRIGGER_PCT = 1.0`
- `c1_borrowing_trigger_passed(materialization_pct, allocation_pct)` is the
  canonical check used by the crate.

### Internal changes (public API unchanged)

- `dfrr_search_with_strategy` is executed through a typestate pipeline:
  - `SearchPlanBuilder::new(...)`
  - `.resolve_query_cluster()`
  - `.with_beam_width()`
  - `.build()`
  - `.run_search()`
  - `.finalize()`
- Best-candidate tracking moved from sorted `Vec::insert`/linear scans to a
  bounded, deduplicated indexed structure (`BTreeSet + HashMap`) with stable
  distance/`NodeId` ordering.
- Frontier buckets moved from sorted `Vec` insertion to heap-backed buckets to
  avoid repeated O(n) shifts on hot push paths.
- Lending-style candidate iteration (GAT-based) is used internally for descent
  pivot materialization without changing kernel/public method signatures.

## Safety Boundary

Unsafe code is restricted to `crates/dfrr_hnsw/src/mmap.rs`.
The wrapper API exposes immutable bytes only and keeps mmap invariants local.

## Feature Gating

The crate is wired through `semantic-code-vector` behind the `experimental` feature.
No default runtime path changes are introduced in this milestone.

## Phase 04 milestone status

- `P04.M1` insert/build is now in progress with deterministic level assignment and typed graph-level errors.
- `P04.M2` baseline search now includes:
  - cosine-distance scoring over quantized row views
  - upper-level greedy descent
  - base-level beam search with a visited bitset
  - deterministic score ordering with `NodeId` tie-breaks
  - optional deleted bitmap filtering and typed error paths
- `P04.M3` memory-safety hardening adds checked graph-view accessors over snapshot payloads and explicit overflow/metadata errors.
- `P04.M4` coverage now adds:
  - shared fixture dataset module (`semantic-code-testkit::dfrr_fixtures`) for deterministic vectors/config.
  - deterministic seed helper and shared fixture constants.
  - integration coverage across determinism, snapshot roundtrip/search, degree invariants, memmap reload, vector mismatches, empty-search, and insert order stability.
  - unit coverage for config boundaries and `ef_search` validation.

## Build invariants (P04.M1)

- `FlatGraph::add_node` appends a sentinel-filled row to every level, so traversal and updates stay index-stable during incremental construction.
- Build inserts are deterministic for a fixed node sequence, fixed `ef_construction`, and fixed `DEFAULT_LEVEL_SEED`.
- Per-level descent/search only evaluates existing nodes by row-local adjacency and only at valid target levels.
- Neighbor selection is deterministic: distances are ordered by distance then `NodeId`.
- Symmetric edge maintenance trims both sides to `max_neighbors`, and all updates fail through `BuildError::` variants on overflow or layout mismatch.

## Baseline search constraints (P04.M2)

- Search uses query dimension validation plus non-finite/zero-norm checks before graph traversal.
- The base level explores candidates in bounded width `ef_search` with a visited bitset to avoid duplicate work.
- Greedy descent on upper levels is deterministic and uses the same score ordering as base expansion.
- Deleted nodes are skipped during frontier expansion and are excluded from final results.

## Memory safety constraints (P04.M3)

- `MmapGraph` in `crates/dfrr_hnsw/src/mmap.rs` centralizes read-only snapshot graph access.
- `neighbor`, `neighbor_row`, and row math all use explicit checked arithmetic and typed `GraphError` surfaces (`GraphOffsetOutOfBounds`, `InvalidLevel`, `InvalidNodeIndex`, `InvalidSlotIndex`, `LayoutArithmeticOverflow`, etc.).
- Snapshot payloads are only exposed after exact geometry validation against manifest values (`node_count × level_count × max_neighbors` and byte-count checks).
- Unsafe code is confined to the actual mmap creation in `map_file_readonly`; all callers see immutable bytes plus validated indexing APIs.

## Coverage constraints (P04.M4)

- Test fixtures for phase 04 now live in `semantic-code-testkit::dfrr_fixtures` and include:
  - `DFRR_FIXTURE_MAX_NEIGHBORS`, `DFRR_FIXTURE_EF_CONSTRUCTION`, `DFRR_FIXTURE_EF_SEARCH`, `DFRR_FIXTURE_MAX_LEVELS`
  - `DFRR_FIXTURE_VECTORS` and `fixture_vectors()`
  - deterministic seed label and hash-based seed helper for test naming stability.
- Snapshot search roundtrip checks compare vector-store and graph-search outcomes across write/read boundaries.
