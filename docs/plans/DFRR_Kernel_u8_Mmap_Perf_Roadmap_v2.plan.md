---
name: ""
overview: ""
todos: []
isProject: false
---

# DFRR Experimental Kernel + u8/Mmap Performance Roadmap (v2)

> **Changelog v1 → v2:**
>
> - Integrated rank-based frontier design (replaces raw-distance bucketing in Phase 05)
> - Added Lane Architecture for time-to-first-query optimization (Phase 05, Milestone 1)
> - Added Shadow PQ Instrumentation phase (Phase 08, post-v1 release)
> - Added IndexState hard cutover with completeness gate (Phase 05, Milestone 3)
> - Replaced two-tier merge with single-writer `IndexState` enum
> - PQ bounds integration and cone-based pruning gated to Phase 09+ (conditional on shadow PQ evidence)
> - Added decision gates between phases based on empirical data
> - Preserved all original phase structure through Phase 07; new phases append

---

## Context and goals

1. Keep `hnsw_rs` as the production default in `crates/vector/src/lib.rs` and `crates/adapters/src/vectordb_local.rs`.
2. Add u8 quantized snapshots + `memmap2` loading for faster startup and smaller disk footprint in the local path documented in `docs/local-index.md`.
3. Introduce an experimental DFRR/HNSW kernel with flat `Vec<u32>` adjacency and u8 vectors in `crates/dfrr_hnsw`, feature-gated and memory-safe.
4. Preserve deterministic behavior, typed errors, and minimal unsafe (isolated to mmap wrapper with documented invariants).
5. **(NEW)** Implement rank-based frontier as the default DFRR bucketing strategy for distribution-invariant pruning.
6. **(NEW)** Implement three-lane architecture for time-to-first-query optimization with background index build and shadow PQ measurement.
7. **(NEW)** Gate PQ/OPQ upper bound integration and cone-based pruning behind empirical decision gates informed by shadow PQ data.

---

## Target architecture

```
semantic-code-vector remains the stable surface; new experimental kernel hooks live
behind the existing `experimental` feature in crates/vector/Cargo.toml.

The experimental kernel stores graph adjacency in flat Vec<u32> and vectors as u8
with per-dimension scale/zero.

Snapshot v2 uses metadata + binary files, loaded via memmap2, with backward-compatible
V1 JSON import.
```

```
flowchart LR
  LocalVectorDb --> VectorKernel
  VectorKernel --> HnswKernel["HNSW (hnsw_rs)"]
  VectorKernel --> DfrrKernel["DFRR (experimental)"]
  DfrrKernel --> FlatGraph
  DfrrKernel --> QuantizedVectors
  DfrrKernel --> RankIndex["RankIndex (BTreeMap per-cluster)"]
  QuantizedVectors --> MmapVectors
  FlatGraph --> MmapGraph

  subgraph LaneArchitecture["Three-Lane Query Architecture"]
    Lane1["Lane 1: filter → prioritize → brute-force cosine (fast)"]
    Lane2["Lane 2: background HNSW build → try_promote"]
    Lane3["Lane 3: shadow PQ scoring (parasitic on Lane 1)"]
  end

  DfrrKernel --> LaneArchitecture
```

---

## Roadmap execution policy

1. Milestones are sequential; complete exit gates before starting the next milestone.
2. Each milestone includes at least one unit test and one integration test.
3. Exit gate for every milestone: `just pc-full` all green.
4. E2E test at the end of each phase.
5. Automation handles linting; no manual lint runs.
6. **(NEW)** Decision gates between phases require documented evidence (metrics, benchmarks, or data) before proceeding to conditional phases.

---

## Decision Gate Framework

```
┌─────────────────────────────────────────────────────────────┐
│ Phase 01-07: UNCONDITIONAL — build regardless               │
│ Phase 08:    UNCONDITIONAL — shadow PQ is free data          │
│ Phase 09:    CONDITIONAL on shadow PQ median UB ratio        │
│   IF ratio < 1.5  → full PQ bounds + cone pruning            │
│   IF ratio 1.5-2.5 → PQ bounds only, skip cone              │
│   IF ratio > 2.5  → skip PQ entirely, rank-based is primary │
│ Phase 10+:   CONDITIONAL on Phase 09 outcomes                │
└─────────────────────────────────────────────────────────────┘
```

---

## Phase 01 — Quantization + storage foundations (Exit gates: 60 TODOs)

### Milestone 1: `feat/p1m1-quantization-core` (Quantization primitives)

**Primary files:** `crates/vector/src/quantization.rs`, `crates/vector/src/lib.rs`, `docs/vector-quantization.md`

- P01.M1.01 Add `QuantizationParams` (scale/zero per dim)
- P01.M1.02 Implement `fit_min_max` for dataset bounds
- P01.M1.03 Implement `quantize_f32_to_u8` with clamp
- P01.M1.04 Implement `dequantize_u8_to_f32`
- P01.M1.05 Add `Quantizer` batch helper for slices
- P01.M1.06 Add `QuantizedSlice` wrapper for u8 view
- P01.M1.07 Add `QuantizationError` typed variants
- P01.M1.08 Preallocate output buffers with `with_capacity`
- P01.M1.09 Export quantization module from vector crate
- P01.M1.10 Document SQ8 assumptions and limits
- P01.M1.11 Add property test for roundtrip bounds
- P01.M1.12 Unit test: invalid params rejected
- P01.M1.13 Unit test: determinism with fixed data
- P01.M1.14 Integration test: quantize/dequantize dataset
- P01.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p1m2-mmap-wrapper` (Safe mmap wrapper)

**Primary files:** `Cargo.toml`, `crates/vector/Cargo.toml`, `crates/vector/src/mmap.rs`, `docs/mmap-safety.md`

- P01.M2.01 Add `memmap2` to workspace deps
- P01.M2.02 Add `memmap2` to vector crate deps
- P01.M2.03 Create `MmapBytes` wrapper with RAII
- P01.M2.04 Isolate unsafe map call with safety comment
- P01.M2.05 Validate file length before mapping
- P01.M2.06 Add `open_readonly` helper with typed errors
- P01.M2.07 Add `slice_at(offset,len)` safe accessor
- P01.M2.08 Add `MmapError` enum in vector crate
- P01.M2.09 Unit test: map temp file and read bytes
- P01.M2.10 Unit test: size mismatch returns error
- P01.M2.11 Integration test: map snapshot bytes fixture
- P01.M2.12 Add mmap safety invariants doc
- P01.M2.13 Update local index docs to mention mmap
- P01.M2.14 Allow unsafe only inside mmap module
- P01.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p1m3-snapshot-format-v2` (Format specification)

**Primary files:** `crates/vector/src/snapshot.rs`, `docs/vector-snapshot-format.md`, `docs/local-index.md`

- P01.M3.01 Add `snapshot.rs` module for v2
- P01.M3.02 Define `VectorSnapshotVersion` enum
- P01.M3.03 Define `VectorSnapshotMeta` (dim, count, params)
- P01.M3.04 Define v2 file layout constants
- P01.M3.05 Add magic header + version constants
- P01.M3.06 Implement metadata serde read/write
- P01.M3.07 Add version detection helper
- P01.M3.08 Add expected byte length helper
- P01.M3.09 Add `SnapshotError` typed variants
- P01.M3.10 Unit test: version detection
- P01.M3.11 Unit test: metadata roundtrip
- P01.M3.12 Integration test: meta read/write in temp dir
- P01.M3.13 Document v2 layout in snapshot doc
- P01.M3.14 Add metadata fixture for tests
- P01.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p1m4-u8-storage-prototype` (Binary read/write)

**Primary files:** `crates/vector/src/snapshot.rs`, `crates/vector/src/quantization.rs`, `crates/vector/src/mmap.rs`

- P01.M4.01 Implement `write_snapshot_v2` for u8 vectors
- P01.M4.02 Implement `read_snapshot_v2` with mmap
- P01.M4.03 Persist quantization params in meta
- P01.M4.04 Validate vector byte length vs count×dim
- P01.M4.05 Add CRC/hash for vector file
- P01.M4.06 Add V1 → V2 upgrade helper
- P01.M4.07 Add optional auto-upgrade flag
- P01.M4.08 Unit test: v2 write/read roundtrip
- P01.M4.09 Unit test: CRC/hash mismatch error
- P01.M4.10 Integration test: v1 snapshot upgrade to v2
- P01.M4.11 Integration test: mmap load length check
- P01.M4.12 Add fixture v2 snapshot bundle
- P01.M4.13 Update snapshot doc with upgrade behavior
- P01.M4.14 Add error mapping for corrupt files
- P01.M4.15 Exit gate: `just pc-full` all green

### Phase 01 E2E Test

**Location:** `tests/e2e/phase01_vector_snapshot.rs`

**Scenario:** Build a tiny index, write v2 snapshot, reload, and verify search ordering.

- P01.E2E.01 Implement end-to-end snapshot reload scenario

---

## Phase 02 — hnsw_rs path optimized (Exit gates: 60 TODOs)

### Milestone 1: `feat/p2m1-vectorindex-v2` (VectorIndex integration)

**Primary files:** `crates/vector/src/lib.rs`, `crates/vector/src/snapshot.rs`, `crates/vector/src/quantization.rs`

- P02.M1.01 Add `VectorIndex::snapshot_v2` entry point
- P02.M1.02 Add `VectorIndex::from_snapshot_v2` (dequantize)
- P02.M1.03 Add version selector for snapshot writing
- P02.M1.04 Preserve v1 snapshot behavior unchanged
- P02.M1.05 Ensure dimension validation for v2 load
- P02.M1.06 Preallocate records on load
- P02.M1.07 Propagate snapshot errors with context
- P02.M1.08 Unit test: v2 snapshot roundtrip search
- P02.M1.09 Unit test: v1 vs v2 parity on small set
- P02.M1.10 Unit test: empty index load
- P02.M1.11 Integration test: v2 snapshot reload from disk
- P02.M1.12 Integration test: v1 → v2 upgrade in vector crate
- P02.M1.13 Update vector kernel doc for v2 snapshots
- P02.M1.14 Add v2 fixture for vector tests
- P02.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p2m2-localdb-snapshot-v2` (Adapter integration)

**Primary files:** `crates/adapters/src/vectordb_local.rs`, `crates/config/src/schema.rs`, `docs/local-index.md`

- P02.M2.01 Add `VectorSnapshotFormat` to config schema
- P02.M2.02 Parse snapshot format from env/config
- P02.M2.03 Update local db to write v2 when configured
- P02.M2.04 Detect v2 files during load
- P02.M2.05 Use `spawn_blocking` for mmap load
- P02.M2.06 Add v1 → v2 migration on load
- P02.M2.07 Validate companion files existence
- P02.M2.08 Unit test: v2 path resolution
- P02.M2.09 Unit test: fallback to v1 snapshot
- P02.M2.10 Integration test: index→snapshot→reload with v2
- P02.M2.11 Integration test: upgrade v1 snapshot
- P02.M2.12 Update local index doc with v2 layout
- P02.M2.13 Add config fixture for v2
- P02.M2.14 Add error mapping for missing bin/meta
- P02.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p2m3-u8-search-investigation` (u8 search)

**Primary files:** `crates/vector/src/lib.rs`, `crates/vector/src/quantization.rs`, `docs/vector-quantization.md`

- P02.M3.01 Review `hnsw_rs` distance trait for u8 support as default
- P02.M3.02 Prototype u8 cosine distance implementation
- P02.M3.03 Add feature flag `experimental-u8-search` (default to true)
- P02.M3.04 Add fallback to f32 search when disabled
- P02.M3.05 Add safe u8→f32 decode helper if needed
- P02.M3.06 Unit test: u8 distance correctness on small vectors
- P02.M3.07 Unit test: fallback path uses f32
- P02.M3.08 Integration test: u8 search matches f32 top-k (≥98% overlap | minimal loss)
- P02.M3.09 Add benchmark stub comparing u8 vs f32
- P02.M3.10 Document u8 search limitations
- P02.M3.11 Gate u8 search under experimental feature
- P02.M3.12 Add config flag for u8 search
- P02.M3.13 Add warning log when u8 search enabled
- P02.M3.14 Integration test: config flag toggles path
- P02.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p2m4-snapshot-metrics` (Stats and limits)

**Primary files:** `crates/vector/src/lib.rs`, `crates/adapters/src/vectordb_local.rs`, `crates/config/src/schema.rs`

- P02.M4.01 Add `SnapshotStats` struct in vector crate
- P02.M4.02 Compute bytes/dim/count/version stats
- P02.M4.03 Expose `VectorIndex::snapshot_stats`
- P02.M4.04 Add size limit config for snapshots
- P02.M4.05 Enforce size limit on write
- P02.M4.06 Unit test: stats calculation
- P02.M4.07 Unit test: size limit error
- P02.M4.08 Integration test: stats from v2 snapshot
- P02.M4.09 Integration test: size limit enforcement
- P02.M4.10 Add adapter logging of snapshot stats
- P02.M4.11 Add docs for snapshot stats and limits
- P02.M4.12 Add fixture for large snapshot stats
- P02.M4.13 Add error mapping for oversize snapshots
- P02.M4.14 Add deterministic ordering in stats metadata
- P02.M4.15 Exit gate: `just pc-full` all green

### Phase 02 E2E Test

**Location:** `tests/e2e/phase02_localdb_snapshot_v2.rs`

**Scenario:** Local DB index → snapshot v2 → restart → search, validating upgrade from v1.

- P02.E2E.01 Implement local DB v2 snapshot E2E

---

## Phase 03 — Experimental dfrr_hnsw crate scaffolding (Exit gates: 60 TODOs)

### Milestone 1: `feat/p3m1-dfrr-crate-skeleton` (New crate)

**Primary files:** `crates/dfrr_hnsw/Cargo.toml`, `crates/dfrr_hnsw/src/lib.rs`, `Cargo.toml`

- P03.M1.01 Add `crates/dfrr_hnsw` to workspace members
- P03.M1.02 Create crate manifest with deps (serde, memmap2)
- P03.M1.03 Add module skeletons in `src/`
- P03.M1.04 Add public exports in `lib.rs`
- P03.M1.05 Define `NodeId` newtype (`u32`) with bounds checks
- P03.M1.06 Define `DfrrConfig` defaults (M, ef, levels)
- P03.M1.07 Define error enums for graph/snapshot
- P03.M1.08 Wire experimental feature in vector crate
- P03.M1.09 Add crate docs noting experimental status
- P03.M1.10 Allow unsafe only in mmap module
- P03.M1.11 Unit test: `NodeId` bounds/overflow
- P03.M1.12 Unit test: config defaults valid
- P03.M1.13 Integration test: crate builds with feature
- P03.M1.14 Add DFRR doc stub
- P03.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p3m2-flat-graph` (Flat adjacency)

**Primary files:** `crates/dfrr_hnsw/src/graph.rs`, `crates/dfrr_hnsw/src/types.rs`, `crates/dfrr_hnsw/src/lib.rs`

- P03.M2.01 Implement `LevelGraph` with flat `Vec<u32>` storage
- P03.M2.02 Implement `FlatGraph` with levels + enterpoint
- P03.M2.03 Add sentinel constant for empty neighbor
- P03.M2.04 Add safe neighbor slice accessor
- P03.M2.05 Add `set_neighbor` with bounds checks
- P03.M2.06 Add degree computation ignoring sentinel
- P03.M2.07 Add `add_node` to extend graph storage
- P03.M2.08 Add validation for u32 → usize conversions
- P03.M2.09 Unit test: neighbor indexing correctness
- P03.M2.10 Unit test: sentinel handling
- P03.M2.11 Unit test: level size invariants
- P03.M2.12 Integration test: add nodes and retrieve neighbors
- P03.M2.13 Add graph error variants
- P03.M2.14 Document cache-locality rationale
- P03.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p3m3-quantized-vectors` (Vector storage)

**Primary files:** `crates/dfrr_hnsw/src/vectors.rs`, `crates/vector/src/quantization.rs`, `docs/dfrr-hnsw.md`

- P03.M3.01 Implement `QuantizedVectors` storage (u8 + params)
- P03.M3.02 Add `from_f32` builder using quantizer
- P03.M3.03 Add `vector_slice(node)` accessor
- P03.M3.04 Add `dequantize_into` helper for scoring
- P03.M3.05 Define `VectorStore` trait (u8/f32)
- P03.M3.06 Add `VectorStoreError` variants
- P03.M3.07 Unit test: quantize/dequantize parity
- P03.M3.08 Unit test: vector length mismatch errors
- P03.M3.09 Unit test: capacity growth behavior
- P03.M3.10 Integration test: build store from dataset
- P03.M3.11 Add doc comments for safety and alignment
- P03.M3.12 Add optional memmap-backed constructor stub
- P03.M3.13 Add metadata struct for serialization
- P03.M3.14 Update DFRR doc with vector storage section
- P03.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p3m4-dfrr-snapshots` (DFRR snapshot IO)

**Primary files:** `crates/dfrr_hnsw/src/snapshot.rs`, `crates/dfrr_hnsw/src/mmap.rs`, `docs/dfrr-hnsw.md`

- P03.M4.01 Define snapshot manifest (version, dim, count, M)
- P03.M4.02 Define file layout: `graph.bin`, `vectors.bin`, `manifest.json`
- P03.M4.03 Implement snapshot writer for manifest + binaries
- P03.M4.04 Implement snapshot reader with memmap
- P03.M4.05 Validate file sizes vs manifest
- P03.M4.06 Handle endianness explicitly for u32
- P03.M4.07 Add CRC/hash for graph file
- P03.M4.08 Add `SnapshotError` variants
- P03.M4.09 Unit test: manifest roundtrip
- P03.M4.10 Unit test: size validation errors
- P03.M4.11 Integration test: snapshot roundtrip small graph
- P03.M4.12 Integration test: corrupted file error
- P03.M4.13 Add snapshot format section to DFRR doc
- P03.M4.14 Add fixtures for dfrr snapshot tests
- P03.M4.15 Exit gate: `just pc-full` all green

### Phase 03 E2E Test

**Location:** `tests/e2e/phase03_dfrr_snapshot.rs`

**Scenario:** Build dfrr graph, write snapshot, reload, and validate metadata.

- P03.E2E.01 Implement dfrr snapshot E2E

---

## Phase 04 — HNSW build + baseline search (Exit gates: 60 TODOs)

### Milestone 1: `feat/p4m1-hnsw-build` (Insert/build)

**Primary files:** `crates/dfrr_hnsw/src/build.rs`, `crates/dfrr_hnsw/src/graph.rs`, `crates/dfrr_hnsw/src/types.rs`

- P04.M1.01 Implement node level assignment with fixed seed
- P04.M1.02 Implement greedy descent from entrypoint
- P04.M1.03 Implement `ef_construction` search per level
- P04.M1.04 Implement neighbor selection heuristic (keep best M)
- P04.M1.05 Add symmetric edge updates
- P04.M1.06 Enforce degree ≤ M by trimming farthest
- P04.M1.07 Add deterministic tie-break rules
- P04.M1.08 Unit test: degree bounds respected
- P04.M1.09 Unit test: symmetric edges enforced
- P04.M1.10 Unit test: deterministic insertion order
- P04.M1.11 Integration test: build graph on fixture vectors
- P04.M1.12 Integration test: snapshot after build
- P04.M1.13 Add docs for build invariants
- P04.M1.14 Add error handling for capacity overflow
- P04.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p4m2-baseline-search` (Search correctness)

**Primary files:** `crates/dfrr_hnsw/src/search.rs`, `crates/dfrr_hnsw/src/vectors.rs`, `crates/dfrr_hnsw/src/types.rs`

- P04.M2.01 Implement cosine distance using quantized vectors
- P04.M2.02 Implement greedy search for upper levels
- P04.M2.03 Implement base-level beam search with `ef_search`
- P04.M2.04 Add visited bitset for search
- P04.M2.05 Add stable ordering and tie-breaks
- P04.M2.06 Add guard for deleted nodes
- P04.M2.07 Unit test: nearest neighbor on tiny dataset
- P04.M2.08 Unit test: deterministic ordering
- P04.M2.09 Unit test: empty index returns empty
- P04.M2.10 Integration test: compare results to `hnsw_rs`
- P04.M2.11 Integration test: search after snapshot reload
- P04.M2.12 Add docs for baseline search behavior
- P04.M2.13 Add search config struct
- P04.M2.14 Add error mapping for dimension mismatch
- P04.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p4m3-memory-safety` (Safety hardening)

**Primary files:** `crates/dfrr_hnsw/src/mmap.rs`, `crates/dfrr_hnsw/src/graph.rs`, `crates/dfrr_hnsw/src/search.rs`

- P04.M3.01 Add `MmapGraph` wrapper for safe access
- P04.M3.02 Avoid unchecked indexing in graph/vectors
- P04.M3.03 Add debug assertions for offsets
- P04.M3.04 Guard u32→usize conversion overflow
- P04.M3.05 Add `max_nodes` capacity checks
- P04.M3.06 Unit test: overflow handling
- P04.M3.07 Unit test: invalid node access error
- P04.M3.08 Integration test: mismatched file size fails
- P04.M3.09 Document unsafe invariants in mmap wrapper
- P04.M3.10 Add property test for neighbor slice length
- P04.M3.11 Integration test: large M param
- P04.M3.12 Integration test: `max_elements` boundary
- P04.M3.13 Update DFRR docs with safety notes
- P04.M3.14 Add error codes for safety violations
- P04.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p4m4-dfrr-integration-tests` (Coverage)

**Primary files:** `crates/dfrr_hnsw/tests`, `crates/testkit/src`, `docs/dfrr-hnsw.md`

- P04.M4.01 Add fixture dataset generator for dfrr tests
- P04.M4.02 Integration test: build + search determinism
- P04.M4.03 Integration test: snapshot roundtrip + search
- P04.M4.04 Integration test: degree invariants hold
- P04.M4.05 Integration test: memmap reload works
- P04.M4.06 Unit test: config bounds (M, ef, layers)
- P04.M4.07 Unit test: `NodeId` limit
- P04.M4.08 Unit test: `ef_search` boundaries
- P04.M4.09 Add doc for test fixtures
- P04.M4.10 Add helper for deterministic seeds
- P04.M4.11 Integration test: feature gating works
- P04.M4.12 Integration test: vector length mismatch error
- P04.M4.13 Integration test: empty graph search
- P04.M4.14 Integration test: insert order stability
- P04.M4.15 Exit gate: `just pc-full` all green

### Phase 04 E2E Test

**Location:** `tests/e2e/phase04_dfrr_search.rs`

**Scenario:** Build dfrr index, run search, validate ordering and determinism.

- P04.E2E.01 Implement dfrr search E2E

---

## Phase 05 — DFRR search loop with rank-based frontier (Exit gates: 75 TODOs)

> **v2 CHANGE:** This phase replaces raw-distance bucketing with rank-based frontier design.
> Buckets are now percentile-rank bands, not raw cosine distance bins.
> Added Lane Architecture (Milestones 1-2 restructured), IndexState hard cutover (Milestone 3 new).
> Original Phase 05 Milestones 1-4 content preserved and redistributed.

### Milestone 1: `feat/p5m1-rank-index` (Per-cluster rank computation)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/rank.rs`, `crates/dfrr_hnsw/src/dfrr/mod.rs`, `docs/dfrr-hnsw.md`

> **Design rationale:** Rank-based normalization is distribution-invariant. Unlike raw distances
> (which concentrate in high-dimensional spaces) or CDF transforms (which amplify noise in the
> dense middle band), ranks are robust to monotonic transforms and don't require an external
> reference distribution. When the codebase evolves and distance distributions shift, ranks
> shift automatically. No anchor CDF needed.
>
> Implementation: `BTreeMap<OrderedFloat<f32>, NodeId>` per cluster at index time.
> At query time, raw distances are converted to percentile ranks within the candidate's cluster
> before frontier insertion.

- P05.M1.01 Define `ClusterId` newtype (u32) with bounds
- P05.M1.02 Define `RankIndex` struct holding `BTreeMap<OrderedFloat<f32>, NodeId>` per cluster
- P05.M1.03 Implement `RankIndex::build(vectors, cluster_assignments)` at index time
- P05.M1.04 Implement `RankIndex::percentile_rank(cluster_id, raw_distance) -> f32` (0.0..1.0)
- P05.M1.05 Add `RankIndexError` typed variants (unknown cluster, empty cluster)
- P05.M1.06 Handle degenerate case: single-node clusters return rank 0.0
- P05.M1.07 Implement `RankIndex::cluster_count()` and `RankIndex::nodes_in_cluster(id)`
- P05.M1.08 Add serialization support for snapshot persistence
- P05.M1.09 Unit test: rank ordering matches distance ordering within cluster
- P05.M1.10 Unit test: percentile values in [0.0, 1.0]
- P05.M1.11 Unit test: cross-cluster ranks are comparable (same percentile = same "goodness")
- P05.M1.12 Integration test: build rank index from fixture dataset
- P05.M1.13 Integration test: rank index survives snapshot roundtrip
- P05.M1.14 Add docs: why ranks over raw distances, concentration of measure explanation
- P05.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p5m2-bucketed-frontier-ranked` (Rank-based bucketed frontier)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/frontier.rs`, `crates/dfrr_hnsw/src/dfrr/mod.rs`

> **v2 CHANGE:** Buckets are now percentile-rank bands (e.g., 0-10th percentile, 10-20th, etc.)
> rather than raw distance bins. `push` converts raw distance to rank via `RankIndex` before
> bucket assignment. Completeness means "we've exhausted all candidates in the top Pth percentile
> of this region."

- P05.M2.01 Implement `BucketedFrontier` with N rank-percentile buckets
- P05.M2.02 Implement `push(node, raw_distance, cluster_id, rank_index)` — converts to rank, assigns bucket
- P05.M2.03 Implement `pull_small(k)` from lowest-rank bucket (best candidates first)
- P05.M2.04 Implement `too_big` threshold per bucket
- P05.M2.05 Implement `median_split` for oversized buckets (split by rank midpoint)
- P05.M2.06 Add `len`, `is_empty`, `bucket_sizes` accessors
- P05.M2.07 Implement `completeness` check: bucket marked complete when all nodes in that rank band exhausted
- P05.M2.08 Add `FrontierConfig` struct (bucket_count, pull_size, split_threshold)
- P05.M2.09 Unit test: bucket ordering respects rank (not raw distance)
- P05.M2.10 Unit test: pull_small respects size
- P05.M2.11 Unit test: median_split reduces bucket size
- P05.M2.12 Unit test: cross-cluster candidates sorted correctly by rank
- P05.M2.13 Integration test: frontier operations on multi-cluster sample data
- P05.M2.14 Add docs for rank-based bucket design
- P05.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p5m3-index-state-cutover` (Lane Architecture — IndexState)

**Primary files:** `crates/dfrr_hnsw/src/index_state.rs`, `crates/dfrr_hnsw/src/lib.rs`, `docs/dfrr-hnsw.md`

> **v2 NEW MILESTONE:** Implements the three-lane query architecture with hard cutover
> (no two-tier merge). Lane 1 serves user queries via brute-force cosine on filtered
> candidate set. Lane 2 builds HNSW in background. Lane 3 shadows PQ scoring parasitically.
> Cutover happens via `try_promote` when completeness + recall@k validation passes.
>
> **Design decision:** Hard cutover over two-tier merge because score inconsistency across
> tiers (exact cosine vs approximate HNSW cosine) poisons agent-facing ranking stability.
> Agents build plans based on relative rankings — inconsistent orderings between calls
> produce incoherent hypothesis chains downstream.

```rust
// Target type signatures:
pub enum IndexState {
    Staging {
        flat_index: FlatCosineIndex,
        completeness: f32,          // 0.0..1.0
        hnsw_builder: JoinHandle<HnswIndex>,
        shadow_pq: Option<ShadowPQCollector>,  // Lane 3
    },
    Ready {
        hnsw: HnswIndex,
        shadow_pq_stats: Option<PQTightnessReport>, // accumulated from staging
    },
}
```

- P05.M3.01 Define `IndexState` enum with `Staging` and `Ready` variants
- P05.M3.02 Implement `FlatCosineIndex` for Lane 1 brute-force queries
- P05.M3.03 Implement `IndexState::query(q, k)` dispatching to active variant
- P05.M3.04 Implement background HNSW build via `tokio::spawn_blocking` (Lane 2)
- P05.M3.05 Implement `try_promote(threshold)` — check completeness ≥ threshold AND recall@k validation
- P05.M3.06 Add recall@k validation: sample recent queries, compare HNSW results to flat index ground truth
- P05.M3.07 Add `completeness` tracking: `indexed_count / total_count`
- P05.M3.08 Add `IndexStateError` variants (promote_failed, build_error, query_during_transition)
- P05.M3.09 Unit test: staging queries use flat index
- P05.M3.10 Unit test: ready queries use HNSW
- P05.M3.11 Unit test: promote fails when completeness below threshold
- P05.M3.12 Unit test: promote fails when recall@k below threshold
- P05.M3.13 Integration test: full lifecycle staging → promote → ready
- P05.M3.14 Integration test: concurrent queries during background build
- P05.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p5m4-pivot-selection` (Pivots)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/pivots.rs`, `crates/dfrr_hnsw/src/dfrr/search.rs`, `docs/dfrr-hnsw.md`

- P05.M4.01 Implement pivot selection from entrypoints
- P05.M4.02 Add deterministic pivot ordering
- P05.M4.03 Add config for pivot count
- P05.M4.04 Implement `select_descent_pivots`
- P05.M4.05 Add `seed_frontier` helper (uses rank-based push)
- P05.M4.06 Unit test: pivot selection stable
- P05.M4.07 Unit test: pivot count bounds
- P05.M4.08 Integration test: pivots influence descent
- P05.M4.09 Add docs for pivot strategy
- P05.M4.10 Add pivot selection for base level
- P05.M4.11 Add `PivotError` for invalid params
- P05.M4.12 Unit test: empty pivot set
- P05.M4.13 Add stub for landmarks/pq pivots (Phase 09+ hook)
- P05.M4.14 Update DFRR docs with pivot rules
- P05.M4.15 Exit gate: `just pc-full` all green

### Milestone 5: `feat/p5m5-dfrr-loop-ranked` (Core DFRR loop with rank-based frontier)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/search.rs`, `crates/dfrr_hnsw/src/search.rs`, `docs/dfrr-hnsw.md`

- P05.M5.01 Implement DFRR loop using rank-based `BucketedFrontier`
- P05.M5.02 Track `best_true` distance alongside best rank
- P05.M5.03 Integrate visited bitset updates
- P05.M5.04 Add completeness pruning: bucket marked complete when min_rank ≥ current best percentile
- P05.M5.05 Implement level descent with pivot updates
- P05.M5.06 Implement base-level bounded refine
- P05.M5.07 Add deterministic stop condition
- P05.M5.08 Unit test: DFRR matches baseline recall on tiny set
- P05.M5.09 Unit test: deterministic ordering across runs
- P05.M5.10 Integration test: DFRR recall within tolerance vs vanilla HNSW
- P05.M5.11 Integration test: DFRR works after snapshot reload
- P05.M5.12 Integration test: rank-based pruning reduces expansions vs raw-distance baseline
- P05.M5.13 Add `DfrrSearchConfig` struct
- P05.M5.14 Add docs for DFRR loop with rank-based design
- P05.M5.15 Exit gate: `just pc-full` all green

### Phase 05 E2E Test

**Location:** `tests/e2e/phase05_dfrr_vs_hnsw.rs`

**Scenario:** Compare DFRR (rank-based) vs baseline HNSW recall and ordering on a fixed fixture. Validate that rank-based pruning reduces `expansions/query` without recall degradation.

- P05.E2E.01 Implement DFRR vs HNSW E2E with rank-based frontier

---

## Phase 06 — Integration and feature gating (Exit gates: 60 TODOs)

### Milestone 1: `feat/p6m1-kernel-trait` (Kernel abstraction)

**Primary files:** `crates/vector/src/lib.rs`, `crates/ports/src/lib.rs`, `docs/vector-kernel.md`

- P06.M1.01 Define `VectorKernel` trait in vector crate
- P06.M1.02 Implement `HnswKernel` adapter over `hnsw_rs`
- P06.M1.03 Implement `DfrrKernel` adapter (feature gated)
- P06.M1.04 Add `VectorKernelKind` enum in config/domain
- P06.M1.05 Add kernel selection factory
- P06.M1.06 Default selection to `hnsw_rs`
- P06.M1.07 Unit test: default kernel selection
- P06.M1.08 Unit test: experimental kernel gated by feature
- P06.M1.09 Integration test: HNSW kernel still works
- P06.M1.10 Integration test: DFRR kernel compiles with feature
- P06.M1.11 Update vector kernel doc with new trait
- P06.M1.12 Add docs for kernel selection
- P06.M1.13 Add error codes for unsupported kernel
- P06.M1.14 Unit test: invalid kernel config error
- P06.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p6m2-localdb-kernel-selection` (Adapter switch)

**Primary files:** `crates/adapters/src/vectordb_local.rs`, `crates/config/src/schema.rs`, `docs/local-index.md`

- P06.M2.01 Add `vectorKernel` field to config schema
- P06.M2.02 Parse `vectorKernel` from env/config
- P06.M2.03 Update `LocalCollection` to use kernel factory
- P06.M2.04 Keep default kernel `hnsw_rs`
- P06.M2.05 Select snapshot format per kernel
- P06.M2.06 Unit test: config parsing for kernel
- P06.M2.07 Unit test: fallback to default kernel
- P06.M2.08 Integration test: local db uses `hnsw_rs`
- P06.M2.09 Integration test: local db uses dfrr when enabled
- P06.M2.10 Update local index doc with kernel flag
- P06.M2.11 Update config schema doc
- P06.M2.12 Add telemetry hook for kernel selection
- P06.M2.13 Add config fixtures for kernel options
- P06.M2.14 Add error for unsupported kernel value
- P06.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p6m3-snapshot-interoperability` (Kernel-aware snapshots)

**Primary files:** `crates/vector/src/snapshot.rs`, `crates/dfrr_hnsw/src/snapshot.rs`, `docs/vector-snapshot-format.md`

- P06.M3.01 Add kernel type to snapshot metadata
- P06.M3.02 Detect snapshot kernel type on load
- P06.M3.03 Prevent mixing kernels without reindex
- P06.M3.04 Add migration path when kernel changes
- P06.M3.05 Add config flag to force reindex
- P06.M3.06 Unit test: kernel mismatch error
- P06.M3.07 Unit test: migration triggers reindex flag
- P06.M3.08 Integration test: kernel swap requires reindex
- P06.M3.09 Integration test: v1 snapshot still loads
- P06.M3.10 Update snapshot format doc with kernel field
- P06.M3.11 Add error codes for mismatch
- P06.M3.12 Integration test: fallback to reindex path
- P06.M3.13 Add doc section for kernel migration
- P06.M3.14 Update local index doc with migration note
- P06.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p6m4-cli-experimental-toggle` (CLI surface)

**Primary files:** `bins/cli/src/main.rs`, `bins/cli/src/commands`, `docs/cli-usage.md`

- P06.M4.01 Add CLI `--vector-kernel` flag for index/search
- P06.M4.02 Wire CLI flag to config override
- P06.M4.03 Validate kernel allowlist in CLI
- P06.M4.04 Include kernel in JSON output metadata
- P06.M4.05 Unit test: CLI arg parsing for kernel
- P06.M4.06 Unit test: invalid kernel error
- P06.M4.07 Integration test: CLI uses default kernel
- P06.M4.08 Integration test: CLI uses dfrr when feature on
- P06.M4.09 Add docs for experimental kernel usage
- P06.M4.10 Add warning message for experimental kernel
- P06.M4.11 Add CLI self-check to report kernel
- P06.M4.12 Add config fixture for CLI tests
- P06.M4.13 Integration test: kernel override in CLI
- P06.M4.14 Update CLI usage doc with kernel flag
- P06.M4.15 Exit gate: `just pc-full` all green

### Phase 06 E2E Test

**Location:** `tests/e2e/phase06_cli_kernel.rs`

**Scenario:** CLI index/search using default kernel and experimental kernel behind feature.

- P06.E2E.01 Implement CLI kernel E2E

---

## Phase 07 — Performance validation + docs (Exit gates: 60 TODOs)

### Milestone 1: `feat/p7m1-benchmarks` (Perf harness)

**Primary files:** `crates/vector/benches`, `crates/dfrr_hnsw/benches`, `Cargo.toml`

- P07.M1.01 Add benchmark dependency (criterion)
- P07.M1.02 Add `hnsw_rs` search benchmark
- P07.M1.03 Add dfrr search benchmark
- P07.M1.04 Add snapshot load benchmark (v1 vs v2)
- P07.M1.05 Add dataset generator for benches
- P07.M1.06 Seed RNG for deterministic benches
- P07.M1.07 Unit test: dataset generator determinism
- P07.M1.08 Integration test: bench fixtures build
- P07.M1.09 Document how to run benches
- P07.M1.10 Add baseline perf expectations doc note
- P07.M1.11 Add `just bench` target
- P07.M1.12 Add guard to skip benches in CI
- P07.M1.13 Add benchmark config struct
- P07.M1.14 Integration test: config parse for benches
- P07.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p7m2-observability-metrics` (DFRR stats)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/search.rs`, `crates/vector/src/lib.rs`, `docs/dfrr-hnsw.md`

- P07.M2.01 Add DFRR metrics struct (expansions, pulls, **rank_pruned_count**, **bucket_utilization**)
- P07.M2.02 Increment metrics in DFRR loop
- P07.M2.03 Expose metrics in kernel result
- P07.M2.04 Add snapshot load timing stats
- P07.M2.05 Unit test: metrics aggregation
- P07.M2.06 Unit test: zero metrics for empty search
- P07.M2.07 Integration test: metrics included in results
- P07.M2.08 Integration test: metrics stable under ordering
- P07.M2.09 Add docs for metrics fields
- P07.M2.10 Add adapter telemetry mapping
- P07.M2.11 Add config flag to enable metrics output
- P07.M2.12 Unit test: metrics flag parsing
- P07.M2.13 Integration test: metrics toggle works
- P07.M2.14 Update local index doc with metrics
- P07.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p7m3-e2e-suite` (End-to-end coverage)

**Primary files:** `tests/e2e`, `crates/testkit/src`, `docs/dfrr-hnsw.md`

- P07.M3.01 Add E2E: `hnsw_rs` path with v2 snapshots
- P07.M3.02 Add E2E: dfrr kernel search path
- P07.M3.03 Add E2E: kernel swap + reindex
- P07.M3.04 Add E2E: CLI kernel flag
- P07.M3.05 Add test fixtures for E2E
- P07.M3.06 Add helper to run index/search in tests
- P07.M3.07 Unit test: fixture loader
- P07.M3.08 Integration test: fixture loader + index
- P07.M3.09 Add docs for E2E scenarios
- P07.M3.10 Add E2E: snapshot upgrade path
- P07.M3.11 Add E2E: memmap reload on restart
- P07.M3.12 Add E2E: deterministic ordering check
- P07.M3.13 Integration test: v1 snapshot compatibility
- P07.M3.14 Add E2E run instructions
- P07.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p7m4-docs-release` (Docs + release notes)

**Primary files:** `docs/dfrr-hnsw.md`, `docs/vector-kernel.md`, `docs/local-index.md`

- P07.M4.01 Update DFRR doc with final architecture
- P07.M4.02 Update vector kernel doc with kernel selection
- P07.M4.03 Update local index doc with snapshot v2 + kernel
- P07.M4.04 Add experimental migration guide doc
- P07.M4.05 Add README note for experimental feature flag
- P07.M4.06 Add changelog entry for snapshot v2
- P07.M4.07 Add config examples in docs
- P07.M4.08 Add troubleshooting section for mmap errors
- P07.M4.09 Unit test: config example parses
- P07.M4.10 Integration test: CLI help shows kernel flag
- P07.M4.11 Add perf expectations section in docs
- P07.M4.12 Add release checklist for experimental kernel
- P07.M4.13 Add E2E summary section in docs
- P07.M4.14 Add doc links to benchmarks
- P07.M4.15 Exit gate: `just pc-full` all green

### Phase 07 E2E Test

**Location:** `tests/e2e/phase07_perf_smoke.rs`

**Scenario:** Run perf smoke suite and validate metrics emission.

- P07.E2E.01 Implement perf smoke E2E

---

## ═══ VERSION BUMP: v0.2.0 ═══

> **Release gate:** Phases 01-07 complete. All E2E tests green. Benchmark baselines recorded.
> Version bumped from 0.1.x → 0.2.0. Tag and publish before proceeding to conditional phases.

---

## Phase 08 — Shadow PQ instrumentation (UNCONDITIONAL, Exit gates: 45 TODOs)

> **v2 NEW PHASE.** This phase adds parasitic PQ measurement on Lane 1's exact-distance
> computations. Zero user-facing latency impact. The output is a `PQTightnessReport`
> that informs the Phase 09 decision gate.
>
> **Why unconditional:** Shadow PQ collects free data. Every Lane 1 query that computes
> exact cosine also logs what PQ *would* have scored. By the time HNSW takes over
> (Lane 2 `try_promote`), you have real UB tightness distributions for your actual
> embedding model on your actual codebase.

### Milestone 1: `feat/p8m1-pq-codebook-core` (PQ codebook training)

**Primary files:** `crates/dfrr_hnsw/src/pq/codebook.rs`, `crates/dfrr_hnsw/src/pq/mod.rs`

> **PQ Codebook primer:** Product Quantization splits each N-dimensional vector into M
> sub-vectors. For each sub-vector, k-means clusters the training data into 256 centroids.
> Those 256 centroids per sub-vector are the "codebook." Any vector is then approximated
> by M bytes (one centroid ID per sub-vector). Distance estimation becomes table lookups
> instead of N multiplies. The "upper bound" comes from triangle inequality: PQ-approximated
> distance is within bounded error of true distance, enabling pruning without exact computation.

- P08.M1.01 Define `PQCodebook` struct (sub_dim, n_centroids, codebook_data)
- P08.M1.02 Implement `PQCodebook::train(vectors, n_sub, n_centroids)` via k-means per sub-vector
- P08.M1.03 Implement `PQCodebook::encode(vector) -> Vec<u8>` (one centroid ID per sub-vector)
- P08.M1.04 Implement `PQCodebook::asymmetric_distance(query_f32, encoded_u8) -> f32`
- P08.M1.05 Add `PQError` typed variants (dimension mismatch, insufficient training data)
- P08.M1.06 Add serialization for codebook persistence alongside snapshots
- P08.M1.07 Unit test: encode/decode roundtrip within error bounds
- P08.M1.08 Unit test: asymmetric distance approximates true cosine
- P08.M1.09 Integration test: train codebook on fixture dataset
- P08.M1.10 Add docs: PQ codebook design, sub-vector splitting, error characteristics
- P08.M1.11 Unit test: codebook training deterministic with fixed seed
- P08.M1.12 Add config: `PQConfig { n_sub, n_centroids, min_training_vectors }`
- P08.M1.13 Unit test: insufficient training data returns error
- P08.M1.14 Integration test: codebook persists in snapshot
- P08.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p8m2-shadow-pq-collector` (Lane 3 instrumentation)

**Primary files:** `crates/dfrr_hnsw/src/pq/shadow.rs`, `crates/dfrr_hnsw/src/index_state.rs`

> **Mechanism:** For every (query, candidate) pair that Lane 1 computes exact cosine for,
> Lane 3 also computes `PQCodebook::asymmetric_distance`. The ratio
> `(pq_distance - true_distance) / true_distance` is logged. This accumulates into
> a `PQTightnessReport` with per-cluster and cross-cluster statistics.

- P08.M2.01 Define `ShadowPQCollector` struct with thread-safe accumulator
- P08.M2.02 Implement `ShadowPQCollector::record(query, candidate, true_dist, pq_dist, cluster_id)`
- P08.M2.03 Implement `ShadowPQCollector::report() -> PQTightnessReport`
- P08.M2.04 Define `PQTightnessReport` struct: median/p95/p99 UB ratio, per-cluster breakdown, cross-cluster stats
- P08.M2.05 Add intra-cluster vs cross-cluster classification in report
- P08.M2.06 Wire `ShadowPQCollector` into `IndexState::Staging` Lane 1 query path
- P08.M2.07 Ensure zero allocation on hot path (pre-allocated ring buffer or bounded channel)
- P08.M2.08 Add config: `shadow_pq_sample_rate` (1.0 = every pair, 0.1 = 10% sample)
- P08.M2.09 Unit test: collector accumulates correctly
- P08.M2.10 Unit test: report statistics match manual calculation
- P08.M2.11 Integration test: shadow PQ runs during staging queries
- P08.M2.12 Integration test: report persists after `try_promote` transition
- P08.M2.13 Add docs: shadow PQ design, zero-overhead claim, sampling strategy
- P08.M2.14 Unit test: sample rate respects config
- P08.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p8m3-tightness-dashboard` (Decision gate data)

**Primary files:** `crates/dfrr_hnsw/src/pq/report.rs`, `docs/dfrr-hnsw.md`, `docs/pq-decision-gate.md`

- P08.M3.01 Implement `PQTightnessReport::decision() -> PQDecision` enum (Integrate/Partial/Skip)
- P08.M3.02 Define thresholds: median_ratio < 1.5 → Integrate, 1.5-2.5 → Partial, > 2.5 → Skip
- P08.M3.03 Add CLI command `dfrr pq-report` to print accumulated shadow PQ stats
- P08.M3.04 Add JSON export for report
- P08.M3.05 Add `embedding_model` field to report (tracks which model produced the data)
- P08.M3.06 Unit test: decision thresholds correct
- P08.M3.07 Unit test: report JSON roundtrip
- P08.M3.08 Integration test: CLI prints report after staging queries
- P08.M3.09 Add doc: `pq-decision-gate.md` explaining the empirical decision framework
- P08.M3.10 Add doc section: interpreting tightness report
- P08.M3.11 Unit test: report with zero samples returns `Insufficient` decision
- P08.M3.12 Integration test: end-to-end shadow PQ → report → decision
- P08.M3.13 Add config: minimum sample count before decision is valid
- P08.M3.14 Add warning when sample count too low for reliable decision
- P08.M3.15 Exit gate: `just pc-full` all green

### Phase 08 E2E Test

**Location:** `tests/e2e/phase08_shadow_pq.rs`

**Scenario:** Build index via staging lane, run queries, collect shadow PQ data, generate report, verify decision gate output.

- P08.E2E.01 Implement shadow PQ E2E

---

## ═══ DECISION GATE: PQ Integration ═══

> **Prerequisite:** Phase 08 complete. `PQTightnessReport` generated from real query data.
>
> **Decision matrix:**
>
>
> | Median UB ratio | Cross-cluster ratio | Action                                                                   |
> | --------------- | ------------------- | ------------------------------------------------------------------------ |
> | < 1.5           | < 2.0               | Phase 09A: Full PQ bounds + cone pruning                                 |
> | < 1.5           | ≥ 2.0               | Phase 09B: PQ bounds intra-cluster only + cone pruning for cross-cluster |
> | 1.5 — 2.5       | any                 | Phase 09C: PQ bounds only, no cone pruning                               |
> | > 2.5           | any                 | SKIP Phase 09. Rank-based frontier is sufficient. Proceed to Phase 10    |
>
>
> **Document the decision and its evidence before proceeding.**

---

## Phase 09 — PQ upper bounds + cone-based pruning (CONDITIONAL, Exit gates: ~60 TODOs)

> **v2 NEW PHASE.** Gated behind decision gate above. Implementation scope depends on
> which branch (A/B/C) the decision gate selects. Only the selected branch is implemented.
> Unselected branches are documented as "deferred — evidence insufficient."

### Milestone 1: `feat/p9m1-pq-upper-bound-trait` (UB integration)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/ub.rs`, `crates/dfrr_hnsw/src/dfrr/search.rs`

- P09.M1.01 Define `UpperBound` trait: `ub(q, node) -> f32`
- P09.M1.02 Implement `NoBound` returning `INF` (current default, preserved as fallback)
- P09.M1.03 Implement `PQBound` using trained codebook from Phase 08
- P09.M1.04 Wire UB into rank-based bucket selection (UB refines rank when available)
- P09.M1.05 Implement completeness pruning using UB: region complete when `min_ub ≥ best_true`
- P09.M1.06 Add config to enable/disable UB (default: disabled until evidence supports)
- P09.M1.07 Unit test: `NoBound` behaves identically to Phase 05 baseline
- P09.M1.08 Unit test: UB ordering refines bucket placement
- P09.M1.09 Integration test: PQ UB prunes on synthetic data
- P09.M1.10 Integration test: pruning preserves correctness (recall within tolerance)
- P09.M1.11 Add docs for UB interface and PQ integration
- P09.M1.12 Benchmark: expansions/query with PQ UB vs rank-only
- P09.M1.13 Unit test: UB threshold handling
- P09.M1.14 Add error for UB out-of-range values
- P09.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p9m2-cone-pruning` (Directional gating) — *Phase 09A/B only*

**Primary files:** `crates/dfrr_hnsw/src/dfrr/cone.rs`, `crates/dfrr_hnsw/src/dfrr/search.rs`

> **Skip condition:** If decision gate selected Phase 09C, this milestone is deferred.

- P09.M2.01 Implement query direction unit vector computation
- P09.M2.02 Implement `cone_gate(q_dir, candidate_dir, theta_max) -> bool`
- P09.M2.03 Implement adaptive `theta_max` from top-K angular spread
- P09.M2.04 Wire cone gate into frontier push: require both angular gate + UB gate
- P09.M2.05 Add config: `cone_pruning_enabled`, `theta_max_initial`, `theta_adapt_rate`
- P09.M2.06 Unit test: cone prunes obvious misses
- P09.M2.07 Unit test: cone preserves recall for aligned candidates
- P09.M2.08 Integration test: cone + PQ combined pruning on multi-cluster data
- P09.M2.09 Integration test: cone falls back gracefully when disabled
- P09.M2.10 Benchmark: pruning rate with cone vs without
- P09.M2.11 Add docs: cone-based pruning geometry, adaptive theta
- P09.M2.12 Unit test: degenerate case (single cluster, all aligned)
- P09.M2.13 Integration test: cross-cluster queries with cone pruning
- P09.M2.14 Add recall@k regression guard (fail if recall drops > 2%)
- P09.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p9m3-combined-pruning-benchmark` (Validation)

**Primary files:** `crates/dfrr_hnsw/benches`, `docs/dfrr-hnsw.md`

- P09.M3.01 Benchmark: DFRR rank-only vs DFRR rank+PQ vs DFRR rank+PQ+cone
- P09.M3.02 Benchmark: Coverage@K at matched p95 across configurations
- P09.M3.03 Benchmark: expansions/query reduction per pruning layer
- P09.M3.04 Add A/B test harness: vanilla HNSW vs DFRR with full pruning stack
- P09.M3.05 Document results in `docs/dfrr-benchmarks.md`
- P09.M3.06 Add regression test: best configuration must beat rank-only baseline
- P09.M3.07 Add regression test: no configuration may regress recall below tolerance
- P09.M3.08 Unit test: benchmark config parsing
- P09.M3.09 Integration test: A/B harness runs end-to-end
- P09.M3.10 Add just target: `just bench-dfrr-ab`
- P09.M3.11 Document decision: which pruning layers ship in v0.3.0
- P09.M3.12 Update DFRR architecture doc with final pruning stack
- P09.M3.13 Add perf expectations section with measured baselines
- P09.M3.14 Unit test: deterministic A/B ordering
- P09.M3.15 Exit gate: `just pc-full` all green

### Phase 09 E2E Test

**Location:** `tests/e2e/phase09_pq_pruning.rs`

**Scenario:** Full DFRR with PQ bounds (and cone if applicable), validate recall and pruning efficiency.

- P09.E2E.01 Implement PQ pruning E2E

---

## Phase 10+ — Future phases (CONDITIONAL, sketched)

> These phases are documented for roadmap completeness but not scheduled.
> Proceed only when Phase 09 evidence and competitive timeline justify investment.

### Phase 10: Concurrency + sharding

- SIMD UB evals; rayon for parallelization
- Crossbeam lock-free frontier
- Shard graph by centroid prefix; k-way merge
- Prerequisite: Phase 09 pruning configuration finalized

### Phase 11: Codebase-native DFRR adaptations

- Multi-graph traversal (call graph, dependency graph, co-change graph)
- Architectural centrality priors in pivot selection
- MCP query presets (`find`, `impact`, `history`, `explore`)
- Auto query classifier (training data from Phase 08 shadow PQ + Lane 1 logs)

### Phase 12: Hypothesis graph layer

- Hypothesis graph nodes as candidate edits / bug locations
- Dijkstra-Bellman-Ford hybrid traversal over belief space
- Prerequisite: Phase 11 structural mode validated
- Sequence constraint: NEVER build concurrently with core DFRR (Phase 05)

### Phase 13: DiskANN hybrid

- Tiered storage (warm RAM + cold SSD)
- Async SSD paging with IOPS budget
- Practical trigger: index sizes > 50-100M vectors
- Prerequisite: Phase 10 sharding infrastructure

### Phase 14: Constrained EM / projection clustering (Research)

- P-step projection for enforcing geometric structure on clusters
- Applicable to hypothesis graph belief clusters (Phase 12 dependent)
- NOT applicable to Phase 05-09 pruning (different problem class)
- See: Constrained EM literature review in session notes

---

## Appendix A — Lane Architecture Reference

```
┌─────────────────────────────────────────────────────────────────────┐
│ Lane 1 (user-facing, fast):                                         │
│   filter(rg-like) → prioritize paths → brute-force cosine → return │
│                                                                     │
│ Lane 2 (background, slow):                                          │
│   full HNSW index build → try_promote when ready                   │
│                                                                     │
│ Lane 3 (background, cheap):                                         │
│   shadow PQ scoring on Lane 1's (query, candidate) pairs           │
│   → accumulate UB tightness stats → PQTightnessReport              │
└─────────────────────────────────────────────────────────────────────┘

Lane 3 is parasitic on Lane 1. It reads the same pairs Lane 1 already
computed, runs PQ encoding + asymmetric distance, logs the ratio.
Zero impact on time-to-first-query.

IndexState transitions:
  Staging ──[try_promote(threshold)]──> Ready

  try_promote checks:
    1. completeness ≥ threshold (e.g., 0.9)
    2. recall@k validation: HNSW results vs flat index ground truth on sample

  Hard cutover: no merge step. Staging flat_index dropped on promote.
  Rationale: score inconsistency (exact vs approximate) poisons agent rankings.
```

---

## Appendix B — Rank-Based Frontier Design Reference

```
Standard DFRR (v1):
  Buckets by raw UB distance → [0.0-0.1] [0.1-0.2] ... [0.9-1.0]
  Problem: In 768-dim space, distances concentrate. Most candidates land
  in 2-3 buckets. Pruning has little discriminative power.

Rank-Based DFRR (v2):
  Buckets by percentile rank within cluster → [p0-p10] [p10-p20] ... [p90-p100]
  Rank computed at index time via BTreeMap per cluster.
  At query time: raw_distance → cluster lookup → percentile → bucket assignment.

  Advantages:
    - Distribution-invariant: works regardless of embedding model's distance profile
    - No external reference CDF needed (ranks are self-referential)
    - Automatically adapts when codebase evolves (ranks recompute at reindex)
    - Robust to concentration of measure in high dimensions

  Implementation:
    RankIndex {
      clusters: HashMap<ClusterId, BTreeMap<OrderedFloat<f32>, NodeId>>
    }

    fn percentile_rank(&self, cluster: ClusterId, distance: f32) -> f32 {
      let tree = &self.clusters[cluster];
      let position = tree.range(..=OrderedFloat(distance)).count();
      position as f32 / tree.len() as f32
    }
```

---

## Appendix C — Data Structure Quick Reference


| Structure                             | Purpose                            | Location           |
| ------------------------------------- | ---------------------------------- | ------------------ |
| `BTreeMap<OrderedFloat<f32>, NodeId>` | Per-cluster rank index             | `dfrr/rank.rs`     |
| `BucketedFrontier` (rank-based)       | Percentile-rank bands for frontier | `dfrr/frontier.rs` |
| `IndexState` enum                     | Three-lane query architecture      | `index_state.rs`   |
| `FlatCosineIndex`                     | Lane 1 brute-force                 | `index_state.rs`   |
| `ShadowPQCollector`                   | Lane 3 parasitic measurement       | `pq/shadow.rs`     |
| `PQCodebook`                          | Product Quantization codebook      | `pq/codebook.rs`   |
| `PQTightnessReport`                   | Decision gate evidence             | `pq/report.rs`     |
| `FlatGraph` (flat `Vec<u32>`)         | HNSW adjacency                     | `graph.rs`         |
| `QuantizedVectors` (u8 + params)      | Compressed vector storage          | `vectors.rs`       |


---

## Appendix D — Decision Gate Evidence Template

```markdown
# PQ Decision Gate — [DATE]

## Evidence Summary
- Embedding model: [model name + version]
- Training vectors: [count]
- Shadow PQ sample count: [count]
- Staging window duration: [hours/days]

## Results
- Median UB ratio (intra-cluster): [value]
- Median UB ratio (cross-cluster): [value]
- P95 UB ratio: [value]
- P99 UB ratio: [value]

## Decision
- [ ] Phase 09A: Full PQ + cone
- [ ] Phase 09B: PQ intra-cluster + cone cross-cluster
- [ ] Phase 09C: PQ bounds only
- [ ] SKIP: Rank-based sufficient

## Rationale
[Brief justification based on data]
```
