---
name: dfrr-hnsw-performance-roadmap
overview: Introduce an experimental DFRR/HNSW kernel with flat u32 adjacency, u8 vectors, and memmap2 snapshots while keeping hnsw_rs as the production default, and upgrade local snapshots to u8+memmap for faster load and smaller disk footprint with strict memory safety.
todos:
  - id: phase-01-foundations
    content: "Phase 01: Quantization + snapshot v2 foundations."
    status: pending
  - id: phase-02-hnsw-snapshots
    content: "Phase 02: Integrate u8+memmap snapshots with hnsw_rs path."
    status: pending
  - id: phase-03-dfrr-crate
    content: "Phase 03: Create dfrr_hnsw experimental crate and snapshot IO."
    status: pending
  - id: phase-04-hnsw-build
    content: "Phase 04: Implement HNSW build + baseline search in dfrr_hnsw."
    status: pending
  - id: phase-05-dfrr-search
    content: "Phase 05: Implement DFRR bucketed search and UB hooks."
    status: pending
  - id: phase-06-integration
    content: "Phase 06: Feature-gated kernel selection + CLI integration."
    status: pending
  - id: phase-07-perf-e2e
    content: "Phase 07: Benchmarks, metrics, E2E, and docs."
    status: pending
isProject: false
---

# DFRR Experimental Kernel + u8/Mmap Performance Roadmap

## Context and goals

- Keep `hnsw_rs` as the production default in [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs) and [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs).
- Add u8 quantized snapshots + memmap2 loading for faster startup and smaller disk footprint in the local path documented in [docs/local-index.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/local-index.md).
- Introduce an experimental DFRR/HNSW kernel with flat `Vec<u32>` adjacency and u8 vectors in [crates/dfrr_hnsw](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/), feature-gated and memory-safe.
- Preserve deterministic behavior, typed errors, and minimal unsafe (isolated to mmap wrapper with documented invariants).

## Target architecture

- `semantic-code-vector` remains the stable surface; new experimental kernel hooks live behind the existing `experimental` feature in [crates/vector/Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/Cargo.toml).
- The experimental kernel stores graph adjacency in flat `Vec<u32>` and vectors as u8 with per-dimension scale/zero.
- Snapshot v2 uses metadata + binary files, loaded via memmap2, with backward-compatible V1 JSON import.

```mermaid
flowchart LR
  LocalVectorDb --> VectorKernel
  VectorKernel --> HnswKernel["HNSW (hnsw_rs)"]
  VectorKernel --> DfrrKernel["DFRR (experimental)"]
  DfrrKernel --> FlatGraph
  DfrrKernel --> QuantizedVectors
  QuantizedVectors --> MmapVectors
  FlatGraph --> MmapGraph
```



## Roadmap execution policy

- Milestones are sequential; complete exit gates before starting the next milestone.
- Each milestone includes at least one unit test and one integration test.
- Exit gate for every milestone: `just pc-full` all green.
- E2E test at the end of each phase.
- Automation handles linting; no manual lint runs.

## Phase 01 - Quantization + storage foundations (Exit gates: 60 TODOs)

### Milestone 1: `feat/p1m1-quantization-core` (Quantization primitives)

**Primary files**: [crates/vector/src/quantization.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/quantization.rs), [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [docs/vector-quantization.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-quantization.md)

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

**Primary files**: [Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/Cargo.toml), [crates/vector/Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/Cargo.toml), [crates/vector/src/mmap.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/mmap.rs), [docs/mmap-safety.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/mmap-safety.md)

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

**Primary files**: [crates/vector/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/snapshot.rs), [docs/vector-snapshot-format.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-snapshot-format.md), [docs/local-index.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/local-index.md)

- P01.M3.01 Add `snapshot.rs` module for v2
- P01.M3.02 Define `VectorSnapshotVersion` enum
- P01.M3.03 Define `VectorSnapshotMeta` (dim,count,params)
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

**Primary files**: [crates/vector/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/snapshot.rs), [crates/vector/src/quantization.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/quantization.rs), [crates/vector/src/mmap.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/mmap.rs)

- P01.M4.01 Implement `write_snapshot_v2` for u8 vectors
- P01.M4.02 Implement `read_snapshot_v2` with mmap
- P01.M4.03 Persist quantization params in meta
- P01.M4.04 Validate vector byte length vs count*dim
- P01.M4.05 Add CRC/hash for vector file
- P01.M4.06 Add V1 -> V2 upgrade helper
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

**Location**: [tests/e2e/phase01_vector_snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase01_vector_snapshot.rs)

**Scenario**: Build a tiny index, write v2 snapshot, reload, and verify search ordering.

- P01.E2E.01 Implement end-to-end snapshot reload scenario

---

## Phase 02 - hnsw_rs path optimized (Exit gates: 60 TODOs)

### Milestone 1: `feat/p2m1-vectorindex-v2` (VectorIndex integration)

**Primary files**: [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [crates/vector/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/snapshot.rs), [crates/vector/src/quantization.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/quantization.rs)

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
- P02.M1.12 Integration test: v1 -> v2 upgrade in vector crate
- P02.M1.13 Update vector kernel doc for v2 snapshots
- P02.M1.14 Add v2 fixture for vector tests
- P02.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p2m2-localdb-snapshot-v2` (Adapter integration)

**Primary files**: [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs), [crates/config/src/schema.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/config/src/schema.rs), [docs/local-index.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/local-index.md)

- P02.M2.01 Add `VectorSnapshotFormat` to config schema
- P02.M2.02 Parse snapshot format from env/config
- P02.M2.03 Update local db to write v2 when configured
- P02.M2.04 Detect v2 files during load
- P02.M2.05 Use `spawn_blocking` for mmap load
- P02.M2.06 Add v1 -> v2 migration on load
- P02.M2.07 Validate companion files existence
- P02.M2.08 Unit test: v2 path resolution
- P02.M2.09 Unit test: fallback to v1 snapshot
- P02.M2.10 Integration test: index->snapshot->reload with v2
- P02.M2.11 Integration test: upgrade v1 snapshot
- P02.M2.12 Update local index doc with v2 layout
- P02.M2.13 Add config fixture for v2
- P02.M2.14 Add error mapping for missing bin/meta
- P02.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p2m3-u8-search-investigation` (u8 search)

**Primary files**: [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [crates/vector/src/quantization.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/quantization.rs), [docs/vector-quantization.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-quantization.md)

- P02.M3.01 Review hnsw_rs distance trait for u8 support as default
- P02.M3.02 Prototype u8 cosine distance implementation
- P02.M3.03 Add feature flag `experimental-u8-search (default to true)`
- P02.M3.04 Add fallback to f32 search when disabled
- P02.M3.05 Add safe u8->f32 decode helper if needed
- P02.M3.06 Unit test: u8 distance correctness on small vectors
- P02.M3.07 Unit test: fallback path uses f32
- P02.M3.08 Integration test: u8 search matches f32 top-k (with >98% | minimal loss)
- P02.M3.09 Add benchmark stub comparing u8 vs f32
- P02.M3.10 Document u8 search limitations
- P02.M3.11 Gate u8 search under `experimental` feature
- P02.M3.12 Add config flag for u8 search
- P02.M3.13 Add warning log when u8 search enabled
- P02.M3.14 Integration test: config flag toggles path
- P02.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p2m4-snapshot-metrics` (Stats and limits)

**Primary files**: [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs), [crates/config/src/schema.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/config/src/schema.rs)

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

**Location**: [tests/e2e/phase02_localdb_snapshot_v2.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase02_localdb_snapshot_v2.rs)

**Scenario**: Local DB index -> snapshot v2 -> restart -> search, validating upgrade from v1.

- P02.E2E.01 Implement local DB v2 snapshot E2E

---

## Phase 03 - Experimental dfrr_hnsw crate scaffolding (Exit gates: 60 TODOs)

### Milestone 1: `feat/p3m1-dfrr-crate-skeleton` (New crate)

**Primary files**: [crates/dfrr_hnsw/Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/Cargo.toml), [crates/dfrr_hnsw/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/lib.rs), [Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/Cargo.toml)

- P03.M1.01 Add `crates/dfrr_hnsw` to workspace members
- P03.M1.02 Create crate manifest with deps (serde, memmap2)
- P03.M1.03 Add module skeletons in `src/`
- P03.M1.04 Add public exports in `lib.rs`
- P03.M1.05 Define `NodeId` newtype (u32) with bounds checks
- P03.M1.06 Define `DfrrConfig` defaults (M, ef, levels)
- P03.M1.07 Define error enums for graph/snapshot
- P03.M1.08 Wire experimental feature in vector crate
- P03.M1.09 Add crate docs noting experimental status
- P03.M1.10 Allow unsafe only in mmap module
- P03.M1.11 Unit test: NodeId bounds/overflow
- P03.M1.12 Unit test: config defaults valid
- P03.M1.13 Integration test: crate builds with feature
- P03.M1.14 Add DFRR doc stub
- P03.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p3m2-flat-graph` (Flat adjacency)

**Primary files**: [crates/dfrr_hnsw/src/graph.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/graph.rs), [crates/dfrr_hnsw/src/types.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/types.rs), [crates/dfrr_hnsw/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/lib.rs)

- P03.M2.01 Implement `LevelGraph` with flat `Vec<u32>` storage
- P03.M2.02 Implement `FlatGraph` with levels + enterpoint
- P03.M2.03 Add sentinel constant for empty neighbor
- P03.M2.04 Add safe neighbor slice accessor
- P03.M2.05 Add `set_neighbor` with bounds checks
- P03.M2.06 Add `degree` computation ignoring sentinel
- P03.M2.07 Add `add_node` to extend graph storage
- P03.M2.08 Add validation for u32 -> usize conversions
- P03.M2.09 Unit test: neighbor indexing correctness
- P03.M2.10 Unit test: sentinel handling
- P03.M2.11 Unit test: level size invariants
- P03.M2.12 Integration test: add nodes and retrieve neighbors
- P03.M2.13 Add graph error variants
- P03.M2.14 Document cache-locality rationale
- P03.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p3m3-quantized-vectors` (Vector storage)

**Primary files**: [crates/dfrr_hnsw/src/vectors.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/vectors.rs), [crates/vector/src/quantization.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/quantization.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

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

**Primary files**: [crates/dfrr_hnsw/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/snapshot.rs), [crates/dfrr_hnsw/src/mmap.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/mmap.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P03.M4.01 Define snapshot manifest (version, dim, count, M)
- P03.M4.02 Define file layout: graph.bin, vectors.bin, manifest.json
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

**Location**: [tests/e2e/phase03_dfrr_snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase03_dfrr_snapshot.rs)

**Scenario**: Build dfrr graph, write snapshot, reload, and validate metadata.

- P03.E2E.01 Implement dfrr snapshot E2E

---

## Phase 04 - HNSW build + baseline search (Exit gates: 60 TODOs)

### Milestone 1: `feat/p4m1-hnsw-build` (Insert/build)

**Primary files**: [crates/dfrr_hnsw/src/build.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/build.rs), [crates/dfrr_hnsw/src/graph.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/graph.rs), [crates/dfrr_hnsw/src/types.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/types.rs)

- P04.M1.01 Implement node level assignment with fixed seed
- P04.M1.02 Implement greedy descent from entrypoint
- P04.M1.03 Implement `ef_construction` search per level
- P04.M1.04 Implement neighbor selection heuristic (keep best M)
- P04.M1.05 Add symmetric edge updates
- P04.M1.06 Enforce degree <= M by trimming farthest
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

**Primary files**: [crates/dfrr_hnsw/src/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/search.rs), [crates/dfrr_hnsw/src/vectors.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/vectors.rs), [crates/dfrr_hnsw/src/types.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/types.rs)

- P04.M2.01 Implement cosine distance using quantized vectors
- P04.M2.02 Implement greedy search for upper levels
- P04.M2.03 Implement base-level beam search with ef_search
- P04.M2.04 Add visited bitset for search
- P04.M2.05 Add stable ordering and tie-breaks
- P04.M2.06 Add guard for deleted nodes
- P04.M2.07 Unit test: nearest neighbor on tiny dataset
- P04.M2.08 Unit test: deterministic ordering
- P04.M2.09 Unit test: empty index returns empty
- P04.M2.10 Integration test: compare results to hnsw_rs
- P04.M2.11 Integration test: search after snapshot reload
- P04.M2.12 Add docs for baseline search behavior
- P04.M2.13 Add search config struct
- P04.M2.14 Add error mapping for dimension mismatch
- P04.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p4m3-memory-safety` (Safety hardening)

**Primary files**: [crates/dfrr_hnsw/src/mmap.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/mmap.rs), [crates/dfrr_hnsw/src/graph.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/graph.rs), [crates/dfrr_hnsw/src/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/search.rs)

- P04.M3.01 Add `MmapGraph` wrapper for safe access
- P04.M3.02 Avoid unchecked indexing in graph/vectors
- P04.M3.03 Add debug assertions for offsets
- P04.M3.04 Guard u32->usize conversion overflow
- P04.M3.05 Add max_nodes capacity checks
- P04.M3.06 Unit test: overflow handling
- P04.M3.07 Unit test: invalid node access error
- P04.M3.08 Integration test: mismatched file size fails
- P04.M3.09 Document unsafe invariants in mmap wrapper
- P04.M3.10 Add property test for neighbor slice length
- P04.M3.11 Integration test: large M param
- P04.M3.12 Integration test: max_elements boundary
- P04.M3.13 Update DFRR docs with safety notes
- P04.M3.14 Add error codes for safety violations
- P04.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p4m4-dfrr-integration-tests` (Coverage)

**Primary files**: [crates/dfrr_hnsw/tests](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/tests), [crates/testkit/src](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/testkit/src), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P04.M4.01 Add fixture dataset generator for dfrr tests
- P04.M4.02 Integration test: build + search determinism
- P04.M4.03 Integration test: snapshot roundtrip + search
- P04.M4.04 Integration test: degree invariants hold
- P04.M4.05 Integration test: memmap reload works
- P04.M4.06 Unit test: config bounds (M, ef, layers)
- P04.M4.07 Unit test: NodeId limit
- P04.M4.08 Unit test: ef_search boundaries
- P04.M4.09 Add doc for test fixtures
- P04.M4.10 Add helper for deterministic seeds
- P04.M4.11 Integration test: feature gating works
- P04.M4.12 Integration test: vector length mismatch error
- P04.M4.13 Integration test: empty graph search
- P04.M4.14 Integration test: insert order stability
- P04.M4.15 Exit gate: `just pc-full` all green

### Phase 04 E2E Test

**Location**: [tests/e2e/phase04_dfrr_search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase04_dfrr_search.rs)

**Scenario**: Build dfrr index, run search, validate ordering and determinism.

- P04.E2E.01 Implement dfrr search E2E

---

## Phase 05 - DFRR search loop (Exit gates: 60 TODOs)

### Milestone 1: `feat/p5m1-bucketed-frontier` (Frontier structure)

**Primary files**: [crates/dfrr_hnsw/src/dfrr/frontier.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/frontier.rs), [crates/dfrr_hnsw/src/dfrr/mod.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/mod.rs), [crates/dfrr_hnsw/src/dfrr/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/search.rs)

- P05.M1.01 Implement `BucketedFrontier` with N buckets
- P05.M1.02 Implement `push` by UB bucket
- P05.M1.03 Implement `pull_small(k)` from lowest bucket
- P05.M1.04 Implement `too_big` threshold
- P05.M1.05 Implement `median_split` for oversized buckets
- P05.M1.06 Add `len` and `is_empty`
- P05.M1.07 Unit test: bucket ordering
- P05.M1.08 Unit test: pull_small respects size
- P05.M1.09 Unit test: median_split reduces bucket
- P05.M1.10 Integration test: frontier operations on sample data
- P05.M1.11 Add docs for bucket behavior
- P05.M1.12 Add `FrontierConfig` struct
- P05.M1.13 Add config validation errors
- P05.M1.14 Unit test: invalid config
- P05.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p5m2-pivot-selection` (Pivots)

**Primary files**: [crates/dfrr_hnsw/src/dfrr/pivots.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/pivots.rs), [crates/dfrr_hnsw/src/dfrr/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/search.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P05.M2.01 Implement pivot selection from entrypoints
- P05.M2.02 Add deterministic pivot ordering
- P05.M2.03 Add config for pivot count
- P05.M2.04 Implement `select_descent_pivots`
- P05.M2.05 Add `seed_frontier` helper
- P05.M2.06 Unit test: pivot selection stable
- P05.M2.07 Unit test: pivot count bounds
- P05.M2.08 Integration test: pivots influence descent
- P05.M2.09 Add docs for pivot strategy
- P05.M2.10 Add pivot selection for base level
- P05.M2.11 Add `PivotError` for invalid params
- P05.M2.12 Unit test: empty pivot set
- P05.M2.13 Add stub for landmarks/pq pivots
- P05.M2.14 Update DFRR docs with pivot rules
- P05.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p5m3-dfrr-loop` (Core loop)

**Primary files**: [crates/dfrr_hnsw/src/dfrr/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/search.rs), [crates/dfrr_hnsw/src/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/search.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P05.M3.01 Implement DFRR loop using bucketed frontier
- P05.M3.02 Track `best_true` distance
- P05.M3.03 Integrate visited bitset updates
- P05.M3.04 Add completeness pruning placeholder
- P05.M3.05 Implement level descent with pivot updates
- P05.M3.06 Implement base-level bounded refine
- P05.M3.07 Add deterministic stop condition
- P05.M3.08 Unit test: DFRR matches baseline on tiny set
- P05.M3.09 Unit test: deterministic ordering across runs
- P05.M3.10 Integration test: DFRR recall within tolerance
- P05.M3.11 Integration test: DFRR works after snapshot reload
- P05.M3.12 Add docs for DFRR loop
- P05.M3.13 Add `DfrrSearchConfig` struct
- P05.M3.14 Add config validation errors
- P05.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p5m4-upperbound-interface` (UB integration)

**Primary files**: [crates/dfrr_hnsw/src/dfrr/ub.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/ub.rs), [crates/dfrr_hnsw/src/dfrr/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/search.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P05.M4.01 Define `UpperBound` trait `ub(q,node)`
- P05.M4.02 Implement `NoBound` returning INF
- P05.M4.03 Wire UB into bucket selection
- P05.M4.04 Implement completeness pruning using UB min
- P05.M4.05 Add config to enable/disable UB
- P05.M4.06 Unit test: NoBound behaves like baseline
- P05.M4.07 Unit test: UB ordering buckets
- P05.M4.08 Integration test: UB stub prunes on synthetic data
- P05.M4.09 Add docs for UB interface
- P05.M4.10 Add error for UB out-of-range values
- P05.M4.11 Add placeholder `PQBound` trait stub
- P05.M4.12 Unit test: UB threshold handling
- P05.M4.13 Integration test: pruning preserves correctness
- P05.M4.14 Update DFRR docs with UB section
- P05.M4.15 Exit gate: `just pc-full` all green

### Phase 05 E2E Test

**Location**: [tests/e2e/phase05_dfrr_vs_hnsw.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase05_dfrr_vs_hnsw.rs)

**Scenario**: Compare DFRR vs baseline HNSW recall and ordering on a fixed fixture.

- P05.E2E.01 Implement DFRR vs HNSW E2E

---

## Phase 06 - Integration and feature gating (Exit gates: 60 TODOs)

### Milestone 1: `feat/p6m1-kernel-trait` (Kernel abstraction)

**Primary files**: [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [crates/ports/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/ports/src/lib.rs), [docs/vector-kernel.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-kernel.md)

- P06.M1.01 Define `VectorKernel` trait in vector crate
- P06.M1.02 Implement `HnswKernel` adapter over hnsw_rs
- P06.M1.03 Implement `DfrrKernel` adapter (feature gated)
- P06.M1.04 Add `VectorKernelKind` enum in config/domain
- P06.M1.05 Add kernel selection factory
- P06.M1.06 Default selection to hnsw_rs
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

**Primary files**: [crates/adapters/src/vectordb_local.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/adapters/src/vectordb_local.rs), [crates/config/src/schema.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/config/src/schema.rs), [docs/local-index.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/local-index.md)

- P06.M2.01 Add `vectorKernel` field to config schema
- P06.M2.02 Parse `vectorKernel` from env/config
- P06.M2.03 Update LocalCollection to use kernel factory
- P06.M2.04 Keep default kernel hnsw_rs
- P06.M2.05 Select snapshot format per kernel
- P06.M2.06 Unit test: config parsing for kernel
- P06.M2.07 Unit test: fallback to default kernel
- P06.M2.08 Integration test: local db uses hnsw_rs
- P06.M2.09 Integration test: local db uses dfrr when enabled
- P06.M2.10 Update local index doc with kernel flag
- P06.M2.11 Update config schema doc
- P06.M2.12 Add telemetry hook for kernel selection
- P06.M2.13 Add config fixtures for kernel options
- P06.M2.14 Add error for unsupported kernel value
- P06.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p6m3-snapshot-interoperability` (Kernel-aware snapshots)

**Primary files**: [crates/vector/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/snapshot.rs), [crates/dfrr_hnsw/src/snapshot.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/snapshot.rs), [docs/vector-snapshot-format.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-snapshot-format.md)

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

**Primary files**: [bins/cli/src/main.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/bins/cli/src/main.rs), [bins/cli/src/commands](/Users/luizfrias/CursorAI/semantic-code-agents-rs/bins/cli/src/commands), [docs/cli-usage.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/cli-usage.md)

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

**Location**: [tests/e2e/phase06_cli_kernel.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase06_cli_kernel.rs)

**Scenario**: CLI index/search using default kernel and experimental kernel behind feature.

- P06.E2E.01 Implement CLI kernel E2E

---

## Phase 07 - Performance validation + docs (Exit gates: 60 TODOs)

### Milestone 1: `feat/p7m1-benchmarks` (Perf harness)

**Primary files**: [crates/vector/benches](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/benches), [crates/dfrr_hnsw/benches](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/benches), [Cargo.toml](/Users/luizfrias/CursorAI/semantic-code-agents-rs/Cargo.toml)

- P07.M1.01 Add benchmark dependency (criterion)
- P07.M1.02 Add hnsw_rs search benchmark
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

**Primary files**: [crates/dfrr_hnsw/src/dfrr/search.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/dfrr_hnsw/src/dfrr/search.rs), [crates/vector/src/lib.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/vector/src/lib.rs), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P07.M2.01 Add DFRR metrics struct (expansions, pulls)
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

**Primary files**: [tests/e2e](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e), [crates/testkit/src](/Users/luizfrias/CursorAI/semantic-code-agents-rs/crates/testkit/src), [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md)

- P07.M3.01 Add E2E: hnsw_rs path with v2 snapshots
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

**Primary files**: [docs/dfrr-hnsw.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/dfrr-hnsw.md), [docs/vector-kernel.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/vector-kernel.md), [docs/local-index.md](/Users/luizfrias/CursorAI/semantic-code-agents-rs/docs/local-index.md)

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

**Location**: [tests/e2e/phase07_perf_smoke.rs](/Users/luizfrias/CursorAI/semantic-code-agents-rs/tests/e2e/phase07_perf_smoke.rs)

**Scenario**: Run perf smoke suite and validate metrics emission.

- P07.E2E.01 Implement perf smoke E2E
