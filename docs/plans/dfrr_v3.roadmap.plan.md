---
name: dfrr-v2-full-roadmap
overview: Introduce an experimental DFRR/HNSW kernel with flat u32 adjacency, u8 vectors, and memmap2 snapshots while keeping hnsw_rs as the production default. Includes rank-based frontier, three-lane query architecture, shadow PQ instrumentation, conditional PQ/cone pruning, concurrency/SIMD optimization, codebase-native adaptations, hypothesis graph, DiskANN hybrid, constrained EM clustering, and production hardening. 15 phases, 62 milestones, 972 individually tracked tasks with bridge tests between phases and E2E tests at each phase end.
todos:
  - id: P01-M1-01
    content: "P01.M1.01 Add `QuantizationParams` (scale/zero per dim)"
    status: completed
  - id: P01-M1-02
    content: "P01.M1.02 Implement `fit_min_max` for dataset bounds"
    status: completed
  - id: P01-M1-03
    content: "P01.M1.03 Implement `quantize_f32_to_u8` with clamp"
    status: completed
  - id: P01-M1-04
    content: "P01.M1.04 Implement `dequantize_u8_to_f32`"
    status: completed
  - id: P01-M1-05
    content: "P01.M1.05 Add `Quantizer` batch helper for slices"
    status: completed
  - id: P01-M1-06
    content: "P01.M1.06 Add `QuantizedSlice` wrapper for u8 view"
    status: completed
  - id: P01-M1-07
    content: "P01.M1.07 Add `QuantizationError` typed variants"
    status: completed
  - id: P01-M1-08
    content: "P01.M1.08 Preallocate output buffers with `with_capacity`"
    status: completed
  - id: P01-M1-09
    content: "P01.M1.09 Export quantization module from vector crate"
    status: completed
  - id: P01-M1-10
    content: "P01.M1.10 Document SQ8 assumptions and limits"
    status: completed
  - id: P01-M1-11
    content: "P01.M1.11 Add property test for roundtrip bounds"
    status: completed
  - id: P01-M1-12
    content: "P01.M1.12 Unit test: invalid params rejected"
    status: completed
  - id: P01-M1-13
    content: "P01.M1.13 Unit test: determinism with fixed data"
    status: completed
  - id: P01-M1-14
    content: "P01.M1.14 Integration test: quantize/dequantize dataset"
    status: completed
  - id: P01-M1-15
    content: "P01.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P01-M2-01
    content: "P01.M2.01 Add `memmap2` to workspace deps"
    status: completed
  - id: P01-M2-02
    content: "P01.M2.02 Add `memmap2` to vector crate deps"
    status: completed
  - id: P01-M2-03
    content: "P01.M2.03 Create `MmapBytes` wrapper with RAII"
    status: completed
  - id: P01-M2-04
    content: "P01.M2.04 Isolate unsafe map call with safety comment"
    status: completed
  - id: P01-M2-05
    content: "P01.M2.05 Validate file length before mapping"
    status: completed
  - id: P01-M2-06
    content: "P01.M2.06 Add `open_readonly` helper with typed errors"
    status: completed
  - id: P01-M2-07
    content: "P01.M2.07 Add `slice_at(offset,len)` safe accessor"
    status: completed
  - id: P01-M2-08
    content: "P01.M2.08 Add `MmapError` enum in vector crate"
    status: completed
  - id: P01-M2-09
    content: "P01.M2.09 Unit test: map temp file and read bytes"
    status: completed
  - id: P01-M2-10
    content: "P01.M2.10 Unit test: size mismatch returns error"
    status: completed
  - id: P01-M2-11
    content: "P01.M2.11 Integration test: map snapshot bytes fixture"
    status: completed
  - id: P01-M2-12
    content: "P01.M2.12 Add mmap safety invariants doc"
    status: completed
  - id: P01-M2-13
    content: "P01.M2.13 Update local index docs to mention mmap"
    status: completed
  - id: P01-M2-14
    content: "P01.M2.14 Allow unsafe only inside mmap module"
    status: completed
  - id: P01-M2-15
    content: "P01.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P01-M3-01
    content: "P01.M3.01 Add `snapshot.rs` module for v2"
    status: completed
  - id: P01-M3-02
    content: "P01.M3.02 Define `VectorSnapshotVersion` enum"
    status: completed
  - id: P01-M3-03
    content: "P01.M3.03 Define `VectorSnapshotMeta` (dim, count, params)"
    status: completed
  - id: P01-M3-04
    content: "P01.M3.04 Define v2 file layout constants"
    status: completed
  - id: P01-M3-05
    content: "P01.M3.05 Add magic header + version constants"
    status: completed
  - id: P01-M3-06
    content: "P01.M3.06 Implement metadata serde read/write"
    status: completed
  - id: P01-M3-07
    content: "P01.M3.07 Add version detection helper"
    status: completed
  - id: P01-M3-08
    content: "P01.M3.08 Add expected byte length helper"
    status: completed
  - id: P01-M3-09
    content: "P01.M3.09 Add `SnapshotError` typed variants"
    status: completed
  - id: P01-M3-10
    content: "P01.M3.10 Unit test: version detection"
    status: completed
  - id: P01-M3-11
    content: "P01.M3.11 Unit test: metadata roundtrip"
    status: completed
  - id: P01-M3-12
    content: "P01.M3.12 Integration test: meta read/write in temp dir"
    status: completed
  - id: P01-M3-13
    content: "P01.M3.13 Document v2 layout in snapshot doc"
    status: completed
  - id: P01-M3-14
    content: "P01.M3.14 Add metadata fixture for tests"
    status: completed
  - id: P01-M3-15
    content: "P01.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P01-M4-01
    content: "P01.M4.01 Implement `write_snapshot_v2` for u8 vectors"
    status: completed
  - id: P01-M4-02
    content: "P01.M4.02 Implement `read_snapshot_v2` with mmap"
    status: completed
  - id: P01-M4-03
    content: "P01.M4.03 Persist quantization params in meta"
    status: completed
  - id: P01-M4-04
    content: "P01.M4.04 Validate vector byte length vs count×dim"
    status: completed
  - id: P01-M4-05
    content: "P01.M4.05 Add CRC/hash for vector file"
    status: completed
  - id: P01-M4-06
    content: "P01.M4.06 Add V1 → V2 upgrade helper"
    status: completed
  - id: P01-M4-07
    content: "P01.M4.07 Add optional auto-upgrade flag"
    status: completed
  - id: P01-M4-08
    content: "P01.M4.08 Unit test: v2 write/read roundtrip"
    status: completed
  - id: P01-M4-09
    content: "P01.M4.09 Unit test: CRC/hash mismatch error"
    status: completed
  - id: P01-M4-10
    content: "P01.M4.10 Integration test: v1 snapshot upgrade to v2"
    status: completed
  - id: P01-M4-11
    content: "P01.M4.11 Integration test: mmap load length check"
    status: completed
  - id: P01-M4-12
    content: "P01.M4.12 Add fixture v2 snapshot bundle"
    status: completed
  - id: P01-M4-13
    content: "P01.M4.13 Update snapshot doc with upgrade behavior"
    status: completed
  - id: P01-M4-14
    content: "P01.M4.14 Add error mapping for corrupt files"
    status: completed
  - id: P01-M4-15
    content: "P01.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P01-E2E-01
    content: "P01.E2E.01 Implement end-to-end snapshot reload scenario"
    status: completed
  - id: P02-BT-01
    content: "P02.BT.01 Bridge: Validate Phase 01 quantization module exports are usable"
    status: completed
  - id: P02-BT-02
    content: "P02.BT.02 Bridge: Validate Phase 01 mmap wrapper with temp file fixture"
    status: completed
  - id: P02-BT-03
    content: "P02.BT.03 Bridge: Validate Phase 01 snapshot v2 format reads correctly"
    status: completed
  - id: P02-M1-01
    content: "P02.M1.01 Add `VectorIndex::snapshot_v2` entry point"
    status: completed
  - id: P02-M1-02
    content: "P02.M1.02 Add `VectorIndex::from_snapshot_v2` (dequantize)"
    status: completed
  - id: P02-M1-03
    content: "P02.M1.03 Add version selector for snapshot writing"
    status: completed
  - id: P02-M1-04
    content: "P02.M1.04 Preserve v1 snapshot behavior unchanged"
    status: completed
  - id: P02-M1-05
    content: "P02.M1.05 Ensure dimension validation for v2 load"
    status: completed
  - id: P02-M1-06
    content: "P02.M1.06 Preallocate records on load"
    status: completed
  - id: P02-M1-07
    content: "P02.M1.07 Propagate snapshot errors with context"
    status: completed
  - id: P02-M1-08
    content: "P02.M1.08 Unit test: v2 snapshot roundtrip search"
    status: completed
  - id: P02-M1-09
    content: "P02.M1.09 Unit test: v1 vs v2 parity on small set"
    status: completed
  - id: P02-M1-10
    content: "P02.M1.10 Unit test: empty index load"
    status: completed
  - id: P02-M1-11
    content: "P02.M1.11 Integration test: v2 snapshot reload from disk"
    status: completed
  - id: P02-M1-12
    content: "P02.M1.12 Integration test: v1 → v2 upgrade in vector crate"
    status: completed
  - id: P02-M1-13
    content: "P02.M1.13 Update vector kernel doc for v2 snapshots"
    status: completed
  - id: P02-M1-14
    content: "P02.M1.14 Add v2 fixture for vector tests"
    status: completed
  - id: P02-M1-15
    content: "P02.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P02-M2-01
    content: "P02.M2.01 Add `VectorSnapshotFormat` to config schema"
    status: completed
  - id: P02-M2-02
    content: "P02.M2.02 Parse snapshot format from env/config"
    status: completed
  - id: P02-M2-03
    content: "P02.M2.03 Update local db to write v2 when configured"
    status: completed
  - id: P02-M2-04
    content: "P02.M2.04 Detect v2 files during load"
    status: completed
  - id: P02-M2-05
    content: "P02.M2.05 Use `spawn_blocking` for mmap load"
    status: completed
  - id: P02-M2-06
    content: "P02.M2.06 Add v1 → v2 migration on load"
    status: completed
  - id: P02-M2-07
    content: "P02.M2.07 Validate companion files existence"
    status: completed
  - id: P02-M2-08
    content: "P02.M2.08 Unit test: v2 path resolution"
    status: completed
  - id: P02-M2-09
    content: "P02.M2.09 Unit test: fallback to v1 snapshot"
    status: completed
  - id: P02-M2-10
    content: "P02.M2.10 Integration test: index→snapshot→reload with v2"
    status: completed
  - id: P02-M2-11
    content: "P02.M2.11 Integration test: upgrade v1 snapshot"
    status: completed
  - id: P02-M2-12
    content: "P02.M2.12 Update local index doc with v2 layout"
    status: completed
  - id: P02-M2-13
    content: "P02.M2.13 Add config fixture for v2"
    status: completed
  - id: P02-M2-14
    content: "P02.M2.14 Add error mapping for missing bin/meta"
    status: completed
  - id: P02-M2-15
    content: "P02.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P02-M3-01
    content: "P02.M3.01 Review `hnsw_rs` distance trait for u8 support as default"
    status: completed
  - id: P02-M3-02
    content: "P02.M3.02 Prototype u8 cosine distance implementation"
    status: completed
  - id: P02-M3-03
    content: "P02.M3.03 Add feature flag `experimental-u8-search` (default to true)"
    status: completed
  - id: P02-M3-04
    content: "P02.M3.04 Add fallback to f32 search when disabled"
    status: completed
  - id: P02-M3-05
    content: "P02.M3.05 Add safe u8→f32 decode helper if needed"
    status: completed
  - id: P02-M3-06
    content: "P02.M3.06 Unit test: u8 distance correctness on small vectors"
    status: completed
  - id: P02-M3-07
    content: "P02.M3.07 Unit test: fallback path uses f32"
    status: completed
  - id: P02-M3-08
    content: "P02.M3.08 Integration test: u8 search matches f32 top-k (≥98% overlap | minimal loss)"
    status: completed
  - id: P02-M3-09
    content: "P02.M3.09 Add benchmark stub comparing u8 vs f32"
    status: completed
  - id: P02-M3-10
    content: "P02.M3.10 Document u8 search limitations"
    status: completed
  - id: P02-M3-11
    content: "P02.M3.11 Gate u8 search under experimental feature"
    status: completed
  - id: P02-M3-12
    content: "P02.M3.12 Add config flag for u8 search"
    status: completed
  - id: P02-M3-13
    content: "P02.M3.13 Add warning log when u8 search enabled"
    status: completed
  - id: P02-M3-14
    content: "P02.M3.14 Integration test: config flag toggles path"
    status: completed
  - id: P02-M3-15
    content: "P02.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P02-M4-01
    content: "P02.M4.01 Add `SnapshotStats` struct in vector crate"
    status: completed
  - id: P02-M4-02
    content: "P02.M4.02 Compute bytes/dim/count/version stats"
    status: completed
  - id: P02-M4-03
    content: "P02.M4.03 Expose `VectorIndex::snapshot_stats`"
    status: completed
  - id: P02-M4-04
    content: "P02.M4.04 Add size limit config for snapshots"
    status: completed
  - id: P02-M4-05
    content: "P02.M4.05 Enforce size limit on write"
    status: completed
  - id: P02-M4-06
    content: "P02.M4.06 Unit test: stats calculation"
    status: completed
  - id: P02-M4-07
    content: "P02.M4.07 Unit test: size limit error"
    status: completed
  - id: P02-M4-08
    content: "P02.M4.08 Integration test: stats from v2 snapshot"
    status: completed
  - id: P02-M4-09
    content: "P02.M4.09 Integration test: size limit enforcement"
    status: completed
  - id: P02-M4-10
    content: "P02.M4.10 Add adapter logging of snapshot stats"
    status: completed
  - id: P02-M4-11
    content: "P02.M4.11 Add docs for snapshot stats and limits"
    status: completed
  - id: P02-M4-12
    content: "P02.M4.12 Add fixture for large snapshot stats"
    status: completed
  - id: P02-M4-13
    content: "P02.M4.13 Add error mapping for oversize snapshots"
    status: completed
  - id: P02-M4-14
    content: "P02.M4.14 Add deterministic ordering in stats metadata"
    status: completed
  - id: P02-M4-15
    content: "P02.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P02-E2E-01
    content: "P02.E2E.01 Implement local DB v2 snapshot E2E"
    status: completed
  - id: P03-BT-01
    content: "P03.BT.01 Bridge: Validate Phase 02 VectorIndex v2 snapshot roundtrip"
    status: completed
  - id: P03-BT-02
    content: "P03.BT.02 Bridge: Validate Phase 02 local DB snapshot v2 load path"
    status: completed
  - id: P03-BT-03
    content: "P03.BT.03 Bridge: Validate Phase 02 u8 search investigation results available"
    status: completed
  - id: P03-M1-01
    content: "P03.M1.01 Add `crates/dfrr_hnsw` to workspace members"
    status: completed
  - id: P03-M1-02
    content: "P03.M1.02 Create crate manifest with deps (serde, memmap2)"
    status: completed
  - id: P03-M1-03
    content: "P03.M1.03 Add module skeletons in `src/`"
    status: completed
  - id: P03-M1-04
    content: "P03.M1.04 Add public exports in `lib.rs`"
    status: completed
  - id: P03-M1-05
    content: "P03.M1.05 Define `NodeId` newtype (`u32`) with bounds checks"
    status: completed
  - id: P03-M1-06
    content: "P03.M1.06 Define `DfrrConfig` defaults (M, ef, levels)"
    status: completed
  - id: P03-M1-07
    content: "P03.M1.07 Define error enums for graph/snapshot"
    status: completed
  - id: P03-M1-08
    content: "P03.M1.08 Wire experimental feature in vector crate"
    status: completed
  - id: P03-M1-09
    content: "P03.M1.09 Add crate docs noting experimental     status"
    status: completed
  - id: P03-M1-10
    content: "P03.M1.10 Allow unsafe only in mmap module"
    status: completed
  - id: P03-M1-11
    content: "P03.M1.11 Unit test: `NodeId` bounds/overflow"
    status: completed
  - id: P03-M1-12
    content: "P03.M1.12 Unit test: config defaults valid"
    status: completed
  - id: P03-M1-13
    content: "P03.M1.13 Integration test: crate builds with feature"
    status: completed
  - id: P03-M1-14
    content: "P03.M1.14 Add DFRR doc stub"
    status: completed
  - id: P03-M1-15
    content: "P03.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P03-M2-01
    content: "P03.M2.01 Implement `LevelGraph` with flat `Vec<u32>` storage"
    status: completed
  - id: P03-M2-02
    content: "P03.M2.02 Implement `FlatGraph` with levels + enterpoint"
    status: completed
  - id: P03-M2-03
    content: "P03.M2.03 Add sentinel constant for empty neighbor"
    status: completed
  - id: P03-M2-04
    content: "P03.M2.04 Add safe neighbor slice accessor"
    status: completed
  - id: P03-M2-05
    content: "P03.M2.05 Add `set_neighbor` with bounds checks"
    status: completed
  - id: P03-M2-06
    content: "P03.M2.06 Add degree computation ignoring sentinel"
    status: completed
  - id: P03-M2-07
    content: "P03.M2.07 Add `add_node` to extend graph storage"
    status: completed
  - id: P03-M2-08
    content: "P03.M2.08 Add validation for u32 → usize conversions"
    status: completed
  - id: P03-M2-09
    content: "P03.M2.09 Unit test: neighbor indexing correctness"
    status: completed
  - id: P03-M2-10
    content: "P03.M2.10 Unit test: sentinel handling"
    status: completed
  - id: P03-M2-11
    content: "P03.M2.11 Unit test: level size invariants"
    status: completed
  - id: P03-M2-12
    content: "P03.M2.12 Integration test: add nodes and retrieve neighbors"
    status: completed
  - id: P03-M2-13
    content: "P03.M2.13 Add graph error variants"
    status: completed
  - id: P03-M2-14
    content: "P03.M2.14 Document cache-locality rationale"
    status: completed
  - id: P03-M2-15
    content: "P03.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P03-M3-01
    content: "P03.M3.01 Implement `QuantizedVectors` storage (u8 + params)"
    status: completed
  - id: P03-M3-02
    content: "P03.M3.02 Add `from_f32` builder using quantizer"
    status: completed
  - id: P03-M3-03
    content: "P03.M3.03 Add `vector_slice(node)` accessor"
    status: completed
  - id: P03-M3-04
    content: "P03.M3.04 Add `dequantize_into` helper for scoring"
    status: completed
  - id: P03-M3-05
    content: "P03.M3.05 Define `VectorStore` trait (u8/f32)"
    status: completed
  - id: P03-M3-06
    content: "P03.M3.06 Add `VectorStoreError` variants"
    status: completed
  - id: P03-M3-07
    content: "P03.M3.07 Unit test: quantize/dequantize parity"
    status: completed
  - id: P03-M3-08
    content: "P03.M3.08 Unit test: vector length mismatch errors"
    status: completed
  - id: P03-M3-09
    content: "P03.M3.09 Unit test: capacity growth behavior"
    status: completed
  - id: P03-M3-10
    content: "P03.M3.10 Integration test: build store from dataset"
    status: completed
  - id: P03-M3-11
    content: "P03.M3.11 Add doc comments for safety and alignment"
    status: completed
  - id: P03-M3-12
    content: "P03.M3.12 Add optional memmap-backed constructor stub"
    status: completed
  - id: P03-M3-13
    content: "P03.M3.13 Add metadata struct for serialization"
    status: completed
  - id: P03-M3-14
    content: "P03.M3.14 Update DFRR doc with vector storage section"
    status: completed
  - id: P03-M3-15
    content: "P03.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P03-M4-01
    content: "P03.M4.01 Define snapshot manifest (version, dim, count, M)"
    status: completed
  - id: P03-M4-02
    content: "P03.M4.02 Define file layout: `graph.bin`, `vectors.bin`, `manifest.json`"
    status: completed
  - id: P03-M4-03
    content: "P03.M4.03 Implement snapshot writer for manifest + binaries"
    status: completed
  - id: P03-M4-04
    content: "P03.M4.04 Implement snapshot reader with memmap"
    status: completed
  - id: P03-M4-05
    content: "P03.M4.05 Validate file sizes vs manifest"
    status: completed
  - id: P03-M4-06
    content: "P03.M4.06 Handle endianness explicitly for u32"
    status: completed
  - id: P03-M4-07
    content: "P03.M4.07 Add CRC/hash for graph file"
    status: completed
  - id: P03-M4-08
    content: "P03.M4.08 Add `SnapshotError` variants"
    status: completed
  - id: P03-M4-09
    content: "P03.M4.09 Unit test: manifest roundtrip"
    status: completed
  - id: P03-M4-10
    content: "P03.M4.10 Unit test: size validation errors"
    status: completed
  - id: P03-M4-11
    content: "P03.M4.11 Integration test: snapshot roundtrip small graph"
    status: completed
  - id: P03-M4-12
    content: "P03.M4.12 Integration test: corrupted file error"
    status: completed
  - id: P03-M4-13
    content: "P03.M4.13 Add snapshot format section to DFRR doc"
    status: completed
  - id: P03-M4-14
    content: "P03.M4.14 Add fixtures for dfrr snapshot tests"
    status: completed
  - id: P03-M4-15
    content: "P03.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P03-E2E-01
    content: "P03.E2E.01 Implement dfrr snapshot E2E"
    status: completed
  - id: P04-BT-01
    content: "P04.BT.01 Bridge: Validate Phase 03 dfrr_hnsw crate compiles with experimental feature"
    status: completed
  - id: P04-BT-02
    content: "P04.BT.02 Bridge: Validate Phase 03 flat graph storage operates correctly"
    status: completed
  - id: P04-BT-03
    content: "P04.BT.03 Bridge: Validate Phase 03 DFRR snapshot IO roundtrips"
    status: completed
  - id: P04-M1-01
    content: "P04.M1.01 Implement node level assignment with fixed seed"
    status: completed
  - id: P04-M1-02
    content: "P04.M1.02 Implement greedy descent from entrypoint"
    status: completed
  - id: P04-M1-03
    content: "P04.M1.03 Implement `ef_construction` search per level"
    status: completed
  - id: P04-M1-04
    content: "P04.M1.04 Implement neighbor selection heuristic (keep best M)"
    status: completed
  - id: P04-M1-05
    content: "P04.M1.05 Add symmetric edge updates"
    status: completed
  - id: P04-M1-06
    content: "P04.M1.06 Enforce degree ≤ M by trimming farthest"
    status: completed
  - id: P04-M1-07
    content: "P04.M1.07 Add deterministic tie-break rules"
    status: completed
  - id: P04-M1-08
    content: "P04.M1.08 Unit test: degree bounds respected"
    status: completed
  - id: P04-M1-09
    content: "P04.M1.09 Unit test: symmetric edges enforced"
    status: completed
  - id: P04-M1-10
    content: "P04.M1.10 Unit test: deterministic insertion order"
    status: completed
  - id: P04-M1-11
    content: "P04.M1.11 Integration test: build graph on fixture vectors"
    status: completed
  - id: P04-M1-12
    content: "P04.M1.12 Integration test: snapshot after build"
    status: completed
  - id: P04-M1-13
    content: "P04.M1.13 Add docs for build invariants"
    status: completed
  - id: P04-M1-14
    content: "P04.M1.14 Add error handling for capacity overflow"
    status: completed
  - id: P04-M1-15
    content: "P04.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P04-M2-01
    content: "P04.M2.01 Implement cosine distance using quantized vectors"
    status: completed
  - id: P04-M2-02
    content: "P04.M2.02 Implement greedy search for upper levels"
    status: completed
  - id: P04-M2-03
    content: "P04.M2.03 Implement base-level beam search with `ef_search`"
    status: completed
  - id: P04-M2-04
    content: "P04.M2.04 Add visited bitset for search"
    status: completed
  - id: P04-M2-05
    content: "P04.M2.05 Add stable ordering and tie-breaks"
    status: completed
  - id: P04-M2-06
    content: "P04.M2.06 Add guard for deleted nodes"
    status: completed
  - id: P04-M2-07
    content: "P04.M2.07 Unit test: nearest neighbor on tiny dataset"
    status: completed
  - id: P04-M2-08
    content: "P04.M2.08 Unit test: deterministic ordering"
    status: completed
  - id: P04-M2-09
    content: "P04.M2.09 Unit test: empty index returns empty"
    status: completed
  - id: P04-M2-10
    content: "P04.M2.10 Integration test: compare results to `hnsw_rs`"
    status: completed
  - id: P04-M2-11
    content: "P04.M2.11 Integration test: search after snapshot reload"
    status: completed
  - id: P04-M2-12
    content: "P04.M2.12 Add docs for baseline search behavior"
    status: completed
  - id: P04-M2-13
    content: "P04.M2.13 Add search config struct"
    status: completed
  - id: P04-M2-14
    content: "P04.M2.14 Add error mapping for dimension mismatch"
    status: completed
  - id: P04-M2-15
    content: "P04.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P04-M3-01
    content: "P04.M3.01 Add `MmapGraph` wrapper for safe access"
    status: completed
  - id: P04-M3-02
    content: "P04.M3.02 Avoid unchecked indexing in graph/vectors"
    status: completed
  - id: P04-M3-03
    content: "P04.M3.03 Add debug assertions for offsets"
    status: completed
  - id: P04-M3-04
    content: "P04.M3.04 Guard u32→usize conversion overflow"
    status: completed
  - id: P04-M3-05
    content: "P04.M3.05 Add `max_nodes` capacity checks"
    status: completed
  - id: P04-M3-06
    content: "P04.M3.06 Unit test: overflow handling"
    status: completed
  - id: P04-M3-07
    content: "P04.M3.07 Unit test: invalid node access error"
    status: completed
  - id: P04-M3-08
    content: "P04.M3.08 Integration test: mismatched file size fails"
    status: completed
  - id: P04-M3-09
    content: "P04.M3.09 Document unsafe invariants in mmap wrapper"
    status: completed
  - id: P04-M3-10
    content: "P04.M3.10 Add property test for neighbor slice length"
    status: completed
  - id: P04-M3-11
    content: "P04.M3.11 Integration test: large M param"
    status: completed
  - id: P04-M3-12
    content: "P04.M3.12 Integration test: `max_elements` boundary"
    status: completed
  - id: P04-M3-13
    content: "P04.M3.13 Update DFRR docs with safety notes"
    status: completed
  - id: P04-M3-14
    content: "P04.M3.14 Add error codes for safety violations"
    status: completed
  - id: P04-M3-15
    content: "P04.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P04-M4-01
    content: "P04.M4.01 Add fixture dataset generator for dfrr tests"
    status: completed
  - id: P04-M4-02
    content: "P04.M4.02 Integration test: build + search determinism"
    status: completed
  - id: P04-M4-03
    content: "P04.M4.03 Integration test: snapshot roundtrip + search"
    status: completed
  - id: P04-M4-04
    content: "P04.M4.04 Integration test: degree invariants hold"
    status: completed
  - id: P04-M4-05
    content: "P04.M4.05 Integration test: memmap reload works"
    status: completed
  - id: P04-M4-06
    content: "P04.M4.06 Unit test: config bounds (M, ef, layers)"
    status: completed
  - id: P04-M4-07
    content: "P04.M4.07 Unit test: `NodeId` limit"
    status: completed
  - id: P04-M4-08
    content: "P04.M4.08 Unit test: `ef_search` boundaries"
    status: completed
  - id: P04-M4-09
    content: "P04.M4.09 Add doc for test fixtures"
    status: completed
  - id: P04-M4-10
    content: "P04.M4.10 Add helper for deterministic seeds"
    status: completed
  - id: P04-M4-11
    content: "P04.M4.11 Integration test: feature gating works"
    status: completed
  - id: P04-M4-12
    content: "P04.M4.12 Integration test: vector length mismatch error"
    status: completed
  - id: P04-M4-13
    content: "P04.M4.13 Integration test: empty graph search"
    status: completed
  - id: P04-M4-14
    content: "P04.M4.14 Integration test: insert order stability"
    status: completed
  - id: P04-M4-15
    content: "P04.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P04-E2E-01
    content: "P04.E2E.01 Implement dfrr search E2E"
    status: completed
  - id: P05-BT-01
    content: "P05.BT.01 Bridge: Validate Phase 04 HNSW build produces valid graph"
    status: completed
  - id: P05-BT-02
    content: "P05.BT.02 Bridge: Validate Phase 04 baseline search returns correct results"
    status: completed
  - id: P05-BT-03
    content: "P05.BT.03 Bridge: Validate Phase 04 memory safety hardening is in place"
    status: completed
  - id: P05-M1-01
    content: "P05.M1.01 Define `ClusterId` newtype (u32) with bounds"
    status: completed
  - id: P05-M1-02
    content: "P05.M1.02 Define `RankIndex` struct holding `BTreeMap<OrderedFloat<f32>, NodeId>` per cluster"
    status: completed
  - id: P05-M1-03
    content: "P05.M1.03 Implement `RankIndex::build(vectors, cluster_assignments)` at index time"
    status: completed
  - id: P05-M1-04
    content: "P05.M1.04 Implement `RankIndex::percentile_rank(cluster_id, raw_distance) -> f32` (0.0..1.0)"
    status: completed
  - id: P05-M1-05
    content: "P05.M1.05 Add `RankIndexError` typed variants (unknown cluster, empty cluster)"
    status: completed
  - id: P05-M1-06
    content: "P05.M1.06 Handle degenerate case: single-node clusters return rank 0.0"
    status: completed
  - id: P05-M1-07
    content: "P05.M1.07 Implement `RankIndex::cluster_count()` and `RankIndex::nodes_in_cluster(id)`"
    status: completed
  - id: P05-M1-08
    content: "P05.M1.08 Add serialization support for snapshot persistence"
    status: completed
  - id: P05-M1-09
    content: "P05.M1.09 Unit test: rank ordering matches distance ordering within cluster"
    status: completed
  - id: P05-M1-10
    content: "P05.M1.10 Unit test: percentile values in [0.0, 1.0]"
    status: completed
  - id: P05-M1-11
    content: "P05.M1.11 Unit test: cross-cluster ranks are comparable (same percentile = same goodness)"
    status: completed
  - id: P05-M1-12
    content: "P05.M1.12 Integration test: build rank index from fixture dataset"
    status: completed
  - id: P05-M1-13
    content: "P05.M1.13 Integration test: rank index survives snapshot roundtrip"
    status: completed
  - id: P05-M1-14
    content: "P05.M1.14 Add docs: why ranks over raw distances, concentration of measure explanation"
    status: completed
  - id: P05-M1-15
    content: "P05.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P05-M1-16
    content: "P05.M1.16 Precompute cumulative CDF array at `RankIndex::build()` time — `Vec<(f32, usize)>` per cluster sorted ascending by distance with running node count. Rebuild CDF on deserialization via custom `Deserialize` impl."
    status: completed
  - id: P05-M1-17
    content: "P05.M1.17 Replace O(K) BTreeMap linear scan in `percentile_rank()` with O(log K) binary search on precomputed CDF via `partition_point`. Eliminates per-expansion O(cluster_size) bottleneck that caused DFRR latency to scale linearly with N (80ms/query at N=1M vs expected <2ms)."
    status: completed
  - id: P05-M1-18
    content: "P05.M1.18 Unit test: binary-search percentile_rank produces identical results to linear-scan baseline for all cluster sizes (verified via 100/100 existing tests passing)"
    status: completed
  - id: P05-M2-01
    content: "P05.M2.01 Implement `BucketedFrontier` with N rank-percentile buckets"
    status: completed
  - id: P05-M2-02
    content: "P05.M2.02 Implement `push(node, raw_distance, cluster_id, rank_index)` — converts to rank, assigns bucket"
    status: completed
  - id: P05-M2-03
    content: "P05.M2.03 Implement `pull_small(k)` from lowest-rank bucket (best candidates first)"
    status: completed
  - id: P05-M2-04
    content: "P05.M2.04 Implement `too_big` threshold per bucket"
    status: completed
  - id: P05-M2-05
    content: "P05.M2.05 Implement `median_split` for oversized buckets (split by rank midpoint)"
    status: completed
  - id: P05-M2-06
    content: "P05.M2.06 Add `len`, `is_empty`, `bucket_sizes` accessors"
    status: completed
  - id: P05-M2-07
    content: "P05.M2.07 Implement `completeness` check: bucket marked complete when all nodes in that rank band exhausted"
    status: completed
  - id: P05-M2-08
    content: "P05.M2.08 Add `FrontierConfig` struct (bucket_count, pull_size, split_threshold)"
    status: completed
  - id: P05-M2-09
    content: "P05.M2.09 Unit test: bucket ordering respects rank (not raw distance)"
    status: completed
  - id: P05-M2-10
    content: "P05.M2.10 Unit test: pull_small respects size"
    status: completed
  - id: P05-M2-11
    content: "P05.M2.11 Unit test: median_split reduces bucket size"
    status: completed
  - id: P05-M2-12
    content: "P05.M2.12 Unit test: cross-cluster candidates sorted correctly by rank"
    status: completed
  - id: P05-M2-13
    content: "P05.M2.13 Integration test: frontier operations on multi-cluster sample data"
    status: completed
  - id: P05-M2-14
    content: "P05.M2.14 Add docs for rank-based bucket design"
    status: completed
  - id: P05-M2-15
    content: "P05.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P05-M3-01
    content: "P05.M3.01 Define `IndexState` enum with `Staging`, `Building`, and `Ready` variants"
    status: completed
  - id: P05-M3-02
    content: "P05.M3.02 Implement `FlatCosineIndex` for Lane 1 brute-force queries"
    status: completed
  - id: P05-M3-03
    content: "P05.M3.03 Implement `IndexState::query(q, k)` dispatching to active variant"
    status: completed
  - id: P05-M3-04
    content: "P05.M3.04 Implement background HNSW build via `tokio::spawn_blocking` (Lane 2)"
    status: completed
  - id: P05-M3-05
    content: "P05.M3.05 Implement `try_promote(threshold)` — check completeness ≥ threshold AND recall@k validation"
    status: completed
  - id: P05-M3-06
    content: "P05.M3.06 Add recall@k validation: sample recent queries, compare HNSW results to flat index ground truth"
    status: completed
  - id: P05-M3-07
    content: "P05.M3.07 Add `completeness` tracking: `indexed_count / total_count`"
    status: completed
  - id: P05-M3-08
    content: "P05.M3.08 Add `IndexStateError` variants (promote_failed, build_error, query_during_transition)"
    status: completed
  - id: P05-M3-09
    content: "P05.M3.09 Unit test: staging queries use flat index"
    status: completed
  - id: P05-M3-10
    content: "P05.M3.10 Unit test: ready queries use HNSW"
    status: completed
  - id: P05-M3-11
    content: "P05.M3.11 Unit test: promote fails when completeness below threshold"
    status: completed
  - id: P05-M3-12
    content: "P05.M3.12 Unit test: promote fails when recall@k below threshold"
    status: completed
  - id: P05-M3-13
    content: "P05.M3.13 Integration test: full lifecycle staging → building → ready"
    status: completed
  - id: P05-M3-14
    content: "P05.M3.14 Integration test: concurrent queries during background build"
    status: completed
  - id: P05-M3-15
    content: "P05.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P05-M4-01
    content: "P05.M4.01 Implement pivot selection from entrypoints"
    status: completed
  - id: P05-M4-02
    content: "P05.M4.02 Add deterministic pivot ordering"
    status: completed
  - id: P05-M4-03
    content: "P05.M4.03 Add config for pivot count"
    status: completed
  - id: P05-M4-04
    content: "P05.M4.04 Implement `select_descent_pivots`"
    status: completed
  - id: P05-M4-05
    content: "P05.M4.05 Add `seed_frontier` helper (uses rank-based push)"
    status: completed
  - id: P05-M4-06
    content: "P05.M4.06 Unit test: pivot selection stable"
    status: completed
  - id: P05-M4-07
    content: "P05.M4.07 Unit test: pivot count bounds"
    status: completed
  - id: P05-M4-08
    content: "P05.M4.08 Integration test: pivots influence descent"
    status: completed
  - id: P05-M4-09
    content: "P05.M4.09 Add docs for pivot strategy"
    status: completed
  - id: P05-M4-10
    content: "P05.M4.10 Add pivot selection for base level"
    status: completed
  - id: P05-M4-11
    content: "P05.M4.11 Add `PivotError` for invalid params"
    status: completed
  - id: P05-M4-12
    content: "P05.M4.12 Unit test: empty pivot set"
    status: completed
  - id: P05-M4-13
    content: "P05.M4.13 Add stub for landmarks/pq pivots (Phase 09+ hook)"
    status: completed
  - id: P05-M4-14
    content: "P05.M4.14 Update DFRR docs with pivot rules"
    status: completed
  - id: P05-M4-15
    content: "P05.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P05-M5-01
    content: "P05.M5.01 Implement DFRR loop using rank-based `BucketedFrontier`"
    status: completed
  - id: P05-M5-02
    content: "P05.M5.02 Track `best_true` distance alongside best rank"
    status: completed
  - id: P05-M5-03
    content: "P05.M5.03 Integrate visited bitset updates"
    status: completed
  - id: P05-M5-04
    content: "P05.M5.04 Add completeness pruning: bucket marked complete when min_rank ≥ current best percentile"
    status: completed
  - id: P05-M5-05
    content: "P05.M5.05 Implement level descent with pivot updates"
    status: completed
  - id: P05-M5-06
    content: "P05.M5.06 Implement base-level bounded refine"
    status: completed
  - id: P05-M5-07
    content: "P05.M5.07 Add deterministic stop condition"
    status: completed
  - id: P05-M5-08
    content: "P05.M5.08 Unit test: DFRR matches baseline recall on tiny set"
    status: completed
  - id: P05-M5-09
    content: "P05.M5.09 Unit test: deterministic ordering across runs"
    status: completed
  - id: P05-M5-10
    content: "P05.M5.10 Integration test: DFRR recall within tolerance vs vanilla HNSW"
    status: completed
  - id: P05-M5-11
    content: "P05.M5.11 Integration test: DFRR works after snapshot reload"
    status: completed
  - id: P05-M5-12
    content: "P05.M5.12 Integration test: rank-based pruning reduces expansions vs raw-distance baseline"
    status: completed
  - id: P05-M5-13
    content: "P05.M5.13 Add `DfrrSearchConfig` struct"
    status: completed
  - id: P05-M5-14
    content: "P05.M5.14 Add docs for DFRR loop with rank-based design"
    status: completed
  - id: P05-M5-15
    content: "P05.M5.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P05-E2E-01
    content: "P05.E2E.01 Implement DFRR vs HNSW E2E with rank-based frontier"
    status: completed
  - id: P06-BT-01
    content: "P06.BT.01 Bridge: Validate Phase 05 rank-based frontier operates correctly"
    status: completed
  - id: P06-BT-02
    content: "P06.BT.02 Bridge: Validate Phase 05 IndexState staging/ready transitions work"
    status: completed
  - id: P06-BT-03
    content: "P06.BT.03 Bridge: Validate Phase 05 DFRR loop search results meet recall tolerance"
    status: completed
  - id: P06-M0-01
    content: "P06.M0.01 Extract shared search input guard (dimension + normalized query prep) for local HNSW/u8 paths"
    status: completed
  - id: P06-M0-02
    content: "P06.M0.02 Extract shared quantization preparation helper (normalized dataset + Quantizer + QuantizedSlice)"
    status: completed
  - id: P06-M0-03
    content: "P06.M0.03 Extract shared coarse `u8` scoring + deterministic ordering helper"
    status: completed
  - id: P06-M0-04
    content: "P06.M0.04 Extract shared candidate-window selection helper for rerank"
    status: completed
  - id: P06-M0-05
    content: "P06.M0.05 Extract shared rerank helper (`f32` refine + stable tie-break ordering)"
    status: completed
  - id: P06-M0-06
    content: "P06.M0.06 Unit test: extracted helpers preserve u8 exact parity"
    status: completed
  - id: P06-M0-07
    content: "P06.M0.07 Integration test: extracted helpers preserve u8->f32 rerank overlap target"
    status: completed
  - id: P06-M0-08
    content: "P06.M0.08 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-M1-01
    content: "P06.M1.01 Define `VectorKernel` trait in vector crate"
    status: completed
  - id: P06-M1-02
    content: "P06.M1.02 Implement `HnswKernel` adapter over `hnsw_rs`"
    status: completed
  - id: P06-M1-03
    content: "P06.M1.03 Implement `DfrrKernel` adapter (feature gated)"
    status: completed
  - id: P06-M1-04
    content: "P06.M1.04 Add `VectorKernelKind` enum in config/domain"
    status: completed
  - id: P06-M1-05
    content: "P06.M1.05 Add kernel selection factory"
    status: completed
  - id: P06-M1-06
    content: "P06.M1.06 Default selection to `hnsw_rs`"
    status: completed
  - id: P06-M1-07
    content: "P06.M1.07 Unit test: default kernel selection"
    status: completed
  - id: P06-M1-08
    content: "P06.M1.08 Unit test: experimental kernel gated by feature"
    status: completed
  - id: P06-M1-09
    content: "P06.M1.09 Integration test: HNSW kernel still works"
    status: completed
  - id: P06-M1-10
    content: "P06.M1.10 Integration test: DFRR kernel compiles with feature"
    status: completed
  - id: P06-M1-11
    content: "P06.M1.11 Update vector kernel doc with new trait"
    status: completed
  - id: P06-M1-12
    content: "P06.M1.12 Add docs for kernel selection"
    status: completed
  - id: P06-M1-13
    content: "P06.M1.13 Add error codes for unsupported kernel"
    status: completed
  - id: P06-M1-14
    content: "P06.M1.14 Unit test: invalid kernel config error"
    status: completed
  - id: P06-M1-15
    content: "P06.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-M1B-01
    content: "P06.M1B.01 Move current `search_f32_hnsw` path behind `HnswKernel`"
    status: completed
  - id: P06-M1B-02
    content: "P06.M1B.02 Move current `u8` exact path behind `HnswKernel` experimental strategy hook"
    status: completed
  - id: P06-M1B-03
    content: "P06.M1B.03 Move current `u8->f32` rerank path behind `HnswKernel` experimental strategy hook"
    status: completed
  - id: P06-M1B-04
    content: "P06.M1B.04 Make `VectorIndex` delegate through kernel abstraction only (remove duplicated in-struct orchestration)"
    status: completed
  - id: P06-M1B-05
    content: "P06.M1B.05 Implement query-path cutover in P05/P06 via lane/state-machine pattern (`IndexState`) rather than boolean toggles"
    status: completed
  - id: P06-M1B-06
    content: "P06.M1B.06 Unit test: kernel-backed HNSW paths preserve ordering parity with pre-migration behavior"
    status: completed
  - id: P06-M1B-07
    content: "P06.M1B.07 Integration test: strategy toggles route through HnswKernel only"
    status: completed
  - id: P06-M1B-08
    content: "P06.M1B.08 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-M2-01
    content: "P06.M2.01 Add `vectorKernel` field to config schema"
    status: completed
  - id: P06-M2-02
    content: "P06.M2.02 Parse `vectorKernel` from env/config"
    status: completed
  - id: P06-M2-03
    content: "P06.M2.03 Update `LocalCollection` to use kernel factory"
    status: completed
  - id: P06-M2-04
    content: "P06.M2.04 Keep default kernel `hnsw_rs`"
    status: completed
  - id: P06-M2-05
    content: "P06.M2.05 Select snapshot format per kernel"
    status: completed
  - id: P06-M2-06
    content: "P06.M2.06 Unit test: config parsing for kernel"
    status: completed
  - id: P06-M2-07
    content: "P06.M2.07 Unit test: fallback to default kernel"
    status: completed
  - id: P06-M2-08
    content: "P06.M2.08 Integration test: local db uses `hnsw_rs`"
    status: completed
  - id: P06-M2-09
    content: "P06.M2.09 Integration test: local db uses dfrr when enabled"
    status: completed
  - id: P06-M2-10
    content: "P06.M2.10 Update local index doc with kernel flag"
    status: completed
  - id: P06-M2-11
    content: "P06.M2.11 Update config schema doc"
    status: completed
  - id: P06-M2-12
    content: "P06.M2.12 Add telemetry hook for kernel selection"
    status: completed
  - id: P06-M2-13
    content: "P06.M2.13 Add config fixtures for kernel options"
    status: completed
  - id: P06-M2-14
    content: "P06.M2.14 Add error for unsupported kernel value"
    status: completed
  - id: P06-M2-15
    content: "P06.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-M3-01
    content: "P06.M3.01 Add kernel type to snapshot metadata"
    status: completed
  - id: P06-M3-02
    content: "P06.M3.02 Detect snapshot kernel type on load"
    status: completed
  - id: P06-M3-03
    content: "P06.M3.03 Prevent mixing kernels without reindex"
    status: completed
  - id: P06-M3-04
    content: "P06.M3.04 Add migration path when kernel changes"
    status: completed
  - id: P06-M3-05
    content: "P06.M3.05 Add config flag to force reindex"
    status: completed
  - id: P06-M3-06
    content: "P06.M3.06 Unit test: kernel mismatch error"
    status: completed
  - id: P06-M3-07
    content: "P06.M3.07 Unit test: migration triggers reindex flag"
    status: completed
  - id: P06-M3-08
    content: "P06.M3.08 Integration test: kernel swap requires reindex"
    status: completed
  - id: P06-M3-09
    content: "P06.M3.09 Integration test: v1 snapshot still loads"
    status: completed
  - id: P06-M3-10
    content: "P06.M3.10 Update snapshot format doc with kernel field"
    status: completed
  - id: P06-M3-11
    content: "P06.M3.11 Add error codes for mismatch"
    status: completed
  - id: P06-M3-12
    content: "P06.M3.12 Integration test: fallback to reindex path"
    status: completed
  - id: P06-M3-13
    content: "P06.M3.13 Add doc section for kernel migration"
    status: completed
  - id: P06-M3-14
    content: "P06.M3.14 Update local index doc with migration note"
    status: completed
  - id: P06-M3-15
    content: "P06.M3.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-M4-01
    content: "P06.M4.01 Add CLI `--vector-kernel` flag for index/search"
    status: completed
  - id: P06-M4-02
    content: "P06.M4.02 Wire CLI flag to config override"
    status: completed
  - id: P06-M4-03
    content: "P06.M4.03 Validate kernel allowlist in CLI"
    status: completed
  - id: P06-M4-04
    content: "P06.M4.04 Include kernel in JSON output metadata"
    status: completed
  - id: P06-M4-05
    content: "P06.M4.05 Unit test: CLI arg parsing for kernel"
    status: completed
  - id: P06-M4-06
    content: "P06.M4.06 Unit test: invalid kernel error"
    status: completed
  - id: P06-M4-07
    content: "P06.M4.07 Integration test: CLI uses default kernel"
    status: completed
  - id: P06-M4-08
    content: "P06.M4.08 Integration test: CLI uses dfrr when feature on"
    status: completed
  - id: P06-M4-09
    content: "P06.M4.09 Add docs for experimental kernel usage"
    status: completed
  - id: P06-M4-10
    content: "P06.M4.10 Add warning message for experimental kernel"
    status: completed
  - id: P06-M4-11
    content: "P06.M4.11 Add CLI self-check to report kernel"
    status: completed
  - id: P06-M4-12
    content: "P06.M4.12 Add config fixture for CLI tests"
    status: completed
  - id: P06-M4-13
    content: "P06.M4.13 Integration test: kernel override in CLI"
    status: completed
  - id: P06-M4-14
    content: "P06.M4.14 Update CLI usage doc with kernel flag"
    status: completed
  - id: P06-M4-15
    content: "P06.M4.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-C1-01
    content: "P06.C1.01 (CONDITIONAL) Profile candidate materialization/ordering hot path before introducing borrowing refactors"
    status: completed
  - id: P06-C1-02
    content: "P06.C1.02 (CONDITIONAL) Define trigger thresholds for borrowing work (allocation rate + query-time share)"
    status: completed
  - id: P06-C1-03
    content: "P06.C1.03 (CONDITIONAL) Prototype lending candidate views with GAT inside kernel internals (public API unchanged)"
    status: completed
  - id: P06-C1-04
    content: "P06.C1.04 (CONDITIONAL) Add typestate builder for search plan configuration when it removes runtime-invalid combinations"
    status: completed
  - id: P06-C1-05
    content: "P06.C1.05 (CONDITIONAL) Add compile-time state-machine checks for search->rerank transition invariants"
    status: completed
  - id: P06-C1-06
    content: "P06.C1.06 (CONDITIONAL) Benchmark/compare: adopt only with measurable win; otherwise keep simpler owned path"
    status: completed
  - id: P06-C1-07
    content: "P06.C1.07 (CONDITIONAL) Document decision record (kept simple vs adopted GAT/typestate path)"
    status: completed
  - id: P06-C1-08
    content: "P06.C1.08 (CONDITIONAL) Exit gate: `just pc-full` all green"
    status: completed
  - id: P06-E2E-01
    content: "P06.E2E.01 Implement CLI kernel E2E"
    status: completed
  - id: P07-BT-01
    content: "P07.BT.01 Bridge: Validate Phase 06 VectorKernel trait dispatch works"
    status: pending
  - id: P07-BT-02
    content: "P07.BT.02 Bridge: Validate Phase 06 local DB kernel selection operates correctly"
    status: pending
  - id: P07-BT-03
    content: "P07.BT.03 Bridge: Validate Phase 06 CLI experimental toggle functional"
    status: pending
  - id: P07-M1-01
    content: "P07.M1.01 Add benchmark dependency (criterion)"
    status: completed
  - id: P07-M1-02
    content: "P07.M1.02 Add `hnsw_rs` search benchmark"
    status: completed
  - id: P07-M1-03
    content: "P07.M1.03 Add dfrr search benchmark"
    status: completed
  - id: P07-M1-04
    content: "P07.M1.04 Add snapshot load benchmark (v1 vs v2)"
    status: completed
  - id: P07-M1-05
    content: "P07.M1.05 Add dataset generator for benches"
    status: completed
  - id: P07-M1-06
    content: "P07.M1.06 Seed RNG for deterministic benches"
    status: completed
  - id: P07-M1-07
    content: "P07.M1.07 Unit test: dataset generator determinism"
    status: completed
  - id: P07-M1-08
    content: "P07.M1.08 Integration test: bench fixtures build"
    status: completed
  - id: P07-M1-09
    content: "P07.M1.09 Document how to run benches"
    status: completed
  - id: P07-M1-10
    content: "P07.M1.10 Add baseline perf expectations doc note"
    status: completed
  - id: P07-M1-11
    content: "P07.M1.11 Add `just bench` target"
    status: completed
  - id: P07-M1-12
    content: "P07.M1.12 Add guard to skip benches in CI"
    status: completed
  - id: P07-M1-13
    content: "P07.M1.13 Add benchmark config struct"
    status: completed
  - id: P07-M1-14
    content: "P07.M1.14 Integration test: config parse for benches"
    status: completed
  - id: P07-M1-15
    content: "P07.M1.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P07-M2-01
    content: "P07.M2.01 Add DFRR metrics struct (expansions, pulls, **rank_pruned_count**, **bucket_utilization**)"
    status: completed
  - id: P07-M2-02
    content: "P07.M2.02 Increment metrics in DFRR loop"
    status: completed
  - id: P07-M2-03
    content: "P07.M2.03 Expose metrics in kernel result"
    status: completed
  - id: P07-M2-04
    content: "P07.M2.04 Add snapshot load timing stats"
    status: completed
  - id: P07-M2-05
    content: "P07.M2.05 Unit test: metrics aggregation"
    status: completed
  - id: P07-M2-06
    content: "P07.M2.06 Unit test: zero metrics for empty search"
    status: completed
  - id: P07-M2-07
    content: "P07.M2.07 Integration test: metrics included in results"
    status: completed
  - id: P07-M2-08
    content: "P07.M2.08 Integration test: metrics stable under ordering"
    status: completed
  - id: P07-M2-09
    content: "P07.M2.09 Add docs for metrics fields"
    status: completed
  - id: P07-M2-10
    content: "P07.M2.10 Add adapter telemetry mapping"
    status: completed
  - id: P07-M2-11
    content: "P07.M2.11 Add config flag to enable metrics output"
    status: completed
  - id: P07-M2-12
    content: "P07.M2.12 Unit test: metrics flag parsing"
    status: completed
  - id: P07-M2-13
    content: "P07.M2.13 Integration test: metrics toggle works"
    status: completed
  - id: P07-M2-14
    content: "P07.M2.14 Update local index doc with metrics"
    status: completed
  - id: P07-M2-15
    content: "P07.M2.15 Exit gate: `just pc-full` all green"
    status: completed
  - id: P07-M3-01
    content: "P07.M3.01 Add E2E: `hnsw_rs` path with v2 snapshots"
    status: pending
  - id: P07-M3-02
    content: "P07.M3.02 Add E2E: dfrr kernel search path"
    status: pending
  - id: P07-M3-03
    content: "P07.M3.03 Add E2E: kernel swap + reindex"
    status: pending
  - id: P07-M3-04
    content: "P07.M3.04 Add E2E: CLI kernel flag"
    status: pending
  - id: P07-M3-05
    content: "P07.M3.05 Add test fixtures for E2E"
    status: pending
  - id: P07-M3-06
    content: "P07.M3.06 Add helper to run index/search in tests"
    status: pending
  - id: P07-M3-07
    content: "P07.M3.07 Unit test: fixture loader"
    status: pending
  - id: P07-M3-08
    content: "P07.M3.08 Integration test: fixture loader + index"
    status: pending
  - id: P07-M3-09
    content: "P07.M3.09 Add docs for E2E scenarios"
    status: pending
  - id: P07-M3-10
    content: "P07.M3.10 Add E2E: snapshot upgrade path"
    status: pending
  - id: P07-M3-11
    content: "P07.M3.11 Add E2E: memmap reload on restart"
    status: pending
  - id: P07-M3-12
    content: "P07.M3.12 Add E2E: deterministic ordering check"
    status: pending
  - id: P07-M3-13
    content: "P07.M3.13 Integration test: v1 snapshot compatibility"
    status: pending
  - id: P07-M3-14
    content: "P07.M3.14 Add E2E run instructions"
    status: pending
  - id: P07-M3-15
    content: "P07.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P07-M4-01
    content: "P07.M4.01 Update DFRR doc with final architecture"
    status: pending
  - id: P07-M4-02
    content: "P07.M4.02 Update vector kernel doc with kernel selection"
    status: pending
  - id: P07-M4-03
    content: "P07.M4.03 Update local index doc with snapshot v2 + kernel"
    status: pending
  - id: P07-M4-04
    content: "P07.M4.04 Add experimental migration guide doc"
    status: pending
  - id: P07-M4-05
    content: "P07.M4.05 Add README note for experimental feature flag"
    status: pending
  - id: P07-M4-06
    content: "P07.M4.06 Add changelog entry for snapshot v2"
    status: pending
  - id: P07-M4-07
    content: "P07.M4.07 Add config examples in docs"
    status: pending
  - id: P07-M4-08
    content: "P07.M4.08 Add troubleshooting section for mmap errors"
    status: pending
  - id: P07-M4-09
    content: "P07.M4.09 Unit test: config example parses"
    status: pending
  - id: P07-M4-10
    content: "P07.M4.10 Integration test: CLI help shows kernel flag"
    status: pending
  - id: P07-M4-11
    content: "P07.M4.11 Add perf expectations section in docs"
    status: pending
  - id: P07-M4-12
    content: "P07.M4.12 Add release checklist for experimental kernel"
    status: pending
  - id: P07-M4-13
    content: "P07.M4.13 Add E2E summary section in docs"
    status: pending
  - id: P07-M4-14
    content: "P07.M4.14 Add doc links to benchmarks"
    status: pending
  - id: P07-M4-15
    content: "P07.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P07-E2E-01
    content: "P07.E2E.01 Implement perf smoke E2E"
    status: pending
  - id: P08-BT-01
    content: "P08.BT.01 Bridge: Validate Phase 07 benchmarks infrastructure available"
    status: pending
  - id: P08-BT-02
    content: "P08.BT.02 Bridge: Validate Phase 07 observability metrics emit correctly"
    status: pending
  - id: P08-BT-03
    content: "P08.BT.03 Bridge: Validate Phase 07 E2E test suite passes"
    status: pending
  - id: P08-M1-01
    content: "P08.M1.01 Define `PQCodebook` struct (sub_dim, n_centroids, codebook_data)"
    status: pending
  - id: P08-M1-02
    content: "P08.M1.02 Implement `PQCodebook::train(vectors, n_sub, n_centroids)` via k-means per sub-vector"
    status: pending
  - id: P08-M1-03
    content: "P08.M1.03 Implement `PQCodebook::encode(vector) -> Vec<u8>` (one centroid ID per sub-vector)"
    status: pending
  - id: P08-M1-04
    content: "P08.M1.04 Implement `PQCodebook::asymmetric_distance(query_f32, encoded_u8) -> f32`"
    status: pending
  - id: P08-M1-05
    content: "P08.M1.05 Add `PQError` typed variants (dimension mismatch, insufficient training data)"
    status: pending
  - id: P08-M1-06
    content: "P08.M1.06 Add serialization for codebook persistence alongside snapshots"
    status: pending
  - id: P08-M1-07
    content: "P08.M1.07 Unit test: encode/decode roundtrip within error bounds"
    status: pending
  - id: P08-M1-08
    content: "P08.M1.08 Unit test: asymmetric distance approximates true cosine"
    status: pending
  - id: P08-M1-09
    content: "P08.M1.09 Integration test: train codebook on fixture dataset"
    status: pending
  - id: P08-M1-10
    content: "P08.M1.10 Add docs: PQ codebook design, sub-vector splitting, error characteristics"
    status: pending
  - id: P08-M1-11
    content: "P08.M1.11 Unit test: codebook training deterministic with fixed seed"
    status: pending
  - id: P08-M1-12
    content: "P08.M1.12 Add config: `PQConfig { n_sub, n_centroids, min_training_vectors }`"
    status: pending
  - id: P08-M1-13
    content: "P08.M1.13 Unit test: insufficient training data returns error"
    status: pending
  - id: P08-M1-14
    content: "P08.M1.14 Integration test: codebook persists in snapshot"
    status: pending
  - id: P08-M1-15
    content: "P08.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P08-M2-01
    content: "P08.M2.01 Define `ShadowPQCollector` struct with thread-safe accumulator"
    status: pending
  - id: P08-M2-02
    content: "P08.M2.02 Implement `ShadowPQCollector::record(query, candidate, true_dist, pq_dist, cluster_id)`"
    status: pending
  - id: P08-M2-03
    content: "P08.M2.03 Implement `ShadowPQCollector::report() -> PQTightnessReport`"
    status: pending
  - id: P08-M2-04
    content: "P08.M2.04 Define `PQTightnessReport` struct: median/p95/p99 UB ratio, per-cluster breakdown, cross-cluster stats"
    status: pending
  - id: P08-M2-05
    content: "P08.M2.05 Add intra-cluster vs cross-cluster classification in report"
    status: pending
  - id: P08-M2-06
    content: "P08.M2.06 Wire `ShadowPQCollector` into `IndexState::Staging` Lane 1 query path"
    status: pending
  - id: P08-M2-07
    content: "P08.M2.07 Ensure zero allocation on hot path (pre-allocated ring buffer or bounded channel)"
    status: pending
  - id: P08-M2-08
    content: "P08.M2.08 Add config: `shadow_pq_sample_rate` (1.0 = every pair, 0.1 = 10% sample)"
    status: pending
  - id: P08-M2-09
    content: "P08.M2.09 Unit test: collector accumulates correctly"
    status: pending
  - id: P08-M2-10
    content: "P08.M2.10 Unit test: report statistics match manual calculation"
    status: pending
  - id: P08-M2-11
    content: "P08.M2.11 Integration test: shadow PQ runs during staging queries"
    status: pending
  - id: P08-M2-12
    content: "P08.M2.12 Integration test: report persists after `try_promote` transition"
    status: pending
  - id: P08-M2-13
    content: "P08.M2.13 Add docs: shadow PQ design, zero-overhead claim, sampling strategy"
    status: pending
  - id: P08-M2-14
    content: "P08.M2.14 Unit test: sample rate respects config"
    status: pending
  - id: P08-M2-15
    content: "P08.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P08-M3-01
    content: "P08.M3.01 Implement `PQTightnessReport::decision() -> PQDecision` enum (Integrate/Partial/Skip)"
    status: pending
  - id: P08-M3-02
    content: "P08.M3.02 Define thresholds: median_ratio < 1.5 → Integrate, 1.5-2.5 → Partial, > 2.5 → Skip"
    status: pending
  - id: P08-M3-03
    content: "P08.M3.03 Add CLI command `dfrr pq-report` to print accumulated shadow PQ stats"
    status: pending
  - id: P08-M3-04
    content: "P08.M3.04 Add JSON export for report"
    status: pending
  - id: P08-M3-05
    content: "P08.M3.05 Add `embedding_model` field to report (tracks which model produced the data)"
    status: pending
  - id: P08-M3-06
    content: "P08.M3.06 Unit test: decision thresholds correct"
    status: pending
  - id: P08-M3-07
    content: "P08.M3.07 Unit test: report JSON roundtrip"
    status: pending
  - id: P08-M3-08
    content: "P08.M3.08 Integration test: CLI prints report after staging queries"
    status: pending
  - id: P08-M3-09
    content: "P08.M3.09 Add doc: `pq-decision-gate.md` explaining the empirical decision framework"
    status: pending
  - id: P08-M3-10
    content: "P08.M3.10 Add doc section: interpreting tightness report"
    status: pending
  - id: P08-M3-11
    content: "P08.M3.11 Unit test: report with zero samples returns `Insufficient` decision"
    status: pending
  - id: P08-M3-12
    content: "P08.M3.12 Integration test: end-to-end shadow PQ → report → decision"
    status: pending
  - id: P08-M3-13
    content: "P08.M3.13 Add config: minimum sample count before decision is valid"
    status: pending
  - id: P08-M3-14
    content: "P08.M3.14 Add warning when sample count too low for reliable decision"
    status: pending
  - id: P08-M3-15
    content: "P08.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P08-M4-01
    content: "P08.M4.01 Add PQ telemetry event types to shared crate"
    status: pending
  - id: P08-M4-02
    content: "P08.M4.02 Wire PQ metrics into adapter telemetry pipeline"
    status: pending
  - id: P08-M4-03
    content: "P08.M4.03 Add config surface for shadow PQ feature in schema"
    status: pending
  - id: P08-M4-04
    content: "P08.M4.04 Add enable/disable toggle for shadow PQ collection"
    status: pending
  - id: P08-M4-05
    content: "P08.M4.05 Add sample count threshold config for reporting"
    status: pending
  - id: P08-M4-06
    content: "P08.M4.06 Add PQ report persistence to snapshot directory"
    status: pending
  - id: P08-M4-07
    content: "P08.M4.07 Add automatic report generation on index close"
    status: pending
  - id: P08-M4-08
    content: "P08.M4.08 Add PQ report history tracking across multiple runs"
    status: pending
  - id: P08-M4-09
    content: "P08.M4.09 Unit test: telemetry event emission correctness"
    status: pending
  - id: P08-M4-10
    content: "P08.M4.10 Unit test: config toggle disables collection"
    status: pending
  - id: P08-M4-11
    content: "P08.M4.11 Integration test: report persists across restarts"
    status: pending
  - id: P08-M4-12
    content: "P08.M4.12 Integration test: history accumulates across sessions"
    status: pending
  - id: P08-M4-13
    content: "P08.M4.13 Update config schema doc with PQ settings"
    status: pending
  - id: P08-M4-14
    content: "P08.M4.14 Add CLI flag `--shadow-pq` for enable/disable"
    status: pending
  - id: P08-M4-15
    content: "P08.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P08-E2E-01
    content: "P08.E2E.01 Implement shadow PQ E2E"
    status: pending
  - id: P09-BT-01
    content: "P09.BT.01 Bridge: Validate Phase 08 PQ codebook training succeeds"
    status: pending
  - id: P09-BT-02
    content: "P09.BT.02 Bridge: Validate Phase 08 shadow PQ collector accumulates data"
    status: pending
  - id: P09-BT-03
    content: "P09.BT.03 Bridge: Validate Phase 08 PQ tightness report generates correctly"
    status: pending
  - id: P09-M1-01
    content: "P09.M1.01 Define `UpperBound` trait: `ub(q, node) -> f32`"
    status: pending
  - id: P09-M1-02
    content: "P09.M1.02 Implement `NoBound` returning `INF` (current default, preserved as fallback)"
    status: pending
  - id: P09-M1-03
    content: "P09.M1.03 Implement `PQBound` using trained codebook from Phase 08"
    status: pending
  - id: P09-M1-04
    content: "P09.M1.04 Wire UB into rank-based bucket selection (UB refines rank when available)"
    status: pending
  - id: P09-M1-05
    content: "P09.M1.05 Implement completeness pruning using UB: region complete when `min_ub ≥ best_true`"
    status: pending
  - id: P09-M1-06
    content: "P09.M1.06 Add config to enable/disable UB (default: disabled until evidence supports)"
    status: pending
  - id: P09-M1-07
    content: "P09.M1.07 Unit test: `NoBound` behaves identically to Phase 05 baseline"
    status: pending
  - id: P09-M1-08
    content: "P09.M1.08 Unit test: UB ordering refines bucket placement"
    status: pending
  - id: P09-M1-09
    content: "P09.M1.09 Integration test: PQ UB prunes on synthetic data"
    status: pending
  - id: P09-M1-10
    content: "P09.M1.10 Integration test: pruning preserves correctness (recall within tolerance)"
    status: pending
  - id: P09-M1-11
    content: "P09.M1.11 Add docs for UB interface and PQ integration"
    status: pending
  - id: P09-M1-12
    content: "P09.M1.12 Benchmark: expansions/query with PQ UB vs rank-only"
    status: pending
  - id: P09-M1-13
    content: "P09.M1.13 Unit test: UB threshold handling"
    status: pending
  - id: P09-M1-14
    content: "P09.M1.14 Add error for UB out-of-range values"
    status: pending
  - id: P09-M1-15
    content: "P09.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P09-M2-01
    content: "P09.M2.01 Implement query direction unit vector computation"
    status: pending
  - id: P09-M2-02
    content: "P09.M2.02 Implement `cone_gate(q_dir, candidate_dir, theta_max) -> bool`"
    status: pending
  - id: P09-M2-03
    content: "P09.M2.03 Implement adaptive `theta_max` from top-K angular spread"
    status: pending
  - id: P09-M2-04
    content: "P09.M2.04 Wire cone gate into frontier push: require both angular gate + UB gate"
    status: pending
  - id: P09-M2-05
    content: "P09.M2.05 Add config: `cone_pruning_enabled`, `theta_max_initial`, `theta_adapt_rate`"
    status: pending
  - id: P09-M2-06
    content: "P09.M2.06 Unit test: cone prunes obvious misses"
    status: pending
  - id: P09-M2-07
    content: "P09.M2.07 Unit test: cone preserves recall for aligned candidates"
    status: pending
  - id: P09-M2-08
    content: "P09.M2.08 Integration test: cone + PQ combined pruning on multi-cluster data"
    status: pending
  - id: P09-M2-09
    content: "P09.M2.09 Integration test: cone falls back gracefully when disabled"
    status: pending
  - id: P09-M2-10
    content: "P09.M2.10 Benchmark: pruning rate with cone vs without"
    status: pending
  - id: P09-M2-11
    content: "P09.M2.11 Add docs: cone-based pruning geometry, adaptive theta"
    status: pending
  - id: P09-M2-12
    content: "P09.M2.12 Unit test: degenerate case (single cluster, all aligned)"
    status: pending
  - id: P09-M2-13
    content: "P09.M2.13 Integration test: cross-cluster queries with cone pruning"
    status: pending
  - id: P09-M2-14
    content: "P09.M2.14 Add recall@k regression guard (fail if recall drops > 2%)"
    status: pending
  - id: P09-M2-15
    content: "P09.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P09-M3-01
    content: "P09.M3.01 Benchmark: DFRR rank-only vs DFRR rank+PQ vs DFRR rank+PQ+cone"
    status: pending
  - id: P09-M3-02
    content: "P09.M3.02 Benchmark: Coverage@K at matched p95 across configurations"
    status: pending
  - id: P09-M3-03
    content: "P09.M3.03 Benchmark: expansions/query reduction per pruning layer"
    status: pending
  - id: P09-M3-04
    content: "P09.M3.04 Add A/B test harness: vanilla HNSW vs DFRR with full pruning stack"
    status: pending
  - id: P09-M3-05
    content: "P09.M3.05 Document results in `docs/dfrr-benchmarks.md`"
    status: pending
  - id: P09-M3-06
    content: "P09.M3.06 Add regression test: best configuration must beat rank-only baseline"
    status: pending
  - id: P09-M3-07
    content: "P09.M3.07 Add regression test: no configuration may regress recall below tolerance"
    status: pending
  - id: P09-M3-08
    content: "P09.M3.08 Unit test: benchmark config parsing"
    status: pending
  - id: P09-M3-09
    content: "P09.M3.09 Integration test: A/B harness runs end-to-end"
    status: pending
  - id: P09-M3-10
    content: "P09.M3.10 Add just target: `just bench-dfrr-ab`"
    status: pending
  - id: P09-M3-11
    content: "P09.M3.11 Document decision: which pruning layers ship in v0.3.0"
    status: pending
  - id: P09-M3-12
    content: "P09.M3.12 Update DFRR architecture doc with final pruning stack"
    status: pending
  - id: P09-M3-13
    content: "P09.M3.13 Add perf expectations section with measured baselines"
    status: pending
  - id: P09-M3-14
    content: "P09.M3.14 Unit test: deterministic A/B ordering"
    status: pending
  - id: P09-M3-15
    content: "P09.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P09-M4-01
    content: "P09.M4.01 Add unified pruning config struct (rank + PQ + cone layers)"
    status: pending
  - id: P09-M4-02
    content: "P09.M4.02 Add config validation for pruning layer combinations"
    status: pending
  - id: P09-M4-03
    content: "P09.M4.03 Add CLI flags for pruning layer selection"
    status: pending
  - id: P09-M4-04
    content: "P09.M4.04 Add runtime pruning stats reporting to telemetry"
    status: pending
  - id: P09-M4-05
    content: "P09.M4.05 Add recall@k regression guard in test suite"
    status: pending
  - id: P09-M4-06
    content: "P09.M4.06 Add pruning layer auto-selection based on PQ decision gate"
    status: pending
  - id: P09-M4-07
    content: "P09.M4.07 Add config migration from v2 to v3 pruning settings"
    status: pending
  - id: P09-M4-08
    content: "P09.M4.08 Unit test: config validation rejects invalid combinations"
    status: pending
  - id: P09-M4-09
    content: "P09.M4.09 Unit test: auto-selection matches decision gate output"
    status: pending
  - id: P09-M4-10
    content: "P09.M4.10 Integration test: CLI pruning flags work end-to-end"
    status: pending
  - id: P09-M4-11
    content: "P09.M4.11 Integration test: recall regression guard trips on bad config"
    status: pending
  - id: P09-M4-12
    content: "P09.M4.12 Integration test: pruning stats reported correctly"
    status: pending
  - id: P09-M4-13
    content: "P09.M4.13 Add docs for pruning configuration and tuning"
    status: pending
  - id: P09-M4-14
    content: "P09.M4.14 Add troubleshooting section for pruning issues"
    status: pending
  - id: P09-M4-15
    content: "P09.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P09-E2E-01
    content: "P09.E2E.01 Implement PQ pruning E2E"
    status: pending
  - id: P10-BT-01
    content: "P10.BT.01 Bridge: Validate Phase 09 PQ upper bound trait computes correctly"
    status: pending
  - id: P10-BT-02
    content: "P10.BT.02 Bridge: Validate Phase 09 cone pruning (if enabled) functions"
    status: pending
  - id: P10-BT-03
    content: "P10.BT.03 Bridge: Validate Phase 09 combined pruning benchmark results available"
    status: pending
  - id: P10-M1-01
    content: "P10.M1.01 Add SIMD feature flag to dfrr_hnsw crate"
    status: pending
  - id: P10-M1-02
    content: "P10.M1.02 Implement SIMD u8 cosine distance (x86_64 SSE4.1)"
    status: pending
  - id: P10-M1-03
    content: "P10.M1.03 Implement SIMD u8 cosine distance (x86_64 AVX2)"
    status: pending
  - id: P10-M1-04
    content: "P10.M1.04 Implement SIMD u8 cosine distance (aarch64 NEON)"
    status: pending
  - id: P10-M1-05
    content: "P10.M1.05 Add runtime CPU feature detection dispatch"
    status: pending
  - id: P10-M1-06
    content: "P10.M1.06 Add dispatch function selecting best SIMD path"
    status: pending
  - id: P10-M1-07
    content: "P10.M1.07 Add scalar fallback for unsupported architectures"
    status: pending
  - id: P10-M1-08
    content: "P10.M1.08 Isolate unsafe SIMD intrinsics with safety comments"
    status: pending
  - id: P10-M1-09
    content: "P10.M1.09 Unit test: SIMD matches scalar output bit-for-bit"
    status: pending
  - id: P10-M1-10
    content: "P10.M1.10 Unit test: runtime dispatch selects correct path"
    status: pending
  - id: P10-M1-11
    content: "P10.M1.11 Unit test: fallback works on all architectures"
    status: pending
  - id: P10-M1-12
    content: "P10.M1.12 Integration test: SIMD search produces identical results to scalar"
    status: pending
  - id: P10-M1-13
    content: "P10.M1.13 Add benchmark: SIMD vs scalar distance throughput"
    status: pending
  - id: P10-M1-14
    content: "P10.M1.14 Document SIMD architecture support matrix"
    status: pending
  - id: P10-M1-15
    content: "P10.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P10-M2-01
    content: "P10.M2.01 Add rayon to dfrr_hnsw deps (optional feature)"
    status: pending
  - id: P10-M2-02
    content: "P10.M2.02 Implement parallel beam search at base level"
    status: pending
  - id: P10-M2-03
    content: "P10.M2.03 Add thread-safe visited bitset (atomic or sharded)"
    status: pending
  - id: P10-M2-16
    content: "P10.M2.16 Benchmark investigation: compare dense visited bitset vs RoaringBitmap for sparse visits under single-threaded, shared-memory parallel, and lock-contended patterns"
    status: pending
  - id: P10-M2-04
    content: "P10.M2.04 Implement work-stealing for frontier expansion"
    status: pending
  - id: P10-M2-05
    content: "P10.M2.05 Add configurable parallelism degree"
    status: pending
  - id: P10-M2-06
    content: "P10.M2.06 Add serial fallback when rayon feature disabled"
    status: pending
  - id: P10-M2-07
    content: "P10.M2.07 Guard shared state with appropriate synchronization"
    status: pending
  - id: P10-M2-08
    content: "P10.M2.08 Unit test: parallel search matches serial results"
    status: pending
  - id: P10-M2-09
    content: "P10.M2.09 Unit test: deterministic ordering under parallelism"
    status: pending
  - id: P10-M2-10
    content: "P10.M2.10 Unit test: serial fallback produces identical results"
    status: pending
  - id: P10-M2-11
    content: "P10.M2.11 Integration test: parallel search on multi-core fixture"
    status: pending
  - id: P10-M2-12
    content: "P10.M2.12 Integration test: thread count config respected"
    status: pending
  - id: P10-M2-13
    content: "P10.M2.13 Add benchmark: parallel vs serial search throughput"
    status: pending
  - id: P10-M2-14
    content: "P10.M2.14 Document parallelism configuration and trade-offs"
    status: pending
  - id: P10-M2-15
    content: "P10.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P10-M3-01
    content: "P10.M3.01 Add crossbeam to dfrr_hnsw deps (optional feature)"
    status: pending
  - id: P10-M3-02
    content: "P10.M3.02 Implement lock-free BucketedFrontier using crossbeam SkipList"
    status: pending
  - id: P10-M3-03
    content: "P10.M3.03 Add atomic bucket size tracking"
    status: pending
  - id: P10-M3-04
    content: "P10.M3.04 Implement concurrent push/pull operations"
    status: pending
  - id: P10-M3-05
    content: "P10.M3.05 Add backoff strategy for     contention"
    status: pending
  - id: P10-M3-06
    content: "P10.M3.06 Preserve rank-based ordering under concurrency"
    status: pending
  - id: P10-M3-07
    content: "P10.M3.07 Add locking fallback when crossbeam feature disabled"
    status: pending
  - id: P10-M3-08
    content: "P10.M3.08 Unit test: concurrent push/pull correctness"
    status: pending
  - id: P10-M3-09
    content: "P10.M3.09 Unit test: ordering preserved under     contention"
    status: pending
  - id: P10-M3-10
    content: "P10.M3.10 Unit test: fallback to locking works"
    status: pending
  - id: P10-M3-11
    content: "P10.M3.11 Integration test: lock-free frontier under load"
    status: pending
  - id: P10-M3-12
    content: "P10.M3.12 Integration test:     contention does not corrupt state"
    status: pending
  - id: P10-M3-13
    content: "P10.M3.13 Add benchmark: lock-free vs locked frontier throughput"
    status: pending
  - id: P10-M3-14
    content: "P10.M3.14 Document lock-free design rationale and limitations"
    status: pending
  - id: P10-M3-15
    content: "P10.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P10-M4-01
    content: "P10.M4.01 Define `ShardId` newtype and shard assignment strategy"
    status: pending
  - id: P10-M4-02
    content: "P10.M4.02 Implement centroid-prefix shard assignment"
    status: pending
  - id: P10-M4-03
    content: "P10.M4.03 Implement per-shard FlatGraph storage"
    status: pending
  - id: P10-M4-04
    content: "P10.M4.04 Implement k-way merge for cross-shard search results"
    status: pending
  - id: P10-M4-05
    content: "P10.M4.05 Add shard count configuration"
    status: pending
  - id: P10-M4-06
    content: "P10.M4.06 Implement shard-aware snapshot IO"
    status: pending
  - id: P10-M4-07
    content: "P10.M4.07 Add shard rebalancing stub for future use"
    status: pending
  - id: P10-M4-08
    content: "P10.M4.08 Unit test: shard assignment determinism"
    status: pending
  - id: P10-M4-09
    content: "P10.M4.09 Unit test: k-way merge ordering correctness"
    status: pending
  - id: P10-M4-10
    content: "P10.M4.10 Unit test: single-shard degenerates to unsharded behavior"
    status: pending
  - id: P10-M4-11
    content: "P10.M4.11 Integration test: sharded search matches unsharded results"
    status: pending
  - id: P10-M4-12
    content: "P10.M4.12 Integration test: sharded snapshot roundtrip"
    status: pending
  - id: P10-M4-13
    content: "P10.M4.13 Add benchmark: sharded vs unsharded search latency"
    status: pending
  - id: P10-M4-14
    content: "P10.M4.14 Document sharding strategy and configuration"
    status: pending
  - id: P10-M4-15
    content: "P10.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P10-E2E-01
    content: "P10.E2E.01 Implement parallel + sharded search E2E"
    status: pending
  - id: P11-BT-01
    content: "P11.BT.01 Bridge: Validate Phase 10 SIMD distance computation correct"
    status: pending
  - id: P11-BT-02
    content: "P11.BT.02 Bridge: Validate Phase 10 parallel search produces consistent results"
    status: pending
  - id: P11-BT-03
    content: "P11.BT.03 Bridge: Validate Phase 10 graph sharding operates correctly"
    status: pending
  - id: P11-M1-01
    content: "P11.M1.01 Define `GraphLayer` enum (CallGraph, DependencyGraph, CoChangeGraph)"
    status: pending
  - id: P11-M1-02
    content: "P11.M1.02 Define `MultiGraphNode` with cross-graph edge references"
    status: pending
  - id: P11-M1-03
    content: "P11.M1.03 Implement multi-graph adjacency storage"
    status: pending
  - id: P11-M1-04
    content: "P11.M1.04 Implement cross-graph edge weight computation"
    status: pending
  - id: P11-M1-05
    content: "P11.M1.05 Add graph layer configuration (enable/disable per layer)"
    status: pending
  - id: P11-M1-06
    content: "P11.M1.06 Implement multi-graph snapshot IO"
    status: pending
  - id: P11-M1-07
    content: "P11.M1.07 Add graph layer merging strategy for unified search"
    status: pending
  - id: P11-M1-08
    content: "P11.M1.08 Unit test: multi-graph node indexing correctness"
    status: pending
  - id: P11-M1-09
    content: "P11.M1.09 Unit test: cross-graph edge correctness"
    status: pending
  - id: P11-M1-10
    content: "P11.M1.10 Unit test: single-layer degenerates to standard graph"
    status: pending
  - id: P11-M1-11
    content: "P11.M1.11 Integration test: build multi-graph from fixture codebase"
    status: pending
  - id: P11-M1-12
    content: "P11.M1.12 Integration test: multi-graph snapshot roundtrip"
    status: pending
  - id: P11-M1-13
    content: "P11.M1.13 Add benchmark: multi-graph vs single-graph search latency"
    status: pending
  - id: P11-M1-14
    content: "P11.M1.14 Document multi-graph architecture and rationale"
    status: pending
  - id: P11-M1-15
    content: "P11.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P11-M2-01
    content: "P11.M2.01 Define `CentralityScore` type for nodes"
    status: pending
  - id: P11-M2-02
    content: "P11.M2.02 Implement PageRank-based centrality computation"
    status: pending
  - id: P11-M2-03
    content: "P11.M2.03 Implement betweenness centrality approximation"
    status: pending
  - id: P11-M2-04
    content: "P11.M2.04 Wire centrality scores into pivot selection"
    status: pending
  - id: P11-M2-05
    content: "P11.M2.05 Add centrality decay for stale nodes"
    status: pending
  - id: P11-M2-06
    content: "P11.M2.06 Add centrality update on incremental index changes"
    status: pending
  - id: P11-M2-07
    content: "P11.M2.07 Add config for centrality algorithm selection"
    status: pending
  - id: P11-M2-08
    content: "P11.M2.08 Unit test: centrality ordering matches expected hierarchy"
    status: pending
  - id: P11-M2-09
    content: "P11.M2.09 Unit test: centrality decay reduces scores over time"
    status: pending
  - id: P11-M2-10
    content: "P11.M2.10 Unit test: incremental update correctness"
    status: pending
  - id: P11-M2-11
    content: "P11.M2.11 Integration test: centrality-weighted search improves relevance"
    status: pending
  - id: P11-M2-12
    content: "P11.M2.12 Integration test: centrality persists in snapshot"
    status: pending
  - id: P11-M2-13
    content: "P11.M2.13 Add benchmark: centrality-weighted vs uniform pivot selection"
    status: pending
  - id: P11-M2-14
    content: "P11.M2.14 Document centrality prior design and tuning"
    status: pending
  - id: P11-M2-15
    content: "P11.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P11-M3-01
    content: "P11.M3.01 Define `QueryPreset` enum (Find, Impact, History, Explore)"
    status: pending
  - id: P11-M3-02
    content: "P11.M3.02 Implement `Find` preset: exact symbol/definition lookup"
    status: pending
  - id: P11-M3-03
    content: "P11.M3.03 Implement `Impact` preset: dependency-weighted search"
    status: pending
  - id: P11-M3-04
    content: "P11.M3.04 Implement `History` preset: co-change weighted search"
    status: pending
  - id: P11-M3-05
    content: "P11.M3.05 Implement `Explore` preset: breadth-first multi-graph traversal"
    status: pending
  - id: P11-M3-06
    content: "P11.M3.06 Add preset selection to search config"
    status: pending
  - id: P11-M3-07
    content: "P11.M3.07 Wire presets to MCP tool interface"
    status: pending
  - id: P11-M3-08
    content: "P11.M3.08 Unit test: each preset produces distinct result ordering"
    status: pending
  - id: P11-M3-09
    content: "P11.M3.09 Unit test: unknown preset returns error"
    status: pending
  - id: P11-M3-10
    content: "P11.M3.10 Unit test: preset config parsing"
    status: pending
  - id: P11-M3-11
    content: "P11.M3.11 Integration test: preset search on fixture codebase"
    status: pending
  - id: P11-M3-12
    content: "P11.M3.12 Integration test: MCP tool returns preset-aware results"
    status: pending
  - id: P11-M3-13
    content: "P11.M3.13 Add benchmark: preset search vs generic search quality"
    status: pending
  - id: P11-M3-14
    content: "P11.M3.14 Document query presets and usage guidance"
    status: pending
  - id: P11-M3-15
    content: "P11.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P11-M4-01
    content: "P11.M4.01 Define `QueryClass` prediction types"
    status: pending
  - id: P11-M4-02
    content: "P11.M4.02 Implement rule-based classifier (keyword + pattern matching)"
    status: pending
  - id: P11-M4-03
    content: "P11.M4.03 Add training data extraction from shadow PQ + Lane 1 logs"
    status: pending
  - id: P11-M4-04
    content: "P11.M4.04 Implement lightweight statistical classifier (TF-IDF + logistic)"
    status: pending
  - id: P11-M4-05
    content: "P11.M4.05 Add confidence threshold for classification"
    status: pending
  - id: P11-M4-06
    content: "P11.M4.06 Add fallback to `Find` preset when confidence low"
    status: pending
  - id: P11-M4-07
    content: "P11.M4.07 Wire classifier into search pipeline before preset selection"
    status: pending
  - id: P11-M4-08
    content: "P11.M4.08 Unit test: classifier matches known query patterns"
    status: pending
  - id: P11-M4-09
    content: "P11.M4.09 Unit test: low confidence falls back correctly"
    status: pending
  - id: P11-M4-10
    content: "P11.M4.10 Unit test: training data extraction produces valid features"
    status: pending
  - id: P11-M4-11
    content: "P11.M4.11 Integration test: classifier improves search relevance"
    status: pending
  - id: P11-M4-12
    content: "P11.M4.12 Integration test: end-to-end query to classify to search"
    status: pending
  - id: P11-M4-13
    content: "P11.M4.13 Add benchmark: classified vs unclassified search quality"
    status: pending
  - id: P11-M4-14
    content: "P11.M4.14 Document auto-classifier architecture and training"
    status: pending
  - id: P11-M4-15
    content: "P11.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P11-E2E-01
    content: "P11.E2E.01 Implement codebase-native DFRR E2E"
    status: pending
  - id: P12-BT-01
    content: "P12.BT.01 Bridge: Validate Phase 11 multi-graph traversal functional"
    status: pending
  - id: P12-BT-02
    content: "P12.BT.02 Bridge: Validate Phase 11 centrality priors computed correctly"
    status: pending
  - id: P12-BT-03
    content: "P12.BT.03 Bridge: Validate Phase 11 MCP query presets available"
    status: pending
  - id: P12-M1-01
    content: "P12.M1.01 Define `HypothesisNode` (candidate edit / bug location)"
    status: pending
  - id: P12-M1-02
    content: "P12.M1.02 Define `BeliefScore` type (f32, 0.0..1.0)"
    status: pending
  - id: P12-M1-03
    content: "P12.M1.03 Define `HypothesisEdge` with belief propagation weight"
    status: pending
  - id: P12-M1-04
    content: "P12.M1.04 Implement `HypothesisGraph` adjacency structure"
    status: pending
  - id: P12-M1-05
    content: "P12.M1.05 Add node insertion with initial belief score"
    status: pending
  - id: P12-M1-06
    content: "P12.M1.06 Add edge insertion with weight validation"
    status: pending
  - id: P12-M1-07
    content: "P12.M1.07 Implement belief score normalization"
    status: pending
  - id: P12-M1-08
    content: "P12.M1.08 Unit test: node/edge insertion correctness"
    status: pending
  - id: P12-M1-09
    content: "P12.M1.09 Unit test: belief score bounds enforced"
    status: pending
  - id: P12-M1-10
    content: "P12.M1.10 Unit test: normalization produces valid distribution"
    status: pending
  - id: P12-M1-11
    content: "P12.M1.11 Integration test: build hypothesis graph from search results"
    status: pending
  - id: P12-M1-12
    content: "P12.M1.12 Integration test: graph survives serialization roundtrip"
    status: pending
  - id: P12-M1-13
    content: "P12.M1.13 Add `HypothesisGraphError` typed variants"
    status: pending
  - id: P12-M1-14
    content: "P12.M1.14 Document hypothesis graph design rationale"
    status: pending
  - id: P12-M1-15
    content: "P12.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P12-M2-01
    content: "P12.M2.01 Implement belief propagation along edges"
    status: pending
  - id: P12-M2-02
    content: "P12.M2.02 Implement evidence accumulation from search hits"
    status: pending
  - id: P12-M2-03
    content: "P12.M2.03 Add belief decay for unvisited hypotheses"
    status: pending
  - id: P12-M2-04
    content: "P12.M2.04 Implement belief conflict resolution (contradictory evidence)"
    status: pending
  - id: P12-M2-05
    content: "P12.M2.05 Add belief convergence detection"
    status: pending
  - id: P12-M2-06
    content: "P12.M2.06 Add iteration limit for belief propagation"
    status: pending
  - id: P12-M2-07
    content: "P12.M2.07 Implement top-k hypothesis extraction by belief score"
    status: pending
  - id: P12-M2-08
    content: "P12.M2.08 Unit test: belief propagation reaches steady state"
    status: pending
  - id: P12-M2-09
    content: "P12.M2.09 Unit test: evidence accumulation increases belief"
    status: pending
  - id: P12-M2-10
    content: "P12.M2.10 Unit test: decay reduces stale beliefs"
    status: pending
  - id: P12-M2-11
    content: "P12.M2.11 Integration test: belief scores stabilize on fixture graph"
    status: pending
  - id: P12-M2-12
    content: "P12.M2.12 Integration test: top-k extraction matches manual ranking"
    status: pending
  - id: P12-M2-13
    content: "P12.M2.13 Add `BeliefScoringConfig` (decay_rate, max_iterations)"
    status: pending
  - id: P12-M2-14
    content: "P12.M2.14 Document belief scoring algorithm and convergence properties"
    status: pending
  - id: P12-M2-15
    content: "P12.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P12-M3-01
    content: "P12.M3.01 Implement priority queue for Dijkstra-like traversal"
    status: pending
  - id: P12-M3-02
    content: "P12.M3.02 Implement negative edge handling via Bellman-Ford relaxation"
    status: pending
  - id: P12-M3-03
    content: "P12.M3.03 Add negative cycle detection and reporting"
    status: pending
  - id: P12-M3-04
    content: "P12.M3.04 Implement hybrid dispatch: Dijkstra when all edges positive, BF otherwise"
    status: pending
  - id: P12-M3-05
    content: "P12.M3.05 Add traversal budget (max nodes expanded)"
    status: pending
  - id: P12-M3-06
    content: "P12.M3.06 Implement incremental traversal (resume from checkpoint)"
    status: pending
  - id: P12-M3-07
    content: "P12.M3.07 Wire traversal into hypothesis graph search"
    status: pending
  - id: P12-M3-08
    content: "P12.M3.08 Unit test: Dijkstra path correctness on positive graph"
    status: pending
  - id: P12-M3-09
    content: "P12.M3.09 Unit test: BF handles negative edges correctly"
    status: pending
  - id: P12-M3-10
    content: "P12.M3.10 Unit test: negative cycle detected and reported"
    status: pending
  - id: P12-M3-11
    content: "P12.M3.11 Integration test: hybrid traversal on mixed-weight graph"
    status: pending
  - id: P12-M3-12
    content: "P12.M3.12 Integration test: incremental traversal produces same results"
    status: pending
  - id: P12-M3-13
    content: "P12.M3.13 Add benchmark: hybrid vs pure Dijkstra on typical graphs"
    status: pending
  - id: P12-M3-14
    content: "P12.M3.14 Document traversal algorithm and complexity analysis"
    status: pending
  - id: P12-M3-15
    content: "P12.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P12-M4-01
    content: "P12.M4.01 Wire hypothesis graph into DFRR search pipeline"
    status: pending
  - id: P12-M4-02
    content: "P12.M4.02 Add hypothesis-aware ranking in search results"
    status: pending
  - id: P12-M4-03
    content: "P12.M4.03 Implement hypothesis pruning (remove low-belief nodes)"
    status: pending
  - id: P12-M4-04
    content: "P12.M4.04 Add hypothesis graph persistence to snapshot"
    status: pending
  - id: P12-M4-05
    content: "P12.M4.05 Add config for hypothesis graph enable/disable"
    status: pending
  - id: P12-M4-06
    content: "P12.M4.06 Add telemetry for hypothesis graph operations"
    status: pending
  - id: P12-M4-07
    content: "P12.M4.07 Implement hypothesis graph reset on reindex"
    status: pending
  - id: P12-M4-08
    content: "P12.M4.08 Unit test: hypothesis ranking influences result ordering"
    status: pending
  - id: P12-M4-09
    content: "P12.M4.09 Unit test: pruning removes low-belief nodes"
    status: pending
  - id: P12-M4-10
    content: "P12.M4.10 Unit test: config toggle disables hypothesis graph"
    status: pending
  - id: P12-M4-11
    content: "P12.M4.11 Integration test: hypothesis graph end-to-end pipeline"
    status: pending
  - id: P12-M4-12
    content: "P12.M4.12 Integration test: hypothesis graph persists across restarts"
    status: pending
  - id: P12-M4-13
    content: "P12.M4.13 Add benchmark: search with vs without hypothesis graph"
    status: pending
  - id: P12-M4-14
    content: "P12.M4.14 Document hypothesis integration architecture"
    status: pending
  - id: P12-M4-15
    content: "P12.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P12-E2E-01
    content: "P12.E2E.01 Implement hypothesis graph E2E"
    status: pending
  - id: P13-BT-01
    content: "P13.BT.01 Bridge: Validate Phase 12 hypothesis graph types operational"
    status: pending
  - id: P13-BT-02
    content: "P13.BT.02 Bridge: Validate Phase 12 belief scoring converges on test graph"
    status: pending
  - id: P13-BT-03
    content: "P13.BT.03 Bridge: Validate Phase 12 hybrid traversal produces valid paths"
    status: pending
  - id: P13-M1-01
    content: "P13.M1.01 Define `StorageTier` enum (Hot, Warm, Cold)"
    status: pending
  - id: P13-M1-02
    content: "P13.M1.02 Define `TieredStore` trait for tier-aware vector access"
    status: pending
  - id: P13-M1-03
    content: "P13.M1.03 Implement RAM-backed hot tier (existing QuantizedVectors)"
    status: pending
  - id: P13-M1-04
    content: "P13.M1.04 Implement mmap-backed warm tier (read-only mapped files)"
    status: pending
  - id: P13-M1-05
    content: "P13.M1.05 Add tier assignment policy (access frequency based)"
    status: pending
  - id: P13-M1-06
    content: "P13.M1.06 Implement tier promotion/demotion logic"
    status: pending
  - id: P13-M1-07
    content: "P13.M1.07 Add tier statistics tracking (hit rate per tier)"
    status: pending
  - id: P13-M1-08
    content: "P13.M1.08 Unit test: tier assignment correctness"
    status: pending
  - id: P13-M1-09
    content: "P13.M1.09 Unit test: promotion/demotion transitions"
    status: pending
  - id: P13-M1-10
    content: "P13.M1.10 Unit test: single-tier degenerates to current behavior"
    status: pending
  - id: P13-M1-11
    content: "P13.M1.11 Integration test: tiered access on fixture dataset"
    status: pending
  - id: P13-M1-12
    content: "P13.M1.12 Integration test: tier stats accumulate correctly"
    status: pending
  - id: P13-M1-13
    content: "P13.M1.13 Add `TieredStoreError` typed variants"
    status: pending
  - id: P13-M1-14
    content: "P13.M1.14 Document tiered storage architecture"
    status: pending
  - id: P13-M1-15
    content: "P13.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P13-M2-01
    content: "P13.M2.01 Implement page-aligned vector file layout for SSD reads"
    status: pending
  - id: P13-M2-02
    content: "P13.M2.02 Implement async page fault handler using tokio::fs"
    status: pending
  - id: P13-M2-03
    content: "P13.M2.03 Add page cache with LRU eviction"
    status: pending
  - id: P13-M2-04
    content: "P13.M2.04 Implement prefetch hints from graph neighbor lists"
    status: pending
  - id: P13-M2-05
    content: "P13.M2.05 Add read-ahead for sequential access patterns"
    status: pending
  - id: P13-M2-06
    content: "P13.M2.06 Implement page pin for active search paths"
    status: pending
  - id: P13-M2-07
    content: "P13.M2.07 Add page cache size configuration"
    status: pending
  - id: P13-M2-08
    content: "P13.M2.08 Unit test: page-aligned layout correctness"
    status: pending
  - id: P13-M2-09
    content: "P13.M2.09 Unit test: LRU eviction ordering"
    status: pending
  - id: P13-M2-10
    content: "P13.M2.10 Unit test: page pin prevents eviction"
    status: pending
  - id: P13-M2-11
    content: "P13.M2.11 Integration test: async paging serves correct vectors"
    status: pending
  - id: P13-M2-12
    content: "P13.M2.12 Integration test: prefetch reduces page faults"
    status: pending
  - id: P13-M2-13
    content: "P13.M2.13 Add benchmark: cached vs uncached vector access latency"
    status: pending
  - id: P13-M2-14
    content: "P13.M2.14 Document async paging design and page cache tuning"
    status: pending
  - id: P13-M2-15
    content: "P13.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P13-M3-01
    content: "P13.M3.01 Define `IopsBudget` configuration (max_iops, burst_allowance)"
    status: pending
  - id: P13-M3-02
    content: "P13.M3.02 Implement token bucket rate limiter for SSD reads"
    status: pending
  - id: P13-M3-03
    content: "P13.M3.03 Wire IOPS budget into page fault handler"
    status: pending
  - id: P13-M3-04
    content: "P13.M3.04 Implement adaptive throttling based on SSD latency feedback"
    status: pending
  - id: P13-M3-05
    content: "P13.M3.05 Add IOPS monitoring and reporting"
    status: pending
  - id: P13-M3-06
    content: "P13.M3.06 Add config for IOPS budget per search query"
    status: pending
  - id: P13-M3-07
    content: "P13.M3.07 Implement graceful degradation when budget exhausted"
    status: pending
  - id: P13-M3-08
    content: "P13.M3.08 Unit test: token bucket rate limiting correctness"
    status: pending
  - id: P13-M3-09
    content: "P13.M3.09 Unit test: adaptive throttling reduces rate on high latency"
    status: pending
  - id: P13-M3-10
    content: "P13.M3.10 Unit test: budget exhaustion returns partial results gracefully"
    status: pending
  - id: P13-M3-11
    content: "P13.M3.11 Integration test: IOPS budget limits page reads"
    status: pending
  - id: P13-M3-12
    content: "P13.M3.12 Integration test: monitoring reports accurate stats"
    status: pending
  - id: P13-M3-13
    content: "P13.M3.13 Add benchmark: throughput at various IOPS budgets"
    status: pending
  - id: P13-M3-14
    content: "P13.M3.14 Document IOPS budget configuration and tuning"
    status: pending
  - id: P13-M3-15
    content: "P13.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P13-M4-01
    content: "P13.M4.01 Wire tiered storage into DfrrKernel search path"
    status: pending
  - id: P13-M4-02
    content: "P13.M4.02 Implement tier-aware graph traversal (hot path first)"
    status: pending
  - id: P13-M4-03
    content: "P13.M4.03 Add DiskANN-style beam search with SSD paging"
    status: pending
  - id: P13-M4-04
    content: "P13.M4.04 Implement snapshot format for tiered index"
    status: pending
  - id: P13-M4-05
    content: "P13.M4.05 Add config for DiskANN mode enable/disable"
    status: pending
  - id: P13-M4-06
    content: "P13.M4.06 Add memory budget enforcement (RAM tier size limit)"
    status: pending
  - id: P13-M4-07
    content: "P13.M4.07 Implement fallback to full-RAM when SSD unavailable"
    status: pending
  - id: P13-M4-08
    content: "P13.M4.08 Unit test: tier-aware traversal prefers hot tier"
    status: pending
  - id: P13-M4-09
    content: "P13.M4.09 Unit test: memory budget respected"
    status: pending
  - id: P13-M4-10
    content: "P13.M4.10 Unit test: fallback to RAM-only works"
    status: pending
  - id: P13-M4-11
    content: "P13.M4.11 Integration test: DiskANN search on large fixture dataset"
    status: pending
  - id: P13-M4-12
    content: "P13.M4.12 Integration test: tiered snapshot roundtrip"
    status: pending
  - id: P13-M4-13
    content: "P13.M4.13 Add benchmark: RAM-only vs DiskANN hybrid search latency"
    status: pending
  - id: P13-M4-14
    content: "P13.M4.14 Document DiskANN integration and sizing guidelines"
    status: pending
  - id: P13-M4-15
    content: "P13.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P13-E2E-01
    content: "P13.E2E.01 Implement DiskANN hybrid E2E"
    status: pending
  - id: P14-BT-01
    content: "P14.BT.01 Bridge: Validate Phase 13 tiered storage abstraction functional"
    status: pending
  - id: P14-BT-02
    content: "P14.BT.02 Bridge: Validate Phase 13 async SSD paging serves correct data"
    status: pending
  - id: P14-BT-03
    content: "P14.BT.03 Bridge: Validate Phase 13 DiskANN integration benchmark available"
    status: pending
  - id: P14-M1-01
    content: "P14.M1.01 Define `ClusterAssignment` type for nodes"
    status: pending
  - id: P14-M1-02
    content: "P14.M1.02 Implement k-means clustering on quantized vectors"
    status: pending
  - id: P14-M1-03
    content: "P14.M1.03 Add cluster count auto-selection (elbow method)"
    status: pending
  - id: P14-M1-04
    content: "P14.M1.04 Implement cluster center computation and updates"
    status: pending
  - id: P14-M1-05
    content: "P14.M1.05 Add cluster stability metric (Jaccard between iterations)"
    status: pending
  - id: P14-M1-06
    content: "P14.M1.06 Implement cluster persistence in snapshot"
    status: pending
  - id: P14-M1-07
    content: "P14.M1.07 Add config for cluster algorithm selection"
    status: pending
  - id: P14-M1-08
    content: "P14.M1.08 Unit test: cluster assignment determinism with fixed seed"
    status: pending
  - id: P14-M1-09
    content: "P14.M1.09 Unit test: elbow method selects reasonable k"
    status: pending
  - id: P14-M1-10
    content: "P14.M1.10 Unit test: stability metric converges"
    status: pending
  - id: P14-M1-11
    content: "P14.M1.11 Integration test: clustering on fixture dataset"
    status: pending
  - id: P14-M1-12
    content: "P14.M1.12 Integration test: cluster persistence roundtrip"
    status: pending
  - id: P14-M1-13
    content: "P14.M1.13 Add `ClusterError` typed variants"
    status: pending
  - id: P14-M1-14
    content: "P14.M1.14 Document clustering design and algorithm selection"
    status: pending
  - id: P14-M1-15
    content: "P14.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P14-M2-01
    content: "P14.M2.01 Implement random projection matrix generation"
    status: pending
  - id: P14-M2-02
    content: "P14.M2.02 Implement P-step iterative projection"
    status: pending
  - id: P14-M2-03
    content: "P14.M2.03 Add projection dimensionality reduction"
    status: pending
  - id: P14-M2-04
    content: "P14.M2.04 Add geometric structure enforcement constraints"
    status: pending
  - id: P14-M2-05
    content: "P14.M2.05 Implement projection quality metric (distortion measure)"
    status: pending
  - id: P14-M2-06
    content: "P14.M2.06 Add adaptive step count based on convergence"
    status: pending
  - id: P14-M2-07
    content: "P14.M2.07 Wire projections into cluster center updates"
    status: pending
  - id: P14-M2-08
    content: "P14.M2.08 Unit test: projection preserves relative distances"
    status: pending
  - id: P14-M2-09
    content: "P14.M2.09 Unit test: distortion measure decreases over steps"
    status: pending
  - id: P14-M2-10
    content: "P14.M2.10 Unit test: convergence detection works"
    status: pending
  - id: P14-M2-11
    content: "P14.M2.11 Integration test: projected clustering improves separation"
    status: pending
  - id: P14-M2-12
    content: "P14.M2.12 Integration test: projection stable across runs"
    status: pending
  - id: P14-M2-13
    content: "P14.M2.13 Add benchmark: projected vs standard k-means quality"
    status: pending
  - id: P14-M2-14
    content: "P14.M2.14 Document P-step projection algorithm and theory"
    status: pending
  - id: P14-M2-15
    content: "P14.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P14-M3-01
    content: "P14.M3.01 Implement E-step: soft cluster assignment with constraints"
    status: pending
  - id: P14-M3-02
    content: "P14.M3.02 Implement M-step: cluster center update with projection"
    status: pending
  - id: P14-M3-03
    content: "P14.M3.03 Add constraint types (must-link, cannot-link)"
    status: pending
  - id: P14-M3-04
    content: "P14.M3.04 Implement constraint satisfaction checking"
    status: pending
  - id: P14-M3-05
    content: "P14.M3.05 Add convergence criterion for EM iterations"
    status: pending
  - id: P14-M3-06
    content: "P14.M3.06 Implement early stopping when improvement below threshold"
    status: pending
  - id: P14-M3-07
    content: "P14.M3.07 Wire constrained EM into hypothesis graph clusters"
    status: pending
  - id: P14-M3-08
    content: "P14.M3.08 Unit test: EM converges on well-separated data"
    status: pending
  - id: P14-M3-09
    content: "P14.M3.09 Unit test: constraints respected in assignments"
    status: pending
  - id: P14-M3-10
    content: "P14.M3.10 Unit test: early stopping triggers correctly"
    status: pending
  - id: P14-M3-11
    content: "P14.M3.11 Integration test: constrained EM on fixture dataset"
    status: pending
  - id: P14-M3-12
    content: "P14.M3.12 Integration test: EM results improve hypothesis clustering"
    status: pending
  - id: P14-M3-13
    content: "P14.M3.13 Add benchmark: constrained vs unconstrained EM quality"
    status: pending
  - id: P14-M3-14
    content: "P14.M3.14 Document constrained EM algorithm and parameter tuning"
    status: pending
  - id: P14-M3-15
    content: "P14.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P14-M4-01
    content: "P14.M4.01 Wire projection clustering into rank index construction"
    status: pending
  - id: P14-M4-02
    content: "P14.M4.02 Add cluster-aware rank computation using projected clusters"
    status: pending
  - id: P14-M4-03
    content: "P14.M4.03 Implement cluster boundary refinement post-EM"
    status: pending
  - id: P14-M4-04
    content: "P14.M4.04 Add config for constrained EM enable/disable"
    status: pending
  - id: P14-M4-05
    content: "P14.M4.05 Add telemetry for clustering operations"
    status: pending
  - id: P14-M4-06
    content: "P14.M4.06 Implement cluster assignment migration on reindex"
    status: pending
  - id: P14-M4-07
    content: "P14.M4.07 Add cluster quality dashboard (within-cluster variance)"
    status: pending
  - id: P14-M4-08
    content: "P14.M4.08 Unit test: projected clusters improve rank index quality"
    status: pending
  - id: P14-M4-09
    content: "P14.M4.09 Unit test: config toggle disables projected clustering"
    status: pending
  - id: P14-M4-10
    content: "P14.M4.10 Unit test: cluster quality metrics computed correctly"
    status: pending
  - id: P14-M4-11
    content: "P14.M4.11 Integration test: end-to-end projected clustering pipeline"
    status: pending
  - id: P14-M4-12
    content: "P14.M4.12 Integration test: cluster migration on reindex"
    status: pending
  - id: P14-M4-13
    content: "P14.M4.13 Add benchmark: projected rank index vs standard rank index"
    status: pending
  - id: P14-M4-14
    content: "P14.M4.14 Document projection clustering integration architecture"
    status: pending
  - id: P14-M4-15
    content: "P14.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P14-E2E-01
    content: "P14.E2E.01 Implement constrained EM E2E"
    status: pending
  - id: P15-BT-01
    content: "P15.BT.01 Bridge: Validate Phase 14 clustering foundation operational"
    status: pending
  - id: P15-BT-02
    content: "P15.BT.02 Bridge: Validate Phase 14 P-step projection produces valid results"
    status: pending
  - id: P15-BT-03
    content: "P15.BT.03 Bridge: Validate Phase 14 constrained EM converges on test data"
    status: pending
  - id: P15-M1-01
    content: "P15.M1.01 Audit all unsafe blocks with documented invariants"
    status: pending
  - id: P15-M1-02
    content: "P15.M1.02 Run cargo-miri on dfrr_hnsw test suite"
    status: pending
  - id: P15-M1-03
    content: "P15.M1.03 Run cargo-fuzz on snapshot parsing entry points"
    status: pending
  - id: P15-M1-04
    content: "P15.M1.04 Run cargo-fuzz on distance computation functions"
    status: pending
  - id: P15-M1-05
    content: "P15.M1.05 Add proptest for graph invariant properties"
    status: pending
  - id: P15-M1-06
    content: "P15.M1.06 Add proptest for quantization roundtrip properties"
    status: pending
  - id: P15-M1-07
    content: "P15.M1.07 Review all ErrorEnvelope mappings for completeness"
    status: pending
  - id: P15-M1-08
    content: "P15.M1.08 Unit test: all error codes are unique and documented"
    status: pending
  - id: P15-M1-09
    content: "P15.M1.09 Unit test: all unsafe blocks have SAFETY comments"
    status: pending
  - id: P15-M1-10
    content: "P15.M1.10 Integration test: fuzz corpus achieves coverage target"
    status: pending
  - id: P15-M1-11
    content: "P15.M1.11 Integration test: miri passes on all unit tests"
    status: pending
  - id: P15-M1-12
    content: "P15.M1.12 Add security review checklist for mmap operations"
    status: pending
  - id: P15-M1-13
    content: "P15.M1.13 Add SAFETY documentation for all unsafe modules"
    status: pending
  - id: P15-M1-14
    content: "P15.M1.14 Document audit findings and resolutions"
    status: pending
  - id: P15-M1-15
    content: "P15.M1.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P15-M2-01
    content: "P15.M2.01 Add v1 snapshot compatibility matrix test"
    status: pending
  - id: P15-M2-02
    content: "P15.M2.02 Add v2 snapshot backward compatibility test"
    status: pending
  - id: P15-M2-03
    content: "P15.M2.03 Validate config migration from all prior versions"
    status: pending
  - id: P15-M2-04
    content: "P15.M2.04 Validate CLI flag backward compatibility"
    status: pending
  - id: P15-M2-05
    content: "P15.M2.05 Add deprecation warnings for removed features"
    status: pending
  - id: P15-M2-06
    content: "P15.M2.06 Implement graceful fallback for unknown config fields"
    status: pending
  - id: P15-M2-07
    content: "P15.M2.07 Add version negotiation for snapshot format"
    status: pending
  - id: P15-M2-08
    content: "P15.M2.08 Unit test: v1 config still parses correctly"
    status: pending
  - id: P15-M2-09
    content: "P15.M2.09 Unit test: unknown fields produce warnings not errors"
    status: pending
  - id: P15-M2-10
    content: "P15.M2.10 Unit test: version negotiation selects correct format"
    status: pending
  - id: P15-M2-11
    content: "P15.M2.11 Integration test: upgrade path from v0.1.x to v1.0"
    status: pending
  - id: P15-M2-12
    content: "P15.M2.12 Integration test: downgrade produces helpful error"
    status: pending
  - id: P15-M2-13
    content: "P15.M2.13 Add migration guide for each version transition"
    status: pending
  - id: P15-M2-14
    content: "P15.M2.14 Document backward compatibility guarantees"
    status: pending
  - id: P15-M2-15
    content: "P15.M2.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P15-M3-01
    content: "P15.M3.01 Add automated benchmark regression suite"
    status: pending
  - id: P15-M3-02
    content: "P15.M3.02 Add search latency baseline (p50, p95, p99)"
    status: pending
  - id: P15-M3-03
    content: "P15.M3.03 Add snapshot load time baseline"
    status: pending
  - id: P15-M3-04
    content: "P15.M3.04 Add memory usage baseline per configuration"
    status: pending
  - id: P15-M3-05
    content: "P15.M3.05 Add recall@k baseline per kernel configuration"
    status: pending
  - id: P15-M3-06
    content: "P15.M3.06 Add regression detection threshold configuration"
    status: pending
  - id: P15-M3-07
    content: "P15.M3.07 Wire regression suite into CI (optional gate)"
    status: pending
  - id: P15-M3-08
    content: "P15.M3.08 Unit test: baseline recording and comparison logic"
    status: pending
  - id: P15-M3-09
    content: "P15.M3.09 Unit test: regression detection triggers on degradation"
    status: pending
  - id: P15-M3-10
    content: "P15.M3.10 Unit test: threshold configuration parsing"
    status: pending
  - id: P15-M3-11
    content: "P15.M3.11 Integration test: full regression suite runs end-to-end"
    status: pending
  - id: P15-M3-12
    content: "P15.M3.12 Integration test: historical baseline comparison works"
    status: pending
  - id: P15-M3-13
    content: "P15.M3.13 Add `just bench-regression` target"
    status: pending
  - id: P15-M3-14
    content: "P15.M3.14 Document performance baselines and regression policy"
    status: pending
  - id: P15-M3-15
    content: "P15.M3.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P15-M4-01
    content: "P15.M4.01 Update README with DFRR kernel documentation"
    status: pending
  - id: P15-M4-02
    content: "P15.M4.02 Add complete API documentation for all public types"
    status: pending
  - id: P15-M4-03
    content: "P15.M4.03 Add architecture decision records for phases 08-15"
    status: pending
  - id: P15-M4-04
    content: "P15.M4.04 Add operator guide for production deployment"
    status: pending
  - id: P15-M4-05
    content: "P15.M4.05 Add performance tuning guide with configuration matrix"
    status: pending
  - id: P15-M4-06
    content: "P15.M4.06 Add troubleshooting guide for common issues"
    status: pending
  - id: P15-M4-07
    content: "P15.M4.07 Update CHANGELOG with all changes since v0.2.0"
    status: pending
  - id: P15-M4-08
    content: "P15.M4.08 Add cargo-release configuration for version management"
    status: pending
  - id: P15-M4-09
    content: "P15.M4.09 Unit test: all doc examples compile and pass"
    status: pending
  - id: P15-M4-10
    content: "P15.M4.10 Unit test: all public types have doc comments"
    status: pending
  - id: P15-M4-11
    content: "P15.M4.11 Integration test: cargo doc builds without warnings"
    status: pending
  - id: P15-M4-12
    content: "P15.M4.12 Integration test: release checklist automation"
    status: pending
  - id: P15-M4-13
    content: "P15.M4.13 Version bump to v1.0.0"
    status: pending
  - id: P15-M4-14
    content: "P15.M4.14 Tag and prepare release notes"
    status: pending
  - id: P15-M4-15
    content: "P15.M4.15 Exit gate: `just pc-full` all green"
    status: pending
  - id: P15-E2E-01
    content: "P15.E2E.01 Implement release validation E2E"
    status: pending

isProject: false

---

# DFRR Experimental Kernel + u8/Mmap Performance Roadmap (v2 Full — 15 Phases, 972 Tasks)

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

### Bridge Tests (validates Phase 01 outputs)

- P02.BT.01 Bridge: Validate Phase 01 quantization module exports are usable
- P02.BT.02 Bridge: Validate Phase 01 mmap wrapper with temp file fixture
- P02.BT.03 Bridge: Validate Phase 01 snapshot v2 format reads correctly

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

### Bridge Tests (validates Phase 02 outputs)

- P03.BT.01 Bridge: Validate Phase 02 VectorIndex v2 snapshot roundtrip
- P03.BT.02 Bridge: Validate Phase 02 local DB snapshot v2 load path
- P03.BT.03 Bridge: Validate Phase 02 u8 search investigation results available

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
- P03.M1.09 Add crate docs noting experimental 	status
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

### Bridge Tests (validates Phase 03 outputs)

- P04.BT.01 Bridge: Validate Phase 03 dfrr_hnsw crate compiles with experimental feature
- P04.BT.02 Bridge: Validate Phase 03 flat graph storage operates correctly
- P04.BT.03 Bridge: Validate Phase 03 DFRR snapshot IO roundtrips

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
> Original Phase 05 Milestones 1-4 	content preserved and redistributed.

### Bridge Tests (validates Phase 04 outputs)

- P05.BT.01 Bridge: Validate Phase 04 HNSW build produces valid graph
- P05.BT.02 Bridge: Validate Phase 04 baseline search returns correct results
- P05.BT.03 Bridge: Validate Phase 04 memory safety hardening is in place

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
>
> **Performance fix (P05.M1.16-18):** The initial BTreeMap linear scan in `percentile_rank()`
> was O(cluster_size) per call — at N=1M with 8 clusters (~125K nodes each), this caused
> DFRR latency to scale linearly (80ms/query vs HNSW's 1.7ms). Fixed by precomputing a
> cumulative CDF array at build time and using `partition_point` binary search at query time
> for O(log K) lookups. Produces identical percentile values. This is a bridge optimization;
> the production path (Phase 09) replaces percentile_rank entirely with PQ upper bounds.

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
    },
    Building {
        flat_index: FlatCosineIndex,
        build_task: JoinHandle<FlatGraph>,
        vectors: Float32Vectors,
        dfrr_config: DfrrConfig,
        promote_config: PromoteConfig,
    },
    Ready {
        graph: FlatGraph,
        vectors: Float32Vectors,
        dfrr_config: DfrrConfig,
    },
}
```

- P05.M3.01 Define `IndexState` enum with `Staging`, `Building`, and `Ready` variants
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
- P05.M3.13 Integration test: full lifecycle staging → building → ready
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

**Scenario:** Compare DFRR (rank-based) vs baseline HNSW recall and ordering on fixture. Validate that rank-based pruning reduces `expansions/query` without recall degradation.

- P05.E2E.01 Implement DFRR vs HNSW E2E with rank-based frontier

---

## Phase 06 — Integration and feature gating (Exit gates: 60 TODOs)

### Bridge Tests (validates Phase 05 outputs)

- P06.BT.01 Bridge: Validate Phase 05 rank-based frontier operates correctly
- P06.BT.02 Bridge: Validate Phase 05 IndexState staging/ready transitions work
- P06.BT.03 Bridge: Validate Phase 05 DFRR loop search results meet recall tolerance

> **Implementation policy for P05/P06:** Any query-path cutover or staged rollout must use
> lane/state-machine transitions (IndexState/typestate) instead of ad-hoc boolean toggles.

### Milestone 0: `feat/p6m0-shared-search-workflow-extraction` (Pre-kernel DRY pass)

**Primary files:** `crates/vector/src/lib.rs`, `crates/vector/tests/u8_search_integration.rs`

- P06.M0.01 Extract shared search input guard (dimension + normalized query prep) for local HNSW/u8 paths
- P06.M0.02 Extract shared quantization preparation helper (normalized dataset + Quantizer + QuantizedSlice)
- P06.M0.03 Extract shared coarse `u8` scoring + deterministic ordering helper
- P06.M0.04 Extract shared candidate-window selection helper for rerank
- P06.M0.05 Extract shared rerank helper (`f32` refine + stable tie-break ordering)
- P06.M0.06 Unit test: extracted helpers preserve u8 exact parity
- P06.M0.07 Integration test: extracted helpers preserve u8->f32 rerank overlap target
- P06.M0.08 Exit gate: `just pc-full` all green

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

### Milestone 1b: `feat/p6m1b-hnsw-kernel-parity-migration` (Move existing paths behind kernel)

**Primary files:** `crates/vector/src/lib.rs`, `crates/adapters/src/vectordb_local.rs`, `docs/internals/vector-kernel.md`

- P06.M1B.01 Move current `search_f32_hnsw` path behind `HnswKernel`
- P06.M1B.02 Move current `u8` exact path behind `HnswKernel` experimental strategy hook
- P06.M1B.03 Move current `u8->f32` rerank path behind `HnswKernel` experimental strategy hook
- P06.M1B.04 Make `VectorIndex` delegate through kernel abstraction only (remove duplicated in-struct orchestration)
- P06.M1B.05 Implement query-path cutover in P05/P06 via lane/state-machine pattern (`IndexState`) rather than boolean toggles
- P06.M1B.06 Unit test: kernel-backed HNSW paths preserve ordering parity with pre-migration behavior
- P06.M1B.07 Integration test: strategy toggles route through HnswKernel only
- P06.M1B.08 Exit gate: `just pc-full` all green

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

### Conditional Milestone C1: `feat/p6c1-gat-borrowing-hotpath` (Profile-driven only)

**Primary files:** `crates/vector/src/lib.rs`, `crates/ports/src/vectordb.rs`, `crates/dfrr_hnsw/src/search.rs`, `docs/vector-kernel.md`

> Run this milestone only when profiling confirms candidate materialization/allocation
> is a meaningful search bottleneck. Keep clarity/KISS and public API stability.

- P06.C1.01 (CONDITIONAL) Profile candidate materialization/ordering hot path before introducing borrowing refactors
- P06.C1.02 (CONDITIONAL) Define trigger thresholds for borrowing work (allocation rate + query-time share)
- P06.C1.03 (CONDITIONAL) Prototype lending candidate views with GAT inside kernel internals (public API unchanged)
- P06.C1.04 (CONDITIONAL) Add typestate builder for search plan configuration when it removes runtime-invalid combinations
- P06.C1.05 (CONDITIONAL) Add compile-time state-machine checks for search->rerank transition invariants
- P06.C1.06 (CONDITIONAL) Benchmark/compare: adopt only with measurable win; otherwise keep simpler owned path
- P06.C1.07 (CONDITIONAL) Document decision record (kept simple vs adopted GAT/typestate path)
- P06.C1.08 (CONDITIONAL) Exit gate: `just pc-full` all green

### Phase 06 E2E Test

**Location:** `tests/e2e/phase06_cli_kernel.rs`

**Scenario:** CLI index/search using default kernel and experimental kernel behind feature.

- P06.E2E.01 Implement CLI kernel E2E

---

## Phase 07 — Performance validation + docs (Exit gates: 60 TODOs)

### Bridge Tests (validates Phase 06 outputs)

- P07.BT.01 Bridge: Validate Phase 06 VectorKernel trait dispatch works
- P07.BT.02 Bridge: Validate Phase 06 local DB kernel selection operates correctly
- P07.BT.03 Bridge: Validate Phase 06 CLI experimental toggle functional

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

## Phase 08 — Shadow PQ instrumentation (UNCONDITIONAL, Exit gates: 64 TODOs)

> **v2 NEW PHASE.** This phase adds parasitic PQ measurement on Lane 1's exact-distance
> computations. Zero user-facing latency impact. The output is a `PQTightnessReport`
> that informs the Phase 09 decision gate.
>
> **Why unconditional:** Shadow PQ collects free data. Every Lane 1 query that computes
> exact cosine also logs what PQ *would* have scored. By the time HNSW takes over
> (Lane 2 `try_promote`), you have real UB tightness distributions for your actual
> embedding model on your actual codebase.

### Bridge Tests (validates Phase 07 outputs)

- P08.BT.01 Bridge: Validate Phase 07 benchmarks infrastructure available
- P08.BT.02 Bridge: Validate Phase 07 observability metrics emit correctly
- P08.BT.03 Bridge: Validate Phase 07 E2E test suite passes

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

### Milestone 4: `feat/p8m4-pq-telemetry-integration` (Telemetry + config surface)

**Primary files:** `crates/dfrr_hnsw/src/pq/telemetry.rs`, `crates/config/src/schema.rs`, `bins/cli/src/commands`

- P08.M4.01 Add PQ telemetry event types to shared crate
- P08.M4.02 Wire PQ metrics into adapter telemetry pipeline
- P08.M4.03 Add config surface for shadow PQ feature in schema
- P08.M4.04 Add enable/disable toggle for shadow PQ collection
- P08.M4.05 Add sample count threshold config for reporting
- P08.M4.06 Add PQ report persistence to snapshot directory
- P08.M4.07 Add automatic report generation on index close
- P08.M4.08 Add PQ report history tracking across multiple runs
- P08.M4.09 Unit test: telemetry event emission correctness
- P08.M4.10 Unit test: config toggle disables collection
- P08.M4.11 Integration test: report persists across restarts
- P08.M4.12 Integration test: history accumulates across sessions
- P08.M4.13 Update config schema doc with PQ settings
- P08.M4.14 Add CLI flag `--shadow-pq` for enable/disable
- P08.M4.15 Exit gate: `just pc-full` all green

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
> | > 2.5           | any                 | SKIP Phase 09. Rank-based frontier is sufficient. Proceed to Phase 10.   |
>
>
> **Document the decision and its evidence before proceeding.**

---

## Phase 09 — PQ upper bounds + cone-based pruning (CONDITIONAL, Exit gates: 64 TODOs)

> **v2 NEW PHASE.** Gated behind decision gate above. Implementation scope depends on
> which branch (A/B/C) the decision gate selects. Only the selected branch is implemented.
> Unselected branches are documented as "deferred — evidence insufficient."

### Bridge Tests (validates Phase 08 outputs)

- P09.BT.01 Bridge: Validate Phase 08 PQ codebook training succeeds
- P09.BT.02 Bridge: Validate Phase 08 shadow PQ collector accumulates data
- P09.BT.03 Bridge: Validate Phase 08 PQ tightness report generates correctly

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

### Milestone 4: `feat/p9m4-pruning-config-surface` (Pruning configuration + regression guards)

**Primary files:** `crates/dfrr_hnsw/src/config.rs`, `crates/config/src/schema.rs`, `bins/cli/src/commands`

- P09.M4.01 Add unified pruning config struct (rank + PQ + cone layers)
- P09.M4.02 Add config validation for pruning layer combinations
- P09.M4.03 Add CLI flags for pruning layer selection
- P09.M4.04 Add runtime pruning stats reporting to telemetry
- P09.M4.05 Add recall@k regression guard in test suite
- P09.M4.06 Add pruning layer auto-selection based on PQ decision gate
- P09.M4.07 Add config migration from v2 to v3 pruning settings
- P09.M4.08 Unit test: config validation rejects invalid combinations
- P09.M4.09 Unit test: auto-selection matches decision gate output
- P09.M4.10 Integration test: CLI pruning flags work end-to-end
- P09.M4.11 Integration test: recall regression guard trips on bad config
- P09.M4.12 Integration test: pruning stats reported correctly
- P09.M4.13 Add docs for pruning configuration and tuning
- P09.M4.14 Add troubleshooting section for pruning issues
- P09.M4.15 Exit gate: `just pc-full` all green

### Phase 09 E2E Test

**Location:** `tests/e2e/phase09_pq_pruning.rs`

**Scenario:** Full DFRR with PQ bounds (and cone if applicable), validate recall and pruning efficiency.

- P09.E2E.01 Implement PQ pruning E2E

---

## Phase 10 — Concurrency + SIMD optimization (CONDITIONAL on Phase 09, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** Phase 09 pruning configuration finalized.
> SIMD UB evals; rayon for parallelization; crossbeam lock-free frontier; shard graph by centroid prefix; k-way merge.

### Bridge Tests (validates Phase 09 outputs)

- P10.BT.01 Bridge: Validate Phase 09 PQ upper bound trait computes correctly
- P10.BT.02 Bridge: Validate Phase 09 cone pruning (if enabled) functions
- P10.BT.03 Bridge: Validate Phase 09 combined pruning benchmark results available
- Recommended branch path for that task (so it stays safe with parallelism/races in mind):
  - Baseline candidate: dense bitset (current trajectory, atomic/sharded update path).
  - Roaring prototype candidate:
    - per-query local bitmap (thread-local, non-shared),
    - periodic global merge under lock or sharding,
    - avoid false sharing by partitioning by shard.
  - Concurrency safety:
    - never mutate a shared bitmap without ownership protocol (clone-then-merge, lock per shard, or actor/queue handoff),
    - define strict ownership at frontier/worker boundary,
    - keep deterministic ordering tests unchanged for result stability.
  - Benchmark matrix:
    - dense/sparse node-id hit ratio,
    - 1-thread vs rayon multi-thread,
    - short vs long frontier lifetimes,
    - memory + throughput + p95 latency.

### Milestone 1: `feat/p10m1-simd-distance` (SIMD distance computation)

**Primary files:** `crates/dfrr_hnsw/src/simd.rs`, `crates/dfrr_hnsw/src/vectors.rs`, `crates/dfrr_hnsw/Cargo.toml`

- P10.M1.01 Add SIMD feature flag to dfrr_hnsw crate
- P10.M1.02 Implement SIMD u8 cosine distance (x86_64 SSE4.1)
- P10.M1.03 Implement SIMD u8 cosine distance (x86_64 AVX2)
- P10.M1.04 Implement SIMD u8 cosine distance (aarch64 NEON)
- P10.M1.05 Add runtime CPU feature detection dispatch
- P10.M1.06 Add dispatch function selecting best SIMD path
- P10.M1.07 Add scalar fallback for unsupported architectures
- P10.M1.08 Isolate unsafe SIMD intrinsics with safety comments
- P10.M1.09 Unit test: SIMD matches scalar output bit-for-bit
- P10.M1.10 Unit test: runtime dispatch selects correct path
- P10.M1.11 Unit test: fallback works on all architectures
- P10.M1.12 Integration test: SIMD search produces identical results to scalar
- P10.M1.13 Add benchmark: SIMD vs scalar distance throughput
- P10.M1.14 Document SIMD architecture support matrix
- P10.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p10m2-rayon-parallel-search` (Parallel search with rayon)

**Primary files:** `crates/dfrr_hnsw/src/parallel.rs`, `crates/dfrr_hnsw/src/search.rs`, `crates/dfrr_hnsw/Cargo.toml`

- P10.M2.01 Add rayon to dfrr_hnsw deps
- P10.M2.02 Implement parallel beam search at base level
- P10.M2.03 Add thread-safe visited bitset (atomic or sharded)
- P10.M2.04 Implement work-stealing for frontier expansion
- P10.M2.05 Add configurable parallelism degree
- P10.M2.06 Add serial fallback when rayon feature disabled
- P10.M2.07 Guard shared state with appropriate synchronization
- P10.M2.08 Unit test: parallel search matches serial results
- P10.M2.09 Unit test: deterministic ordering under parallelism
- P10.M2.10 Unit test: serial fallback produces identical results
- P10.M2.11 Integration test: parallel search on multi-core fixture
- P10.M2.12 Integration test: thread count config respected
- P10.M2.13 Add benchmark: parallel vs serial search throughput
- P10.M2.14 Document parallelism configuration and trade-offs
- P10.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p10m3-lock-free-frontier` (Lock-free frontier with crossbeam)

**Primary files:** `crates/dfrr_hnsw/src/dfrr/concurrent_frontier.rs`, `crates/dfrr_hnsw/src/dfrr/frontier.rs`, `crates/dfrr_hnsw/Cargo.toml`

- P10.M3.01 Add crossbeam to dfrr_hnsw deps
- P10.M3.02 Implement lock-free BucketedFrontier using crossbeam SkipList
- P10.M3.03 Add atomic bucket size tracking
- P10.M3.04 Implement concurrent push/pull operations
- P10.M3.05 Add backoff strategy for 	contention
- P10.M3.06 Preserve rank-based ordering under concurrency
- P10.M3.07 Add locking fallback when crossbeam feature disabled
- P10.M3.08 Unit test: concurrent push/pull correctness
- P10.M3.09 Unit test: ordering preserved under 	contention
- P10.M3.10 Unit test: fallback to locking works
- P10.M3.11 Integration test: lock-free frontier under load
- P10.M3.12 Integration test: 	contention does not corrupt state
- P10.M3.13 Add benchmark: lock-free vs locked frontier throughput
- P10.M3.14 Document lock-free design rationale and limitations
- P10.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p10m4-graph-sharding` (Graph sharding + k-way merge)

**Primary files:** `crates/dfrr_hnsw/src/shard.rs`, `crates/dfrr_hnsw/src/graph.rs`, `crates/dfrr_hnsw/src/snapshot.rs`

- P10.M4.01 Define `ShardId` newtype and shard assignment strategy
- P10.M4.02 Implement centroid-prefix shard assignment
- P10.M4.03 Implement per-shard FlatGraph storage
- P10.M4.04 Implement k-way merge for cross-shard search results
- P10.M4.05 Add shard count configuration
- P10.M4.06 Implement shard-aware snapshot IO
- P10.M4.07 Add shard rebalancing stub for future use
- P10.M4.08 Unit test: shard assignment determinism
- P10.M4.09 Unit test: k-way merge ordering correctness
- P10.M4.10 Unit test: single-shard degenerates to unsharded behavior
- P10.M4.11 Integration test: sharded search matches unsharded results
- P10.M4.12 Integration test: sharded snapshot roundtrip
- P10.M4.13 Add benchmark: sharded vs unsharded search latency
- P10.M4.14 Document sharding strategy and configuration
- P10.M4.15 Exit gate: `just pc-full` all green

### Phase 10 E2E Test

**Location:** `tests/e2e/phase10_parallel_search.rs`

**Scenario:** Run parallel + sharded DFRR search, validate results match serial unsharded baseline.

- P10.E2E.01 Implement parallel + sharded search E2E

---

## Phase 11 — Codebase-native DFRR adaptations (CONDITIONAL on Phase 10, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** Phase 10 parallel infrastructure validated.
> Multi-graph traversal (call graph, dependency graph, co-change graph); architectural centrality priors;
> MCP query presets (`find`, `impact`, `history`, `explore`); auto query classifier.

### Bridge Tests (validates Phase 10 outputs)

- P11.BT.01 Bridge: Validate Phase 10 SIMD distance computation correct
- P11.BT.02 Bridge: Validate Phase 10 parallel search produces consistent results
- P11.BT.03 Bridge: Validate Phase 10 graph sharding operates correctly

### Milestone 1: `feat/p11m1-multi-graph-traversal` (Multi-graph structure)

**Primary files:** `crates/dfrr_hnsw/src/multi_graph.rs`, `crates/dfrr_hnsw/src/graph.rs`, `docs/dfrr-hnsw.md`

- P11.M1.01 Define `GraphLayer` enum (CallGraph, DependencyGraph, CoChangeGraph)
- P11.M1.02 Define `MultiGraphNode` with cross-graph edge references
- P11.M1.03 Implement multi-graph adjacency storage
- P11.M1.04 Implement cross-graph edge weight computation
- P11.M1.05 Add graph layer configuration (enable/disable per layer)
- P11.M1.06 Implement multi-graph snapshot IO
- P11.M1.07 Add graph layer merging strategy for unified search
- P11.M1.08 Unit test: multi-graph node indexing correctness
- P11.M1.09 Unit test: cross-graph edge correctness
- P11.M1.10 Unit test: single-layer degenerates to standard graph
- P11.M1.11 Integration test: build multi-graph from fixture codebase
- P11.M1.12 Integration test: multi-graph snapshot roundtrip
- P11.M1.13 Add benchmark: multi-graph vs single-graph search latency
- P11.M1.14 Document multi-graph architecture and rationale
- P11.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p11m2-centrality-priors` (Architectural centrality)

**Primary files:** `crates/dfrr_hnsw/src/centrality.rs`, `crates/dfrr_hnsw/src/dfrr/pivots.rs`, `docs/dfrr-hnsw.md`

- P11.M2.01 Define `CentralityScore` type for nodes
- P11.M2.02 Implement PageRank-based centrality computation
- P11.M2.03 Implement betweenness centrality approximation
- P11.M2.04 Wire centrality scores into pivot selection
- P11.M2.05 Add centrality decay for stale nodes
- P11.M2.06 Add centrality update on incremental index changes
- P11.M2.07 Add config for centrality algorithm selection
- P11.M2.08 Unit test: centrality ordering matches expected hierarchy
- P11.M2.09 Unit test: centrality decay reduces scores over time
- P11.M2.10 Unit test: incremental update correctness
- P11.M2.11 Integration test: centrality-weighted search improves relevance
- P11.M2.12 Integration test: centrality persists in snapshot
- P11.M2.13 Add benchmark: centrality-weighted vs uniform pivot selection
- P11.M2.14 Document centrality prior design and tuning
- P11.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p11m3-mcp-query-presets` (MCP query presets)

**Primary files:** `crates/dfrr_hnsw/src/presets.rs`, `crates/ports/src/vectordb.rs`, `docs/dfrr-hnsw.md`

- P11.M3.01 Define `QueryPreset` enum (Find, Impact, History, Explore)
- P11.M3.02 Implement `Find` preset: exact symbol/definition lookup
- P11.M3.03 Implement `Impact` preset: dependency-weighted search
- P11.M3.04 Implement `History` preset: co-change weighted search
- P11.M3.05 Implement `Explore` preset: breadth-first multi-graph traversal
- P11.M3.06 Add preset selection to search config
- P11.M3.07 Wire presets to MCP tool interface
- P11.M3.08 Unit test: each preset produces distinct result ordering
- P11.M3.09 Unit test: unknown preset returns error
- P11.M3.10 Unit test: preset config parsing
- P11.M3.11 Integration test: preset search on fixture codebase
- P11.M3.12 Integration test: MCP tool returns preset-aware results
- P11.M3.13 Add benchmark: preset search vs generic search quality
- P11.M3.14 Document query presets and usage guidance
- P11.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p11m4-auto-query-classifier` (Automatic query classification)

**Primary files:** `crates/dfrr_hnsw/src/classifier.rs`, `crates/dfrr_hnsw/src/presets.rs`, `docs/dfrr-hnsw.md`

- P11.M4.01 Define `QueryClass` prediction types
- P11.M4.02 Implement rule-based classifier (keyword + pattern matching)
- P11.M4.03 Add training data extraction from shadow PQ + Lane 1 logs
- P11.M4.04 Implement lightweight statistical classifier (TF-IDF + logistic)
- P11.M4.05 Add confidence threshold for classification
- P11.M4.06 Add fallback to `Find` preset when confidence low
- P11.M4.07 Wire classifier into search pipeline before preset selection
- P11.M4.08 Unit test: classifier matches known query patterns
- P11.M4.09 Unit test: low confidence falls back correctly
- P11.M4.10 Unit test: training data extraction produces valid features
- P11.M4.11 Integration test: classifier improves search relevance
- P11.M4.12 Integration test: end-to-end query to classify to search
- P11.M4.13 Add benchmark: classified vs unclassified search quality
- P11.M4.14 Document auto-classifier architecture and training
- P11.M4.15 Exit gate: `just pc-full` all green

### Phase 11 E2E Test

**Location:** `tests/e2e/phase11_codebase_native.rs`

**Scenario:** Run multi-graph search with centrality priors and query presets on a fixture codebase.

- P11.E2E.01 Implement codebase-native DFRR E2E

---

## Phase 12 — Hypothesis graph layer (CONDITIONAL on Phase 11, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** Phase 11 structural mode validated. NEVER build concurrently
> with core DFRR (Phase 05). Hypothesis graph nodes as candidate edits / bug locations;
> Dijkstra-Bellman-Ford hybrid traversal over belief space.

### Bridge Tests (validates Phase 11 outputs)

- P12.BT.01 Bridge: Validate Phase 11 multi-graph traversal functional
- P12.BT.02 Bridge: Validate Phase 11 centrality priors computed correctly
- P12.BT.03 Bridge: Validate Phase 11 MCP query presets available

### Milestone 1: `feat/p12m1-hypothesis-graph-types` (Graph types)

**Primary files:** `crates/dfrr_hnsw/src/hypothesis/types.rs`, `crates/dfrr_hnsw/src/hypothesis/mod.rs`, `docs/dfrr-hnsw.md`

- P12.M1.01 Define `HypothesisNode` (candidate edit / bug location)
- P12.M1.02 Define `BeliefScore` type (f32, 0.0..1.0)
- P12.M1.03 Define `HypothesisEdge` with belief propagation weight
- P12.M1.04 Implement `HypothesisGraph` adjacency structure
- P12.M1.05 Add node insertion with initial belief score
- P12.M1.06 Add edge insertion with weight validation
- P12.M1.07 Implement belief score normalization
- P12.M1.08 Unit test: node/edge insertion correctness
- P12.M1.09 Unit test: belief score bounds enforced
- P12.M1.10 Unit test: normalization produces valid distribution
- P12.M1.11 Integration test: build hypothesis graph from search results
- P12.M1.12 Integration test: graph survives serialization roundtrip
- P12.M1.13 Add `HypothesisGraphError` typed variants
- P12.M1.14 Document hypothesis graph design rationale
- P12.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p12m2-belief-scoring` (Belief space scoring)

**Primary files:** `crates/dfrr_hnsw/src/hypothesis/belief.rs`, `crates/dfrr_hnsw/src/hypothesis/types.rs`, `docs/dfrr-hnsw.md`

- P12.M2.01 Implement belief propagation along edges
- P12.M2.02 Implement evidence accumulation from search hits
- P12.M2.03 Add belief decay for unvisited hypotheses
- P12.M2.04 Implement belief conflict resolution (contradictory evidence)
- P12.M2.05 Add belief convergence detection
- P12.M2.06 Add iteration limit for belief propagation
- P12.M2.07 Implement top-k hypothesis extraction by belief score
- P12.M2.08 Unit test: belief propagation reaches steady state
- P12.M2.09 Unit test: evidence accumulation increases belief
- P12.M2.10 Unit test: decay reduces stale beliefs
- P12.M2.11 Integration test: belief scores stabilize on fixture graph
- P12.M2.12 Integration test: top-k extraction matches manual ranking
- P12.M2.13 Add `BeliefScoringConfig` (decay_rate, max_iterations)
- P12.M2.14 Document belief scoring algorithm and convergence properties
- P12.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p12m3-hybrid-traversal` (Dijkstra-Bellman-Ford hybrid)

**Primary files:** `crates/dfrr_hnsw/src/hypothesis/traversal.rs`, `crates/dfrr_hnsw/src/hypothesis/belief.rs`, `docs/dfrr-hnsw.md`

- P12.M3.01 Implement priority queue for Dijkstra-like traversal
- P12.M3.02 Implement negative edge handling via Bellman-Ford relaxation
- P12.M3.03 Add negative cycle detection and reporting
- P12.M3.04 Implement hybrid dispatch: Dijkstra when all edges positive, BF otherwise
- P12.M3.05 Add traversal budget (max nodes expanded)
- P12.M3.06 Implement incremental traversal (resume from checkpoint)
- P12.M3.07 Wire traversal into hypothesis graph search
- P12.M3.08 Unit test: Dijkstra path correctness on positive graph
- P12.M3.09 Unit test: BF handles negative edges correctly
- P12.M3.10 Unit test: negative cycle detected and reported
- P12.M3.11 Integration test: hybrid traversal on mixed-weight graph
- P12.M3.12 Integration test: incremental traversal produces same results
- P12.M3.13 Add benchmark: hybrid vs pure Dijkstra on typical graphs
- P12.M3.14 Document traversal algorithm and complexity analysis
- P12.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p12m4-hypothesis-integration` (Integration + validation)

**Primary files:** `crates/dfrr_hnsw/src/hypothesis/integration.rs`, `crates/dfrr_hnsw/src/search.rs`, `docs/dfrr-hnsw.md`

- P12.M4.01 Wire hypothesis graph into DFRR search pipeline
- P12.M4.02 Add hypothesis-aware ranking in search results
- P12.M4.03 Implement hypothesis pruning (remove low-belief nodes)
- P12.M4.04 Add hypothesis graph persistence to snapshot
- P12.M4.05 Add config for hypothesis graph enable/disable
- P12.M4.06 Add telemetry for hypothesis graph operations
- P12.M4.07 Implement hypothesis graph reset on reindex
- P12.M4.08 Unit test: hypothesis ranking influences result ordering
- P12.M4.09 Unit test: pruning removes low-belief nodes
- P12.M4.10 Unit test: config toggle disables hypothesis graph
- P12.M4.11 Integration test: hypothesis graph end-to-end pipeline
- P12.M4.12 Integration test: hypothesis graph persists across restarts
- P12.M4.13 Add benchmark: search with vs without hypothesis graph
- P12.M4.14 Document hypothesis integration architecture
- P12.M4.15 Exit gate: `just pc-full` all green

### Phase 12 E2E Test

**Location:** `tests/e2e/phase12_hypothesis_graph.rs`

**Scenario:** Build hypothesis graph from DFRR search results, run belief propagation, validate hypothesis ranking and traversal.

- P12.E2E.01 Implement hypothesis graph E2E

---

## Phase 13 — DiskANN hybrid (CONDITIONAL on Phase 10 sharding, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** Phase 10 sharding infrastructure validated.
> Tiered storage (warm RAM + cold SSD); async SSD paging with IOPS budget.
> Practical trigger: index sizes > 50-100M vectors.

### Bridge Tests (validates Phase 12 outputs)

- P13.BT.01 Bridge: Validate Phase 12 hypothesis graph types operational
- P13.BT.02 Bridge: Validate Phase 12 belief scoring converges on test graph
- P13.BT.03 Bridge: Validate Phase 12 hybrid traversal produces valid paths

### Milestone 1: `feat/p13m1-tiered-storage` (Tiered storage abstraction)

**Primary files:** `crates/dfrr_hnsw/src/tiered/store.rs`, `crates/dfrr_hnsw/src/tiered/mod.rs`, `docs/dfrr-hnsw.md`

- P13.M1.01 Define `StorageTier` enum (Hot, Warm, Cold)
- P13.M1.02 Define `TieredStore` trait for tier-aware vector access
- P13.M1.03 Implement RAM-backed hot tier (existing QuantizedVectors)
- P13.M1.04 Implement mmap-backed warm tier (read-only mapped files)
- P13.M1.05 Add tier assignment policy (access frequency based)
- P13.M1.06 Implement tier promotion/demotion logic
- P13.M1.07 Add tier statistics tracking (hit rate per tier)
- P13.M1.08 Unit test: tier assignment correctness
- P13.M1.09 Unit test: promotion/demotion transitions
- P13.M1.10 Unit test: single-tier degenerates to current behavior
- P13.M1.11 Integration test: tiered access on fixture dataset
- P13.M1.12 Integration test: tier stats accumulate correctly
- P13.M1.13 Add `TieredStoreError` typed variants
- P13.M1.14 Document tiered storage architecture
- P13.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p13m2-async-ssd-paging` (Async SSD paging)

**Primary files:** `crates/dfrr_hnsw/src/tiered/paging.rs`, `crates/dfrr_hnsw/src/tiered/cache.rs`, `docs/dfrr-hnsw.md`

- P13.M2.01 Implement page-aligned vector file layout for SSD reads
- P13.M2.02 Implement async page fault handler using tokio::fs
- P13.M2.03 Add page cache with LRU eviction
- P13.M2.04 Implement prefetch hints from graph neighbor lists
- P13.M2.05 Add read-ahead for sequential access patterns
- P13.M2.06 Implement page pin for active search paths
- P13.M2.07 Add page cache size configuration
- P13.M2.08 Unit test: page-aligned layout correctness
- P13.M2.09 Unit test: LRU eviction ordering
- P13.M2.10 Unit test: page pin prevents eviction
- P13.M2.11 Integration test: async paging serves correct vectors
- P13.M2.12 Integration test: prefetch reduces page faults
- P13.M2.13 Add benchmark: cached vs uncached vector access latency
- P13.M2.14 Document async paging design and page cache tuning
- P13.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p13m3-iops-budget` (IOPS budget + throttling)

**Primary files:** `crates/dfrr_hnsw/src/tiered/iops.rs`, `crates/dfrr_hnsw/src/tiered/paging.rs`, `crates/config/src/schema.rs`

- P13.M3.01 Define `IopsBudget` configuration (max_iops, burst_allowance)
- P13.M3.02 Implement token bucket rate limiter for SSD reads
- P13.M3.03 Wire IOPS budget into page fault handler
- P13.M3.04 Implement adaptive throttling based on SSD latency feedback
- P13.M3.05 Add IOPS monitoring and reporting
- P13.M3.06 Add config for IOPS budget per search query
- P13.M3.07 Implement graceful degradation when budget exhausted
- P13.M3.08 Unit test: token bucket rate limiting correctness
- P13.M3.09 Unit test: adaptive throttling reduces rate on high latency
- P13.M3.10 Unit test: budget exhaustion returns partial results gracefully
- P13.M3.11 Integration test: IOPS budget limits page reads
- P13.M3.12 Integration test: monitoring reports accurate stats
- P13.M3.13 Add benchmark: throughput at various IOPS budgets
- P13.M3.14 Document IOPS budget configuration and tuning
- P13.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p13m4-diskann-integration` (DiskANN integration + benchmarks)

**Primary files:** `crates/dfrr_hnsw/src/tiered/diskann.rs`, `crates/dfrr_hnsw/src/search.rs`, `docs/dfrr-hnsw.md`

- P13.M4.01 Wire tiered storage into DfrrKernel search path
- P13.M4.02 Implement tier-aware graph traversal (hot path first)
- P13.M4.03 Add DiskANN-style beam search with SSD paging
- P13.M4.04 Implement snapshot format for tiered index
- P13.M4.05 Add config for DiskANN mode enable/disable
- P13.M4.06 Add memory budget enforcement (RAM tier size limit)
- P13.M4.07 Implement fallback to full-RAM when SSD unavailable
- P13.M4.08 Unit test: tier-aware traversal prefers hot tier
- P13.M4.09 Unit test: memory budget respected
- P13.M4.10 Unit test: fallback to RAM-only works
- P13.M4.11 Integration test: DiskANN search on large fixture dataset
- P13.M4.12 Integration test: tiered snapshot roundtrip
- P13.M4.13 Add benchmark: RAM-only vs DiskANN hybrid search latency
- P13.M4.14 Document DiskANN integration and sizing guidelines
- P13.M4.15 Exit gate: `just pc-full` all green

### Phase 13 E2E Test

**Location:** `tests/e2e/phase13_diskann_hybrid.rs`

**Scenario:** Build tiered index, run DiskANN hybrid search, validate results match RAM-only baseline within tolerance.

- P13.E2E.01 Implement DiskANN hybrid E2E

---

## Phase 14 — Constrained EM / projection clustering (RESEARCH, CONDITIONAL on Phase 12, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** Phase 12 hypothesis graph validated.
> P-step projection for enforcing geometric structure on clusters.
> Applicable to hypothesis graph belief clusters (Phase 12 dependent).
> NOT applicable to Phase 05-09 pruning (different problem class).

### Bridge Tests (validates Phase 13 outputs)

- P14.BT.01 Bridge: Validate Phase 13 tiered storage abstraction functional
- P14.BT.02 Bridge: Validate Phase 13 async SSD paging serves correct data
- P14.BT.03 Bridge: Validate Phase 13 DiskANN integration benchmark available

### Milestone 1: `feat/p14m1-cluster-foundation` (Clustering foundation)

**Primary files:** `crates/dfrr_hnsw/src/cluster/kmeans.rs`, `crates/dfrr_hnsw/src/cluster/mod.rs`, `docs/dfrr-hnsw.md`

- P14.M1.01 Define `ClusterAssignment` type for nodes
- P14.M1.02 Implement k-means clustering on quantized vectors
- P14.M1.03 Add cluster count auto-selection (elbow method)
- P14.M1.04 Implement cluster center computation and updates
- P14.M1.05 Add cluster stability metric (Jaccard between iterations)
- P14.M1.06 Implement cluster persistence in snapshot
- P14.M1.07 Add config for cluster algorithm selection
- P14.M1.08 Unit test: cluster assignment determinism with fixed seed
- P14.M1.09 Unit test: elbow method selects reasonable k
- P14.M1.10 Unit test: stability metric converges
- P14.M1.11 Integration test: clustering on fixture dataset
- P14.M1.12 Integration test: cluster persistence roundtrip
- P14.M1.13 Add `ClusterError` typed variants
- P14.M1.14 Document clustering design and algorithm selection
- P14.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p14m2-p-step-projection` (P-step projection)

**Primary files:** `crates/dfrr_hnsw/src/cluster/projection.rs`, `crates/dfrr_hnsw/src/cluster/kmeans.rs`, `docs/dfrr-hnsw.md`

- P14.M2.01 Implement random projection matrix generation
- P14.M2.02 Implement P-step iterative projection
- P14.M2.03 Add projection dimensionality reduction
- P14.M2.04 Add geometric structure enforcement constraints
- P14.M2.05 Implement projection quality metric (distortion measure)
- P14.M2.06 Add adaptive step count based on convergence
- P14.M2.07 Wire projections into cluster center updates
- P14.M2.08 Unit test: projection preserves relative distances
- P14.M2.09 Unit test: distortion measure decreases over steps
- P14.M2.10 Unit test: convergence detection works
- P14.M2.11 Integration test: projected clustering improves separation
- P14.M2.12 Integration test: projection stable across runs
- P14.M2.13 Add benchmark: projected vs standard k-means quality
- P14.M2.14 Document P-step projection algorithm and theory
- P14.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p14m3-constrained-em` (Constrained EM optimization)

**Primary files:** `crates/dfrr_hnsw/src/cluster/em.rs`, `crates/dfrr_hnsw/src/cluster/projection.rs`, `docs/dfrr-hnsw.md`

- P14.M3.01 Implement E-step: soft cluster assignment with constraints
- P14.M3.02 Implement M-step: cluster center update with projection
- P14.M3.03 Add constraint types (must-link, cannot-link)
- P14.M3.04 Implement constraint satisfaction checking
- P14.M3.05 Add convergence criterion for EM iterations
- P14.M3.06 Implement early stopping when improvement below threshold
- P14.M3.07 Wire constrained EM into hypothesis graph clusters
- P14.M3.08 Unit test: EM converges on well-separated data
- P14.M3.09 Unit test: constraints respected in assignments
- P14.M3.10 Unit test: early stopping triggers correctly
- P14.M3.11 Integration test: constrained EM on fixture dataset
- P14.M3.12 Integration test: EM results improve hypothesis clustering
- P14.M3.13 Add benchmark: constrained vs unconstrained EM quality
- P14.M3.14 Document constrained EM algorithm and parameter tuning
- P14.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p14m4-projection-integration` (Integration + validation)

**Primary files:** `crates/dfrr_hnsw/src/cluster/integration.rs`, `crates/dfrr_hnsw/src/dfrr/rank.rs`, `docs/dfrr-hnsw.md`

- P14.M4.01 Wire projection clustering into rank index construction
- P14.M4.02 Add cluster-aware rank computation using projected clusters
- P14.M4.03 Implement cluster boundary refinement post-EM
- P14.M4.04 Add config for constrained EM enable/disable
- P14.M4.05 Add telemetry for clustering operations
- P14.M4.06 Implement cluster assignment migration on reindex
- P14.M4.07 Add cluster quality dashboard (within-cluster variance)
- P14.M4.08 Unit test: projected clusters improve rank index quality
- P14.M4.09 Unit test: config toggle disables projected clustering
- P14.M4.10 Unit test: cluster quality metrics computed correctly
- P14.M4.11 Integration test: end-to-end projected clustering pipeline
- P14.M4.12 Integration test: cluster migration on reindex
- P14.M4.13 Add benchmark: projected rank index vs standard rank index
- P14.M4.14 Document projection clustering integration architecture
- P14.M4.15 Exit gate: `just pc-full` all green

### Phase 14 E2E Test

**Location:** `tests/e2e/phase14_constrained_em.rs`

**Scenario:** Run constrained EM clustering on fixture dataset, validate cluster quality and rank index improvement.

- P14.E2E.01 Implement constrained EM E2E

---

## Phase 15 — Production hardening + v1.0 release (CONDITIONAL on all prior phases, Exit gates: 64 TODOs)

> **Decision gate prerequisite:** All prior phases complete and validated.
> Safety audit, backward compatibility, performance regression suite, release documentation.

### Bridge Tests (validates Phase 14 outputs)

- P15.BT.01 Bridge: Validate Phase 14 clustering foundation operational
- P15.BT.02 Bridge: Validate Phase 14 P-step projection produces valid results
- P15.BT.03 Bridge: Validate Phase 14 constrained EM converges on test data

### Milestone 1: `feat/p15m1-safety-audit` (Production safety audit)

**Primary files:** `crates/dfrr_hnsw/src/`, `crates/vector/src/mmap.rs`, `docs/mmap-safety.md`

- P15.M1.01 Audit all unsafe blocks with documented invariants
- P15.M1.02 Run cargo-miri on dfrr_hnsw test suite
- P15.M1.03 Run cargo-fuzz on snapshot parsing entry points
- P15.M1.04 Run cargo-fuzz on distance computation functions
- P15.M1.05 Add proptest for graph invariant properties
- P15.M1.06 Add proptest for quantization roundtrip properties
- P15.M1.07 Review all ErrorEnvelope mappings for completeness
- P15.M1.08 Unit test: all error codes are unique and documented
- P15.M1.09 Unit test: all unsafe blocks have SAFETY comments
- P15.M1.10 Integration test: fuzz corpus achieves coverage target
- P15.M1.11 Integration test: miri passes on all unit tests
- P15.M1.12 Add security review checklist for mmap operations
- P15.M1.13 Add SAFETY documentation for all unsafe modules
- P15.M1.14 Document audit findings and resolutions
- P15.M1.15 Exit gate: `just pc-full` all green

### Milestone 2: `feat/p15m2-backward-compat` (Backward compatibility validation)

**Primary files:** `crates/vector/src/snapshot.rs`, `crates/config/src/schema.rs`, `docs/migration-guide.md`

- P15.M2.01 Add v1 snapshot compatibility matrix test
- P15.M2.02 Add v2 snapshot backward compatibility test
- P15.M2.03 Validate config migration from all prior versions
- P15.M2.04 Validate CLI flag backward compatibility
- P15.M2.05 Add deprecation warnings for removed features
- P15.M2.06 Implement graceful fallback for unknown config fields
- P15.M2.07 Add version negotiation for snapshot format
- P15.M2.08 Unit test: v1 config still parses correctly
- P15.M2.09 Unit test: unknown fields produce warnings not errors
- P15.M2.10 Unit test: version negotiation selects correct format
- P15.M2.11 Integration test: upgrade path from v0.1.x to v1.0
- P15.M2.12 Integration test: downgrade produces helpful error
- P15.M2.13 Add migration guide for each version transition
- P15.M2.14 Document backward compatibility guarantees
- P15.M2.15 Exit gate: `just pc-full` all green

### Milestone 3: `feat/p15m3-perf-regression` (Performance regression suite)

**Primary files:** `crates/dfrr_hnsw/benches/`, `crates/vector/benches/`, `docs/perf-baselines.md`

- P15.M3.01 Add automated benchmark regression suite
- P15.M3.02 Add search latency baseline (p50, p95, p99)
- P15.M3.03 Add snapshot load time baseline
- P15.M3.04 Add memory usage baseline per configuration
- P15.M3.05 Add recall@k baseline per kernel configuration
- P15.M3.06 Add regression detection threshold configuration
- P15.M3.07 Wire regression suite into CI (optional gate)
- P15.M3.08 Unit test: baseline recording and comparison logic
- P15.M3.09 Unit test: regression detection triggers on degradation
- P15.M3.10 Unit test: threshold configuration parsing
- P15.M3.11 Integration test: full regression suite runs end-to-end
- P15.M3.12 Integration test: historical baseline comparison works
- P15.M3.13 Add `just bench-regression` target
- P15.M3.14 Document performance baselines and regression policy
- P15.M3.15 Exit gate: `just pc-full` all green

### Milestone 4: `feat/p15m4-release-docs` (Release documentation + tooling)

**Primary files:** `docs/dfrr-hnsw.md`, `docs/vector-kernel.md`, `README.md`, `CHANGELOG.md`

- P15.M4.01 Update README with DFRR kernel documentation
- P15.M4.02 Add complete API documentation for all public types
- P15.M4.03 Add architecture decision records for phases 08-15
- P15.M4.04 Add operator guide for production deployment
- P15.M4.05 Add performance tuning guide with configuration matrix
- P15.M4.06 Add troubleshooting guide for common issues
- P15.M4.07 Update CHANGELOG with all changes since v0.2.0
- P15.M4.08 Add cargo-release configuration for version management
- P15.M4.09 Unit test: all doc examples compile and pass
- P15.M4.10 Unit test: all public types have doc comments
- P15.M4.11 Integration test: cargo doc builds without warnings
- P15.M4.12 Integration test: release checklist automation
- P15.M4.13 Version bump to v1.0.0
- P15.M4.14 Tag and prepare release notes
- P15.M4.15 Exit gate: `just pc-full` all green

### Phase 15 E2E Test

**Location:** `tests/e2e/phase15_release_validation.rs`

**Scenario:** Full release validation: all kernels, all snapshot formats, all CLI flags, performance within baselines.

- P15.E2E.01 Implement release validation E2E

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
  Staging ──[try_promote(threshold)]──> Building ──[await/poll]──> Ready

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
      clusters: HashMap<ClusterId, ClusterDistribution>
    }
    ClusterDistribution {
      distances: BTreeMap<OrderedFloat<f32>, Vec<NodeId>>,
      total_nodes: usize,
      cdf: Vec<(f32, usize)>,  // precomputed at build time
    }

    // O(log K) binary search on precomputed CDF (P05.M1.16-17):
    fn percentile_rank(&self, cluster: ClusterId, distance: f32) -> f32 {
      let dist = &self.clusters[cluster];
      let idx = dist.cdf.partition_point(|&(d, _)| d < distance);
      let count_below = if idx == 0 { 0 } else { dist.cdf[idx - 1].1 };
      count_below as f32 / dist.total_nodes as f32
    }

    // Future (Phase 09): replace percentile_rank entirely with PQ upper bounds:
    //   fn ub(&self, query: &[f32], node: NodeId) -> f32 {
    //     pq_codebook.asymmetric_distance(query, encoded[node])
    //   }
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
