# DFRR v3 Filtered Context (Phase 01 Full + Phase 02-09 Directional)

Source: `.cursor/plans/dfrr_v3.roadmap.plan.md`

## Filtering Rules
- Keep full milestone/task detail for Phase 01.
- For Phases 02-09 keep directional headings only (no individual tasks).
- Exclude Phase 10+ details from this context file.

## Core Context (Goals, Architecture, Policy, Decision Gate Framework)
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


## Phase 01 (Full Detail Retained)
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


## Phase 02-09 Directional Map (Headings Only)
## Phase 02 — hnsw_rs path optimized (Exit gates: 60 TODOs)
### Bridge Tests (validates Phase 01 outputs)
### Milestone 1: `feat/p2m1-vectorindex-v2` (VectorIndex integration)
### Milestone 2: `feat/p2m2-localdb-snapshot-v2` (Adapter integration)
### Milestone 3: `feat/p2m3-u8-search-investigation` (u8 search)
### Milestone 4: `feat/p2m4-snapshot-metrics` (Stats and limits)
### Phase 02 E2E Test
## Phase 03 — Experimental dfrr_hnsw crate scaffolding (Exit gates: 60 TODOs)
### Bridge Tests (validates Phase 02 outputs)
### Milestone 1: `feat/p3m1-dfrr-crate-skeleton` (New crate)
### Milestone 2: `feat/p3m2-flat-graph` (Flat adjacency)
### Milestone 3: `feat/p3m3-quantized-vectors` (Vector storage)
### Milestone 4: `feat/p3m4-dfrr-snapshots` (DFRR snapshot IO)
### Phase 03 E2E Test
## Phase 04 — HNSW build + baseline search (Exit gates: 60 TODOs)
### Bridge Tests (validates Phase 03 outputs)
### Milestone 1: `feat/p4m1-hnsw-build` (Insert/build)
### Milestone 2: `feat/p4m2-baseline-search` (Search correctness)
### Milestone 3: `feat/p4m3-memory-safety` (Safety hardening)
### Milestone 4: `feat/p4m4-dfrr-integration-tests` (Coverage)
### Phase 04 E2E Test
## Phase 05 — DFRR search loop with rank-based frontier (Exit gates: 75 TODOs)
### Bridge Tests (validates Phase 04 outputs)
### Milestone 1: `feat/p5m1-rank-index` (Per-cluster rank computation)
### Milestone 2: `feat/p5m2-bucketed-frontier-ranked` (Rank-based bucketed frontier)
### Milestone 3: `feat/p5m3-index-state-cutover` (Lane Architecture — IndexState)
### Milestone 4: `feat/p5m4-pivot-selection` (Pivots)
### Milestone 5: `feat/p5m5-dfrr-loop-ranked` (Core DFRR loop with rank-based frontier)
### Phase 05 E2E Test
## Phase 06 — Integration and feature gating (Exit gates: 60 TODOs)
### Bridge Tests (validates Phase 05 outputs)
### Milestone 1: `feat/p6m1-kernel-trait` (Kernel abstraction)
### Milestone 2: `feat/p6m2-localdb-kernel-selection` (Adapter switch)
### Milestone 3: `feat/p6m3-snapshot-interoperability` (Kernel-aware snapshots)
### Milestone 4: `feat/p6m4-cli-experimental-toggle` (CLI surface)
### Phase 06 E2E Test
## Phase 07 — Performance validation + docs (Exit gates: 60 TODOs)
### Bridge Tests (validates Phase 06 outputs)
### Milestone 1: `feat/p7m1-benchmarks` (Perf harness)
### Milestone 2: `feat/p7m2-observability-metrics` (DFRR stats)
### Milestone 3: `feat/p7m3-e2e-suite` (End-to-end coverage)
### Milestone 4: `feat/p7m4-docs-release` (Docs + release notes)
### Phase 07 E2E Test
## ═══ VERSION BUMP: v0.2.0 ═══
## Phase 08 — Shadow PQ instrumentation (UNCONDITIONAL, Exit gates: 64 TODOs)
### Bridge Tests (validates Phase 07 outputs)
### Milestone 1: `feat/p8m1-pq-codebook-core` (PQ codebook training)
### Milestone 2: `feat/p8m2-shadow-pq-collector` (Lane 3 instrumentation)
### Milestone 3: `feat/p8m3-tightness-dashboard` (Decision gate data)
### Milestone 4: `feat/p8m4-pq-telemetry-integration` (Telemetry + config surface)
### Phase 08 E2E Test
## ═══ DECISION GATE: PQ Integration ═══
## Phase 09 — PQ upper bounds + cone-based pruning (CONDITIONAL, Exit gates: 64 TODOs)
### Bridge Tests (validates Phase 08 outputs)
### Milestone 1: `feat/p9m1-pq-upper-bound-trait` (UB integration)
### Milestone 2: `feat/p9m2-cone-pruning` (Directional gating) — *Phase 09A/B only*
### Milestone 3: `feat/p9m3-combined-pruning-benchmark` (Validation)
### Milestone 4: `feat/p9m4-pruning-config-surface` (Pruning configuration + regression guards)
### Phase 09 E2E Test
