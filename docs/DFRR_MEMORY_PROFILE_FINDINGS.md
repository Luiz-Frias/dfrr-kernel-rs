# DFRR Kernel Memory Profile Findings

> **Date**: 2026-03-26
> **Context**: Live profiling of `bench-run-all.sh` 600K-vector scaling sweep + synthetic RSS measurement
> **Branch**: `feature/dfrr_kernel/main` (SCA), `main` (dfrr-kernel-rs)

---

## Executive Summary

The DFRR kernel build pipeline for 600K vectors at 384-dim consumes **12.9 GB peak RSS**. This is a compound allocation: ~7.4 GB for the mandatory HNSW `VectorIndex` (used as vector source) plus ~2.4 GB for the DFRR `FlatGraph` + auxiliary structures, plus ~3 GB of fragmentation/RSS ratchet from freed temporaries.

**Key findings:**
1. The DFRR graph build has **zero BLAS/SIMD acceleration** — pure scalar Rust distance loop
2. There are **4 redundant copies** of vector data in memory simultaneously
3. The `VectorKernel` trait tightly couples DFRR to `VectorIndex`, forcing HNSW construction even for DFRR-only builds
4. `materialize_vectors()` in `build.rs` creates a 5th vector representation (`Vec<Vec<f32>>`) adding ~893 MB and 600K heap allocations

---

## Process Architecture (Active Benchmark)

```
bench-run-all.sh (PID 34328, shell orchestrator)
  └─ bench-scaling-sweep.sh (PID 34345)
       └─ bench-runner (PID 68455, Rust orchestrator, idle)
            └─ materialize-dfrr-ready-state (PID 69715, 95% CPU, 12.9 GB RSS)
```

Python layer (`bench-build-prebuilt-subset.py`) and HNSW materializer (`materialize-subset-hnsw`) had already exited at time of sampling.

---

## Sample Profile: HNSW Build (PID 59846, completed)

| Metric | Value |
|--------|-------|
| Binary | `materialize-subset-hnsw` |
| Dataset | 600K vectors, 384-dim, f32 |
| Peak RSS | **7.4 GB** |
| Threads | 1 (main only) |
| Hot function | `hnsw_rs::Hnsw::search_layer` (82%) |
| Distance impl | `DistAccelerateCosine` → `cblas_sdot` (Apple BLAS) |
| CPU profile | 74% in BLAS distance computation |

## Sample Profile: DFRR Build (PID 69715, active)

| Metric | Value |
|--------|-------|
| Binary | `materialize-dfrr-ready-state` |
| Dataset | 600K vectors, 384-dim, f32 |
| Peak RSS | **12.9 GB** (includes HNSW + DFRR) |
| Threads | 1 (main only) |
| Hot function | `HnswBuilder::insert_node` in `build.rs` (100%) |
| Distance impl | **Scalar Rust loop** — no BLAS, no SIMD |

### DFRR Build Hot-Path Breakdown (2139 samples, 3s)

| Function | Source | Samples | % |
|----------|--------|---------|---|
| `search_level` (neighbor search) | `build.rs:447` | 920 | 43% |
| `select_neighbors_heuristic` (pruning) | `build.rs:458` → `:573-578` | 872 | 41% |
| `greedy_descent` | `build.rs:432` | 131 | 6% |
| `Vec<NodeId> realloc` | `build.rs:447` via `RawVec::grow_one` | 24 | 1% |
| `BinaryHeap` ops | `build.rs:447` | 11 | 0.5% |

---

## Memory Breakdown: 12.9 GB Decomposition

### Phase A — HNSW VectorIndex Build (`materialize-dfrr-ready-state.rs:74-98`)

| Allocation | Source | Size | Lifetime |
|---|---|---|---|
| `exact_rows` (disk read) | `:74` | ~879 MB | Entire function |
| `records_with_origins` (copies) | `:84-95` | ~879 MB | Consumed by insert, RSS persists |
| `VectorIndex` (hnsw_rs internals) | `:82-98` | ~5.6 GB | Entire function |
| **Phase A total** | | **~7.4 GB** | |

### Phase B — DFRR Build (`kernel.rs:928-1007`)

| Allocation | Source | Size | Lifetime |
|---|---|---|---|
| `Float32Vectors` (copy from VectorIndex) | `kernel.rs:949` | ~879 MB | Persists in DfrrReadyState |
| `BinaryVectors` | `kernel.rs:955` | ~29 MB | Persists |
| `FlatGraph` (16 levels × 600K × 16 neighbors × 4B) | `kernel.rs:958` | ~586 MB | Persists |
| `materialize_vectors` Vec<Vec<f32>> | `build.rs:339` | ~893 MB | During build only |
| `BuildIterationState` | `build.rs:341` | ~2.4 MB | During build |
| **Phase B addition** | | **~2.4 GB** | |

### Unaccounted (~3.1 GB)

- RSS ratchet from freed `records_with_origins` (~879 MB)
- Malloc fragmentation (MALLOC_SMALL 9.9G virtual, 600K individual Vec allocations)
- Malloc zone metadata (~106 MB)

---

## Index Footprint (DFRR Snapshot on Disk)

DFRR snapshot = **166.7%** of raw vector data.

| File | Formula | Size (600K @ 384d) | % of raw |
|------|---------|---------------------|----------|
| `vectors.bin` | N × dim × 4 | 884,736,000 | 100.0% |
| `graph.bin` | levels × N × max_neighbors × 4 | 614,400,000 | 66.7% (16 levels) |
| `manifest.json` | metadata | ~350 | 0.0% |
| **Total** | | **~1,499 MB** | **166.7%** |

---

## Graph Architecture

**`FlatGraph` IS a multi-level HNSW graph.** "Flat" refers to storage layout (contiguous `Vec<u32>` per level), not graph topology. The DFRR innovation is in the **search algorithm** (pivotized bucketed frontier with rank-percentile routing), not the graph structure.

| Component | Where | What it does |
|-----------|-------|--------------|
| `FlatGraph` | `graph.rs:270` | Multi-level HNSW adjacency in flat arrays |
| `build_graph()` | `build.rs:61` | Standard HNSW insertion (deterministic) |
| `reorder_graph()` | `reorder.rs` | RCM cache-locality reordering post-build |
| `dfrr_search()` | `dfrr/search.rs:895` | DFRR search loop on the HNSW graph |
| `RankIndex` | `dfrr/rank.rs` | Per-cluster distance CDFs for frontier routing |
| K-means++ clustering | `dfrr/clustering.rs:10` | Default centroid selection for RankIndex |

---

## Performance Gaps Identified

### 1. No BLAS in Graph Build (`build.rs:797-829`)

The `distance()` function is a pure scalar loop:
```rust
for (l, r) in left_row.iter().zip(right_row.iter()) {
    dot += l * r;
    left_norm_sq += l * l;
    right_norm_sq += r * r;
}
```

Meanwhile, search paths use `accelerate::dot_f32()` → `cblas_sdot`. Estimated 3-5x speedup from switching.

### 2. Redundant Vector Copies

4 simultaneous representations of the same 879 MB vector data:

| # | Type | Location | Eliminable? |
|---|------|----------|-------------|
| 1 | `ExactVectorRowSource` | `materialize-dfrr-ready-state.rs:74` | Drop after insert |
| 2 | `hnsw_rs` internal | Inside `VectorIndex` | Eliminate with decoupled VectorSource |
| 3 | `Float32Vectors` | `kernel.rs:949` (DFRR state) | Keep — this IS the DFRR store |
| 4 | `Vec<Vec<f32>>` | `build.rs:339` (`materialize_vectors`) | Replace with `VectorStore` trait calls |

### 3. Tight VectorKernel ↔ VectorIndex Coupling

`VectorKernel::warm(&self, index: &VectorIndex, ...)` hardcodes `VectorIndex` as the source. DFRR must receive a fully-built HNSW index (~7 GB) just to read vector data from it, then builds its own graph.

### 4. Missing Design-Doc Features Affecting Recall

| Feature | Status | Impact |
|---------|--------|--------|
| PQ/OPQ upper bounds | Not implemented | No region pruning — frontier is a "bucketed heap" |
| Sketches (SRP/PCA-sign) | Not implemented | No pre-filtering |
| Landmarks | Not implemented | No landmark-based pivot routing |

Per design doc: "Frontier pruning only pays off when UB is meaningful."

---

## Optimization Opportunities

| Optimization | Savings | Difficulty | Where |
|---|---|---|---|
| Wire `accelerate::dot_f32` into `build.rs::distance()` | ~3-5x build speedup | Trivial | `build.rs:797-829` |
| Pre-normalized distance (skip `norm_sq`) | ~33% distance compute | Trivial | `build.rs:815-822` |
| Replace `materialize_vectors()` with `VectorStore` | ~893 MB + 600K allocs | Medium | `build.rs:339` |
| Drop `exact_rows` before DFRR warm | ~879 MB | Trivial | `materialize-dfrr-ready-state.rs` |
| Decouple `VectorSource` from `VectorIndex` | ~5.6 GB (no HNSW needed) | Large | `VectorKernel` trait |

---

## Reproducibility

```bash
# Sample active process
sample <PID> 5 -file /tmp/sample.txt

# vmmap memory summary
vmmap -summary <PID>

# Run synthetic profiling
cd ~/CursorAI/dfrr-kernel-rs
cargo build --release --example memory_profile
./scripts/profile-memory.sh --sizes "1000 5000 10000 25000 50000" --dim 384
```

---

## Validated Profiling Data (Synthetic)

| mode | count | dim | peak_rss_mb | build_time_sec |
|------|-------|-----|-------------|----------------|
| dfrr | 100 | 384 | 6.5 | 0.04 |
| hnsw | 100 | 384 | 6.9 | 0.00 |
| dfrr | 1000 | 384 | 11.5 | 1.15 |
| hnsw | 1000 | 384 | 13.5 | 0.22 |

Full-scale results (1K-50K) pending watchdog completion.
