# FOR-5/FOR-6 Implementation + EMD & BED-LLM Primitives Assessment

> **Date**: 2026-03-30
> **Branch**: `feature/bq1-resilience-redesign`
> **Scope**: Close FOR-5/FOR-6, assess EMD normalization upgrade, evaluate BED-LLM primitives for Linear issues

---

## 1. Context — State of Play

### FOR-5 (BQ1 T1): Build-time global CDF + cluster normalization
**Status**: Todo in Linear, but code is substantially implemented.

| Acceptance Criterion | Code State |
|---|---|
| `global_cdf` added to RankIndex build | **Done** — `rank.rs:194`, built at `rank.rs:593` |
| Deterministic cluster scales at build | **Done** — `rank.rs:197`, computed at `rank.rs:594` via `build_cluster_scales()` |
| Serialized in ready-state persistence | **Needs verification** — serde fields exist, deserialize rebuilds if missing (`rank.rs:228-233`) |
| Restore roundtrip | **Needs snapshot test verification** |
| Deterministic for fixed data | **Done** — test at `rank.rs:1221` |

**Current normalization**: `cluster_scale(k) = median_distance(k) / median_distance(global)` — a single scalar per cluster.

### FOR-6 (BQ1 T2): Normalize observations before alpha learning
**Status**: Todo in Linear. Codex attempted and failed. Code is substantially implemented.

| Acceptance Criterion | Code State |
|---|---|
| Cluster scales plumbed into BQ1 path | **Done** — `search.rs:430-432`, `Bq1State.cluster_scale` |
| Rank observations normalized before alpha | **Done** — `search.rs:564`: `normalized_rank = (rank * state.cluster_scale).clamp(0.0, 1.0)` |
| Mixed-cluster no longer collapses | **Needs test** |
| Meaningful-alpha gate deterministic | **Needs test** |
| No unfiltered search regression | **Needs test** |

### FOR-17 (BQ1 T0): ClusterPercentile mode — **Done**
Delivered query-time CDF via `compute_hamming_percentile_cutoff()`. Resolved immediate BQ1 sensitivity at small N. At N=200K, all BQ1 configs converge to identical recall (0.8974).

### Key bench finding
The ~2% DFRR→HNSW recall gap at N=200K is caused by frontier pruning without PQ upper bounds, **not** by BQ1 threshold normalization. `max_iterations` (128→256) is the binding constraint, not BQ1 mode.

---

## 2. EMD Between T1 & T2 Percentile Distributions — Analysis

### TL;DR
**Yes, your intuition is correct.** EMD is the principled upgrade to the current median-ratio normalization. For 1D distributions (which is exactly what cluster CDFs are), EMD simplifies to the Wasserstein-1 distance, and the *optimal transport map* it implies is strictly more expressive than a scalar ratio.

### Why it matters here

**Current approach** (`rank.rs:919-924`):
```
cluster_scale(k) = median(cluster_k) / median(global)
```
This is a **single-point location-shift** correction. It answers: "how much is this cluster's center offset from the global center?"

**Problem**: Two clusters can have identical medians but radically different distributional shapes:
- Cluster A: tight/peaked (low variance) — rank 0.25 means "very close to the boundary between good and great"
- Cluster B: dispersed/flat (high variance) — rank 0.25 means "somewhere in the broad middle"

The median ratio gives both clusters scale=1.0 → no correction → the exact collapse the plan was designed to fix.

### How EMD fixes this

For 1D distributions, EMD = Wasserstein-1 = area between CDFs:
```
W1(F_k, F_global) = ∫ |F_k(x) - F_global(x)| dx
```

But the deeper insight: the **optimal transport map** for 1D distributions IS the quantile function composition:
```
T_k(x) = F_global⁻¹(F_k(x))
```

Meaning: "take distance x from cluster k → find its percentile in cluster k's CDF → map that percentile to the corresponding distance in the global CDF."

### What changes in the code

**Current flow** (scalar multiply):
```rust
// Build-time: one f32 per cluster
cluster_scales: BTreeMap<ClusterId, f32>

// Query-time:
normalized_rank = rank * state.cluster_scale  // search.rs:564
```

**OT-derived flow** (quantile transport table):
```rust
// Build-time: sorted quantile mapping per cluster
// e.g., 101 entries for [0.00, 0.01, ..., 1.00]
cluster_transport: BTreeMap<ClusterId, Vec<(f32, f32)>>

// Query-time:
normalized_rank = transport_lookup(state.cluster_transport, rank)
```

**Build cost**: O(K * resolution) where K = cluster count, resolution = quantile grid (~100 points). Trivial.
**Query cost**: Binary search in ~100-entry array. Cheaper than the existing CDF percentile_rank lookup.
**Determinism**: Fully deterministic — derived from built CDFs at build time.
**Serialization**: Same pattern as existing `cluster_scales` — a `BTreeMap<ClusterId, Vec<QuantileMapEntry>>`.

### Recommendation

**Upgrade FOR-5's normalization surface from median ratio to OT-based quantile transport** as part of closing the issue. Rationale:
1. The acceptance criterion says "deterministic cluster normalization scale factors" — a transport table IS a normalization factor (just richer)
2. It directly addresses the root architectural tension the plan identified: "local observation surface, global decision variable"
3. Build-time only, deterministic, no behavioral change to the existing alpha learning loop
4. The code surgery is small: replace `build_cluster_scales()` output type + replace the `*` in search.rs:564 with a table lookup

---

## 3. BED-LLM Primitives Assessment

### Primitive 2: Sample-then-Filter Belief Updating
**Maps to**: `choose_pivots → seed_frontier → prune_complete_regions`
**Already present**: Yes, structurally isomorphic. The "temperature" = pivot probe_count in `NearestCentroidMultiProbe`.
**Action**: No new issue needed. Refinement folds into FOR-13 (PQ UB) since PQ provides the "belief quality" that makes filtering meaningful.

### Primitive 3: EIG-Maximizing Action Selection (Rao-Blackwellized)
**Maps to**: `pull_small` batch selection in `BucketedFrontier`
**NOT present**: Currently `pull_small` does a k-way merge selecting globally best-ranked candidates. No variance tracking, no information-gain scoring.
**Enhancement**: Track `var_ub` per bucket. Select pulls from `argmax(var_ub * bucket_size / min_ub)` instead of always pulling the lowest-rank candidate.
**Dependency**: Requires PQ UB (FOR-13) to have meaningful upper bounds with measurable variance.
**Slot**: New issue after FOR-13 in "Lane Architecture + PQ Pipeline" milestone.

### Primitive 5: Hypothesis Retention Across Turns
**Maps to**: Completeness marks + visited bitset (negative hypotheses). Missing: positive "hot region" markers.
**Partially present**: DFRR retains "this region is done" but not "this region is hot."
**Enhancement**: When a bucket yields multiple results better than current best, mark neighbors as high-priority. Boost unexplored entries in adjacent buckets.
**Slot**: Phase 12 already plans "belief-scoring" (`feat/p12m2-belief-scoring`). This primitive is a precursor — could land between Phase 09 and Phase 12 as an incremental step.
**Dependency**: Benefits from Primitive 3 (EIG tracking provides the variance signal that identifies "hot" regions).

### Primitive 6: Metric Decoupling (Prior-Likelihood vs Data-Estimation)
**Maps to**: Build with true distance, search with PQ upper bound. Also the GEM pattern (EMD build / Chamfer search).
**Already planned**: FOR-12 (Shadow PQ) + FOR-13 (PQ UB + Cone Pruning) ARE this primitive.
**Future extension**: Generalize `UpperBound` trait to `ub_set()` for multi-vector (qEMD build / qCH search). That's Phase 10+ territory.
**Action**: No new issue needed for single-vector. Multi-vector extension is a future milestone.

### Summary Table

| Primitive | Present? | New Issue? | Slot |
|---|---|---|---|
| P2 (Sample-then-Filter) | Yes | No — folds into FOR-13 | Phase 09 |
| P3 (EIG pull selection) | No | **Yes — new issue** | After FOR-13, in "Lane Arch + PQ" |
| P5 (Hypothesis retention) | Partial | **Yes — new issue** | After P3, before Phase 12 |
| P6 (Metric decoupling) | Planned | No — IS FOR-12/FOR-13 | Phase 08-09 |

---

## 4. Proposed Linear Changes

### New Issue A: `[dfrr/frontier] EIG-guided pull_small with per-bucket UB variance`
- **Milestone**: Lane Architecture + PQ Pipeline
- **Priority**: Normal (3)
- **Blocked by**: FOR-13 (PQ UB)
- **Labels**: `dfrr-kernel`, `Feature`, `bench-gated`
- **Scope**: Add `var_ub` tracking per `FrontierBucket`. Replace pure rank-ordered k-way merge in `pull_small` with EIG-scored selection: `EIG ~ var_ub * bucket_size / min_ub`. Preserve current behavior as fallback when PQ UB is absent.
- **BED-LLM provenance**: Primitive 3 (Rao-Blackwellized action selection)

### New Issue B: `[dfrr/frontier] Hot-region hypothesis boosting for frontier priority`
- **Milestone**: Lane Architecture + PQ Pipeline
- **Priority**: Low (4)
- **Blocked by**: Issue A (EIG pull selection)
- **Labels**: `dfrr-kernel`, `Feature`, `research`
- **Scope**: When a bucket yields multiple candidates better than current best_k, mark its neighborhood as "hot." Boost priority of unexplored entries in adjacent buckets. Precursor to Phase 12 belief-scoring layer.
- **BED-LLM provenance**: Primitive 5 (Hypothesis retention across turns)

### Milestone placement
Both issues slot into "Lane Architecture + PQ Pipeline" after FOR-13, before the Phase 10 concurrency work. This gives the ordering:

```
FOR-11 (IndexState lanes) → FOR-12 (Shadow PQ) → FOR-13 (PQ UB + Cone)
  → Issue A (EIG pull) → Issue B (Hot regions) → Phase 10 (SIMD/rayon)
```

---

## 5. Decisions (Confirmed 2026-03-30)

1. **EMD upgrade in FOR-5** — Replace median-ratio `cluster_scales` with OT-based quantile transport tables
2. **Create Linear issues now** — P3 (EIG pull) and P5 (hot regions) added this session
3. **Resolution configurable** — Fine (201) / Balanced (101, default) / Coarse (51), surfaced as `.env > config.toml > default` into SCA

---

## 6. Implementation Plan

### Step 1: Create Linear issues for P3 and P5
Create both issues in "Lane Architecture + PQ Pipeline" milestone, blocked by FOR-13.

### Step 2: FOR-5 — OT-based normalization upgrade

**Files to modify**:

#### `src/dfrr/rank.rs`
- Add `TransportResolution` enum: `Fine(201)`, `Balanced(101)`, `Coarse(51)` with `Default = Balanced`
- Add `QuantileTransportTable` struct: sorted `Vec<QuantileMapEntry>` where each entry = `(cluster_quantile: f32, global_quantile: f32)`
- Replace `cluster_scales: BTreeMap<ClusterId, f32>` → `cluster_transport: BTreeMap<ClusterId, QuantileTransportTable>`
- Replace `build_cluster_scales()` → `build_cluster_transport(clusters, global_cdf, resolution)`
- Add `QuantileTransportTable::normalize(&self, raw_rank: f32) -> f32` — binary search + linear interpolation
- Keep `cluster_scale()` method as convenience (returns median entry from transport table for backward compat)
- Update deserialization: if `cluster_transport` is missing/empty, rebuild from CDFs (backward compat with existing snapshots)
- Wire `TransportResolution` into `RankIndex::build` as a parameter

#### `src/dfrr/search.rs`
- Wire `TransportResolution` into `DfrrLoopConfig` (new field, default `Balanced`)
- Update `Bq1State`: replace `cluster_scale: f32` → carry `QuantileTransportTable` ref or pre-resolved table
- Replace `search.rs:564` `rank * state.cluster_scale` → `state.transport_table.normalize(rank)`

#### `src/snapshot.rs`
- Verify serialization roundtrip of `QuantileTransportTable`
- Backward compat: rebuild from CDFs on deserialize if missing

#### `src/lib.rs`
- Re-export `TransportResolution` and `QuantileTransportTable` from public API

#### Tests (rank.rs)
- Deterministic transport table for fixed heterogeneous data
- Transport table correctly maps tight cluster vs dispersed cluster differently
- Backward compat: deserialize old format → auto-rebuild transport
- Roundtrip: serialize → deserialize → identical tables

### Step 3: FOR-6 — Transport-based normalization + tests

**Files to modify**:

#### `src/dfrr/search.rs`
- Confirm normalization uses transport table (done in Step 2)
- Add test: mixed-cluster observations no longer collapse to equivalent alpha movement
- Add test: meaningful-alpha gate still deterministic
- Add test: unfiltered search correctness regression

### Step 4: SCA surfacing (out of scope for kernel, note for follow-up)
- `TransportResolution` enum exposed in kernel public API
- SCA config: `transport_resolution: TransportResolution` field on `DfrrSearchConfig`
- SCA env: `VECTOR_DB_DFRR_TRANSPORT_RESOLUTION` → Fine | Balanced | Coarse
- Precedence: env > config.toml > default (Balanced)

### Verification
- `cargo test rank --lib` (transport table determinism + roundtrip)
- `cargo test bq1 --lib` (BQ1 observation normalization via transport)
- `cargo test snapshot --lib` (persistence roundtrip)
- `just pc-full` (full pre-commit gate)

---

## 7. Critical Files

| File | Changes |
|---|---|
| `src/dfrr/rank.rs` | `TransportResolution`, `QuantileTransportTable`, `build_cluster_transport()` |
| `src/dfrr/search.rs` | Wire transport table into BQ1 path, replace scalar multiply |
| `src/snapshot.rs` | Verify roundtrip, backward compat rebuild |
| `src/lib.rs` | Re-export new public types |

## 8. Existing functions to reuse

| Function | Location | Reuse |
|---|---|---|
| `build_global_cdf()` | `rank.rs:888` | Input to transport table construction |
| `percentile_rank_from_cdf()` | `rank.rs:862` | Core of OT map — F_k(x) lookup |
| `median_distance_from_cdf()` | `rank.rs:933` | Backward compat `cluster_scale()` convenience |
| `distance_at_order()` | `rank.rs:947+` | Quantile inversion — F_global⁻¹(q) |
| `ClusterCdfHandle::quantile_boundaries()` | `rank.rs:776+` | Existing quantile computation pattern |
