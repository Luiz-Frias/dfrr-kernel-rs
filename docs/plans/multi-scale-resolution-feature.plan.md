---
name: ""
overview: ""
todos: []
isProject: false
---

# Plan: HoloField-EM + HNSW Multi-Scale Integration

## Context

Large polyglot monorepos produce thousands of chunks that "flat" HNSW treats uniformly — a query like "show me the auth layer" returns the same fine-grained function-level results as "where is `validate_token`?". A `--resolution` CLI flag would let users control search granularity: zoom out for architectural overview or zoom in for implementation detail.

**HoloField-EM** provides the mathematical foundation: GMM clusters create semantically meaningful "altitude layers" in the vector space, and a projection step (Z-step) enforces geometric consistency across resolution levels. This is a strict superset of Phase 14's scope (Constrained EM / projection clustering), which it absorbs entirely.

### Key Research Evidence

**HNSW++ (arxiv:2501.13992, Jan 2025)** proves that data-driven deterministic level assignment improves over random exponential:

- Uses LID (Local Intrinsic Dimensionality) instead of `floor(-ln(rand()) × mL)` for level assignment
- Nodes at cluster boundaries (high LID) go to upper layers → better inter-cluster connectivity
- **Results: +18% recall (NLP), +30% recall (CV), -20% construction time**
- Validates that the navigable small-world property depends on the **neighbor selection heuristic** (diversity), NOT on the randomness of levels

**SPANN (Microsoft Bing)** uses hierarchical balanced clustering + HNSW centroids to achieve coarse-to-fine search at billion scale, proving the IVF-HNSW hybrid pattern works in production.

This evidence supports our approach: replace random level assignment with GMM-informed deterministic assignment, making the HNSW hierarchy itself the resolution hierarchy.

---

## 1. Insertion Points: Two-Phase Deployment (10.5 → 11.5)

**Phase 14 is fully absorbed.** Two new phases land incrementally:

```
Phase 10   — SIMD + concurrency
Phase 10.5 — HoloField-EM: Sidecar (embedding-only clustering)     ← NEW
Phase 11   — Codebase-native DFRR adaptations (multi-graph, centrality)
Phase 11.5 — HoloField-EM: Structural (GMM-informed HNSW levels)   ← NEW
Phase 12   — Hypothesis graph layer (consumes altitude field)
Phase 13   — DiskANN hybrid
Phase 14   — ABSORBED (split across 10.5 + 11.5)
Phase 15   → renumber to 14: Production hardening
```

### Phase 10.5 — "HoloField Sidecar" (validates concept, minimal risk)

**Strategy:** Composition over modification. FlatGraph unchanged. AltitudeField as metadata sidecar.


| What       | Detail                                                               |
| ---------- | -------------------------------------------------------------------- |
| FlatGraph  | **Unchanged** — all nodes at all levels, geometry preserved          |
| Altitude   | Separate `altitude.bin` sidecar with GMM cluster assignments         |
| Resolution | Controls cluster-aware pruning (enterpoint bias + frontier pruning)  |
| Snapshot   | `graph.bin` + `vectors.bin` unchanged, optional `altitude.bin` added |
| Risk       | Low — graceful degradation if altitude absent                        |


**Dependencies:** Hard on Phase 10 (SIMD for fast k-means).

### Phase 11.5 — "HoloField Structural" (graph IS the resolution hierarchy)

**Strategy:** Informed by Phase 10.5 evidence + Phase 11's codebase structure. If the sidecar approach proves value, migrate to structural integration:


| What             | Detail                                                                                                           |
| ---------------- | ---------------------------------------------------------------------------------------------------------------- |
| FlatGraph        | **Modified** — per-level node counts (standard HNSW behavior, dropping "all nodes at all levels" simplification) |
| Level assignment | GMM cluster membership determines node level (like HNSW++ uses LID)                                              |
| Resolution       | Controls **search depth** — how far down the hierarchy to descend                                                |
| Snapshot         | `SnapshotManifest v2` with per-level metadata                                                                    |
| Risk             | Medium — breaking change to FlatGraph; gated by Phase 10.5 evidence                                              |


**Dependencies:** Hard on Phase 10.5 (proven concept); soft on Phase 11 (codebase structure seeds GMM init).

### Why two phases (not one)?

1. **Phase 10.5 delivers value immediately** — embedding-only GMM + sidecar works without codebase structure
2. **Phase 11.5 is conditional on evidence** — only migrate to structural if sidecar proves ≥10% improvement in architectural precision
3. **De-risks the FlatGraph change** — we validate the math before touching the core data structure

### Decision gate between 10.5 → 11.5:


| Phase 10.5 result                                                          | Action                             |
| -------------------------------------------------------------------------- | ---------------------------------- |
| Resolution improves architectural precision ≥10% AND recall regression <2% | Proceed to Phase 11.5 (structural) |
| Marginal improvement (<10%)                                                | Keep sidecar, skip Phase 11.5      |
| No improvement or regression                                               | Revert sidecar, skip both          |


---

## 2. CLI Spec: `--resolution <low|medium|high>`

```
sca search "authentication handling" --resolution low
sca search "error handling patterns" --resolution medium   # default
sca search "validate_token implementation" --resolution high
```


| Resolution         | GMM Components (k) | Semantic Scope      | Use Case                       |
| ------------------ | ------------------ | ------------------- | ------------------------------ |
| `low`              | ~10–50             | Package / subsystem | "Show me the auth layer"       |
| `medium` (default) | ~50–200            | Module / class      | "Find error handling patterns" |
| `high`             | ~200–1000+         | Function / method   | "Where is `validate_token`?"   |


**Default behavior:** `medium` — balances cluster-level insight with file-level detail. User never has to configure it.

### Flow through hexagonal architecture:

```
CLI (bins/cli/src/args.rs)
  --resolution medium → Resolution::Medium enum
    ↓
Config (crates/config/src/schema.rs)
  VectorDbConfig.resolution = Some(SearchResolution::Medium)
    ↓
Infra (crates/infra/src/vectordb_factory.rs)
  passes SearchResolution to LocalVectorDb constructor
    ↓
Kernel (crates/dfrr_hnsw/src/holograph.rs)
  HoloGraph.search(query, ef, ResolutionLevel::Medium)
    ↓
  1. predict_cluster(query, level=medium) → ClusterId
  2. Choose enterpoint from that cluster's medoid
  3. Standard HNSW traversal (unchanged FlatGraph)
  4. Prune results from distant clusters
```

---

## 3. Architecture: Two-Stage Evolution

### Stage A (Phase 10.5): HoloGraph Sidecar — Composition over Modification

FlatGraph stays as-is. Resolution via metadata sidecar.

**New types in `crates/dfrr_hnsw/`:**

`**src/types.rs` — extend with:**

```rust
/// Stable cluster identifier. u16::MAX reserved as sentinel.
pub struct ClusterId(u16);

/// Resolution level for multi-scale search.
pub enum ResolutionLevel { Low, Medium, High }
```

`**src/altitude.rs` — new module:**

```rust
/// Cluster assignment for one node at one resolution level.
pub struct ClusterAssignment {
    pub cluster_id: ClusterId,
    /// Soft membership as fixed-point u16 (0..=65535 → 0.0..=1.0).
    pub membership: u16,
}

/// Precomputed altitude field (GMM output).
pub struct AltitudeField {
    pub k_per_level: [u16; 3],
    pub assignments: Vec<ClusterAssignment>, // node_count × 3
    pub centroids: Vec<f32>,
    pub variances: Vec<f32>,             // diagonal covariance
    pub weights: Vec<f32>,               // mixture weights
}
```

`**src/holograph.rs` — new module:**

```rust
/// Multi-scale graph = FlatGraph + AltitudeField (composition).
pub struct HoloGraph {
    graph: FlatGraph,
    altitude: AltitudeField,
    dimension: usize,
}
```

`**src/gmm.rs` — new module:**

```rust
/// Diagonal-covariance GMM with mini-batch EM.
pub struct DiagonalGmm { /* config */ }

impl DiagonalGmm {
    pub fn fit(vectors: &impl VectorStore, k_per_level: [u16; 3]) -> Result<AltitudeField, AltitudeFieldError>;
}
```

**Snapshot (v1.1 — backward-compatible extension):**

```
manifest.json  — add optional altitude_bytes, altitude_crc32
graph.bin      — UNCHANGED
vectors.bin    — UNCHANGED
altitude.bin   — NEW optional sidecar
```

### Stage B (Phase 11.5): Structural HoloGraph — Graph IS the Resolution Hierarchy

**The insight:** Current `FlatGraph::add_node()` adds every node to EVERY level (simplified vs real HNSW). Standard HNSW only adds a node to levels `0..assigned_level`. This simplification is what prevents us from making levels meaningful.

**The fix:** Modify FlatGraph to support per-level node counts + GMM-informed level assignment.

**Level assignment formula (GMM-based, inspired by HNSW++):**

```
// Instead of: level = floor(-ln(rand()) * mL)        // random
// Use:        level = cluster_depth(node, gmm_tree)   // deterministic

fn assign_level(node: NodeId, gmm: &AltitudeField) -> u8 {
    // Node's "coarsest" cluster determines its max level
    // Nodes in coarse (low-k) clusters → upper levels (navigational highways)
    // Nodes only in fine (high-k) clusters → base level only
    let coarsest = gmm.coarsest_cluster(node); // which resolution level's cluster is most "central"
    match coarsest {
        ResolutionLevel::Low => max_level,       // package-level → top layers
        ResolutionLevel::Medium => max_level / 2, // module-level → middle layers
        ResolutionLevel::High => 0,               // function-level → base only
    }
}
```

**FlatGraph changes:**

```rust
// BEFORE (current): All nodes at all levels
pub struct LevelGraph {
    adjacency: Vec<u32>,  // node_count × max_neighbors — same for every level
}

// AFTER: Per-level node sets
pub struct LevelGraph {
    adjacency: Vec<u32>,    // nodes_in_level × max_neighbors — varies per level
    node_ids: Vec<NodeId>,  // which global node IDs are present at this level
    global_to_local: Vec<Option<u32>>,  // O(1) lookup: global NodeId → local index (or None)
}
```

**Snapshot manifest v2 (per-level metadata):**

```json
{
  "version": 2,
  "dimension": 384,
  "total_node_count": 100000,
  "levels": [
    {"node_count": 100000, "max_neighbors": 32},
    {"node_count": 15000,  "max_neighbors": 16},
    {"node_count": 2000,   "max_neighbors": 8},
    {"node_count": 300,    "max_neighbors": 4}
  ],
  "vector_count": 100000,
  "vector_format": "sq8",
  "graph_bytes": "...",
  "graph_crc32": "..."
}
```

**Geometry validation repair:**

```rust
// BEFORE: node_count × level_count × max_neighbors × 4
fn validate_graph_geometry_v1(manifest: &SnapshotManifest, payload: &[u8]) {
    let expected = node_count * level_count * max_neighbors * 4;
}

// AFTER: sum over levels (nodes_at_level × max_neighbors_at_level × 4)
fn validate_graph_geometry_v2(manifest: &SnapshotManifestV2, payload: &[u8]) {
    let expected: u64 = manifest.levels.iter()
        .map(|l| u64::from(l.node_count) * u64::from(l.max_neighbors) * 4)
        .sum();
}
```

**How `--resolution` maps to search depth in Stage B:**

```
--resolution low    → search only top 2 levels (coarse nodes = packages)
--resolution medium → search down to mid levels (modules)
--resolution high   → search all levels to base (full precision, all functions)
```

No sidecar needed. The graph IS the resolution hierarchy. `--resolution` controls how far down to descend, just like HNSW's `max_level` parameter but semantically meaningful.

### Storage overhead comparison:


| Metric              | Stage A (sidecar)                                  | Stage B (structural)                                        |
| ------------------- | -------------------------------------------------- | ----------------------------------------------------------- |
| Graph storage       | `100K × 3 levels × 32 M × 4` = 38.4 MB (unchanged) | `100K×32 + 15K×16 + 2K×8 + 300×4 = 13.0 MB` (66% reduction) |
| Altitude sidecar    | ~8.4 MB additional                                 | 0 (built into graph)                                        |
| Total               | 46.8 MB                                            | 13.0 MB + centroids ~4 MB = 17 MB                           |
| Relative to vectors | +22% overhead                                      | **-55% savings**                                            |


Stage B is not just architecturally cleaner — it's dramatically more storage-efficient because per-level node counts follow the natural hierarchy (most nodes only at base level).

---

## 4. Altitude Field Computation (Index-Time Only)

**Zero query-time overhead** — altitude field is precomputed and persisted.

### Algorithm: Diagonal GMM + Mini-Batch EM

```
1. After HNSW build completes:
   a. Dequantize all vectors from VectorStore
   b. For each resolution level (low, medium, high):
      - k-means++ initialization (SIMD-accelerated distance)
      - Mini-batch EM (batch_size=1024):
        E-step: soft assignment (diagonal Gaussian posteriors)
        M-step: update means + diagonal covariance + weights
        Z-step: enforce hierarchical containment
               (low-res clusters ⊃ medium-res clusters ⊃ high-res clusters)
      - Hard-assign each node to nearest centroid
   c. Persist AltitudeField to altitude.bin
```

### Performance budget:


| Codebase (chunks) | k_total | EM iterations | Time (with SIMD) |
| ----------------- | ------- | ------------- | ---------------- |
| 1,000             | 260     | 15            | ~180 ms          |
| 10,000            | 620     | 20            | ~4.5 s           |
| 100,000           | 2,350   | 25            | ~85 s            |


**Target:** Altitude computation < 2× HNSW build time for same dataset.

### Key design decisions:

- **Diagonal covariance only** — full covariance is O(k × d²) = ~590KB/cluster at d=384. Diagonal is O(k × d) = ~1.5KB. For code embeddings with near-isotropic within-cluster variance, diagonal captures >95% discriminative info.
- **Mini-batch EM** (1024 nodes/batch) — streaming-friendly, lower peak memory, faster early convergence.
- **Optional PQ-reduced space** — if Phase 09 PQ codebook exists, run EM in 48-dim PQ space for 8× speedup. Acceptable lossy approximation since cluster boundaries are inherently fuzzy.
- **Variance floor** — `max(computed_variance, 1e-6)` per dimension to prevent singularity on degenerate embeddings.

---

## 5. Architectural Note: How `--resolution` Maps to Kernel Behavior

### Stage A: Sidecar (cluster-aware pruning on unchanged graph)

```
User: sca search "authentication" --resolution low

Kernel: HoloGraph (FlatGraph + AltitudeField sidecar)
  1. predict_cluster(query, level=low) → ClusterId(7)
  2. Choose enterpoint from cluster 7's medoid
  3. Standard HNSW traversal (FlatGraph unchanged)
  4. Prune: mark entire clusters "complete" when min_ub ≥ best_true
     → Low: 30 clusters → aggressive pruning → broad, architectural results
     → High: 1000 clusters → fine pruning → precise, function-level results
```

### Stage B: Structural (graph hierarchy IS resolution)

```
User: sca search "authentication" --resolution low

Kernel: StructuralHoloGraph (per-level FlatGraph with GMM-assigned nodes)
  1. Start at top level (300 package-level nodes)
  2. Greedy descend: coarse → medium → STOP (--resolution low caps depth)
  3. Return top-k from reached level

  --resolution medium: descend to level 1 (15K module-level nodes), stop
  --resolution high:   descend to level 0 (100K all nodes), full precision
```

**Stage B's key insight:** `--resolution` directly controls HNSW descent depth — no sidecar, no separate pruning. The graph's level structure IS the semantic hierarchy. This is architecturally identical to how HNSW already works, just with meaningful levels instead of random ones.

### Theoretical grounding

The navigable small-world property requires:

1. Upper layers have sparse, well-connected nodes → GMM centroids satisfy this (representationally diverse)
2. Greedy descent converges → HNSW's diversity heuristic ensures cross-cluster connections
3. Base layer has all nodes → standard HNSW invariant preserved

HNSW++ (Jan 2025) validated this with LID-based levels: the property holds because it depends on neighbor selection diversity, not level randomness. GMM cluster membership is a strictly more informative signal than LID for semantic domains.

---

## 6. Milestone Checklist

### Phase 10.5 — HoloField Sidecar (6 milestones)

#### P10.5-M1: Altitude Field Types + Newtype Plumbing

- `ClusterId(u16)` newtype in `types.rs` following `NodeId` pattern (parse-don't-validate, sentinel at u16::MAX)
- `ClusterIdError` typed enum in `errors.rs`
- `ResolutionLevel` enum in `types.rs`
- `ClusterAssignment` + `AltitudeField` structs in new `altitude.rs`
- `AltitudeFieldError` variants in `errors.rs` (dimension mismatch, empty field, convergence failure)
- `AltitudeField::validate()` checks dimension/count consistency
- Unit tests for all newtype constructors and validation
- **Exit gate:** `cargo nextest run -p semantic-code-dfrr-hnsw --lib`

#### P10.5-M2: HoloGraph Sidecar Wrapper

- `HoloGraph` struct in new `holograph.rs` (wraps `FlatGraph` + `AltitudeField`)
- `HoloGraph::new()` with invariant checking (node_count matches, dimension matches)
- `HoloGraph::predict_cluster(query, level)` — nearest centroid at target resolution
- `HoloGraph::cluster_medoid(cluster, level)` — representative node for enterpoint bias
- `HoloGraph::prune_by_altitude(candidates, cluster, level)` — filter distant clusters
- Feature-gate: `#[cfg(feature = "holofield")]`
- Re-export from `lib.rs`
- Unit + property tests; all existing FlatGraph tests unchanged
- **Exit gate:** `cargo nextest run -p semantic-code-dfrr-hnsw` all green

#### P10.5-M3: Diagonal GMM Engine

- `DiagonalGmm` struct in new `gmm.rs` with config (max_iterations, convergence_threshold, batch_size)
- `DiagonalGmm::fit(vectors, k_per_level)` → `Result<AltitudeField, AltitudeFieldError>`
- k-means++ initialization with SIMD distance
- Mini-batch E-step (configurable batch_size, default 1024)
- M-step with diagonal covariance + variance floor (1e-6)
- Z-step: hierarchical containment enforcement (low ⊃ medium ⊃ high via greedy parent assignment)
- Convergence: relative log-likelihood delta < 1e-4
- Auto k-selection heuristic: `sqrt(n)` for medium, `sqrt(n)/4` for low, `sqrt(n)*2` for high (overridable)
- Optional PQ-reduced space EM (if Phase 09 codebook available)
- Unit tests with synthetic Gaussian clusters; property test: altitude field passes `validate()`
- **Exit gate:** GMM converges on synthetic data within 20 iterations

#### P10.5-M4: Snapshot Extension (v1.1)

- `ALTITUDE_FILE_NAME = "altitude.bin"` constant in `snapshot.rs`
- Extend `SnapshotManifest` with optional `altitude_bytes: Option<u64>` and `altitude_crc32: Option<u32>`
- `write_altitude_snapshot()` + `read_altitude_snapshot()` functions
- Backward compatibility: snapshots without `altitude.bin` → `altitude: None`
- CRC32 validation for altitude payload
- Geometry validation: assignment count = node_count × 3
- Integration test: snapshot roundtrip with + without altitude field
- **Exit gate:** Old snapshots load without altitude; new snapshots persist and restore

#### P10.5-M5: Config + CLI Integration

- `SearchResolution` enum in `crates/config/src/schema.rs` (alongside `VectorSearchStrategy`)
- `resolution: Option<SearchResolution>` field in `VectorDbConfig`
- `--resolution <low|medium|high>` flag in `Commands::Search` (`bins/cli/src/args.rs`)
- Wire through `VectorDbCliOverridesArgs` → JSON override builder
- Optional `[vectorDb.holofield]` config section: `enabled`, `kLow`, `kMedium`, `kHigh`
- Validation: resolution ignored when holofield disabled; warn user
- Config JSON schema generation includes new fields
- **Exit gate:** `just check` passes; `sca search --resolution low --query "test"` parses correctly

#### P10.5-M6: Kernel Integration + Evidence Collection

- Wire `HoloGraph` into `VectorKernel` trait (Phase 06) search path
- Resolution-aware search in local vector DB adapter
- Benchmark: recall@10 at each resolution level on this repository
- Benchmark: altitude computation time vs HNSW build time (target: < 2×)
- Recall regression guard: resolution=high must match baseline DFRR within ±2%
- A/B: search with vs without altitude at medium resolution
- **Collect evidence for Phase 11.5 decision gate:** architectural precision improvement %
- **Exit gate:** `just check-all` passes; benchmarks documented; decision gate data collected

### Phase 11.5 — HoloField Structural (4 milestones, conditional on Phase 10.5 evidence)

#### P11.5-M1: FlatGraph Per-Level Node Counts

- Add `node_ids: Vec<NodeId>` to `LevelGraph` (which global IDs are present at this level)
- Add `global_to_local: Vec<Option<u32>>` for O(1) lookup
- Modify `FlatGraph::add_node_at_level(level: u8)` — node only added to levels 0..level
- Preserve `add_node()` as "add to all levels" for backward compatibility
- Update `neighbor_slice()` / `neighbor_slice_mut()` to use local indexing
- Property test: base level (0) always contains all nodes
- **Exit gate:** All existing Phase 03/04 tests pass with `add_node()` (backward compat)

#### P11.5-M2: GMM-Informed Level Assignment

- `GmmLevelAssigner` trait: `fn assign_level(&self, node: NodeId, altitude: &AltitudeField) -> u8`
- Implementation: coarsest cluster membership → level (HNSW++-inspired)
- Refinement: use Phase 11's codebase structure (call graph centrality) to bias level assignment
- Deterministic: same GMM + same node → same level (fixed seed)
- Unit test: level population follows expected hierarchy (few at top, many at base)
- **Exit gate:** Level assignment produces valid per-level node counts

#### P11.5-M3: SnapshotManifest v2 (Per-Level Metadata)

- `SnapshotManifestV2` with `levels: Vec<LevelManifest>` (per-level node_count, max_neighbors)
- Geometry validation: `Σ_l(nodes_at_level × max_neighbors × 4) == graph_bytes`
- Backward compat: v1 manifest loads as "all nodes at all levels" (current behavior)
- v1 → v2 upgrade helper (recompute per-level metadata from flat structure)
- CRC32 for graph payload (unchanged algorithm, different expected size)
- Integration test: v1 snapshot loads in v2 code; v2 snapshot roundtrips
- **Exit gate:** Old v1 snapshots still load; new v2 snapshots validate correctly

#### P11.5-M4: Structural Search + Resolution-as-Depth

- Modify HNSW search to accept `max_descent_level: u8` parameter
- `--resolution low` → `max_descent_level = max_level - 1` (stop at coarse)
- `--resolution medium` → `max_descent_level = max_level / 2` (stop at mid)
- `--resolution high` → `max_descent_level = 0` (descend to base, full precision)
- Remove altitude.bin sidecar dependency (graph IS the hierarchy now)
- Benchmark: compare Stage A (sidecar) vs Stage B (structural) on same dataset
- **Exit gate:** Stage B recall ≥ Stage A; storage ≤ 50% of Stage A

---

## 7. Risks + Mitigations


| Risk                                                 | Impact                           | Mitigation                                                                                                                                       |
| ---------------------------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Wrong k values** produce meaningless clusters      | Search at wrong granularity      | Auto k-selection via silhouette score; config override `[vectorDb.holofield]`; Stage A validates before Stage B commits                          |
| **EM divergence** on degenerate embeddings           | Altitude field unusable          | Variance floor (1e-6); existing `min_norm_squared` rejects degenerate vectors; `ConvergenceError` variant                                        |
| **GMM-based levels break NSW property**              | Greedy descent fails to converge | HNSW++ proves data-driven levels work; diversity heuristic is the real guarantor; A/B test in Phase 10.5-M6 validates before Phase 11.5          |
| **FlatGraph per-level change breaks existing tests** | Phase 03/04 regression           | Stage B preserves `add_node()` as "add to all levels"; backward compat is a hard constraint                                                      |
| **Snapshot v2 migration**                            | Old snapshots break              | v1 manifests load as "uniform levels" (current behavior); no forced migration                                                                    |
| **Phase 10 SIMD delay** blocks GMM                   | Too slow without SIMD            | Generic distance trait with scalar fallback; mini-batch + PQ-reduced makes scalar tolerable for <10K chunks; `holofield.enabled = false` opt-out |
| **Resolution × search strategy combinatorics**       | 9 code paths                     | Resolution is orthogonal — pre/post filter in Stage A; depth-cap in Stage B. Zero combinatorial explosion either way.                            |


---

## 8. Critical Files


| File                                | Phase 10.5 role                                | Phase 11.5 role                                      |
| ----------------------------------- | ---------------------------------------------- | ---------------------------------------------------- |
| `crates/dfrr_hnsw/src/types.rs`     | Add `ClusterId`, `ResolutionLevel`             | Unchanged                                            |
| `crates/dfrr_hnsw/src/errors.rs`    | Add `AltitudeFieldError`, `ClusterIdError`     | Unchanged                                            |
| `crates/dfrr_hnsw/src/lib.rs`       | Add module declarations + re-exports           | Add structural modules                               |
| `crates/dfrr_hnsw/src/altitude.rs`  | **NEW** — `AltitudeField`, `ClusterAssignment` | Reused by level assigner                             |
| `crates/dfrr_hnsw/src/holograph.rs` | **NEW** — `HoloGraph` sidecar wrapper          | Evolve to structural wrapper                         |
| `crates/dfrr_hnsw/src/gmm.rs`       | **NEW** — `DiagonalGmm` engine                 | Reused; feeds level assignment                       |
| `crates/dfrr_hnsw/src/graph.rs`     | **UNCHANGED**                                  | **MODIFIED** — per-level node counts, local indexing |
| `crates/dfrr_hnsw/src/snapshot.rs`  | Extend manifest v1.1 (optional altitude)       | **MODIFIED** — manifest v2 (per-level metadata)      |
| `crates/config/src/schema.rs`       | Add `SearchResolution`, holofield config       | Unchanged                                            |
| `bins/cli/src/args.rs`              | Add `--resolution` flag                        | Unchanged                                            |
| `crates/dfrr_hnsw/Cargo.toml`       | Add `holofield` feature flag                   | Unchanged                                            |


---

## 9. Verification

### Phase 10.5 verification

**Unit tests:**

- All newtype constructors reject invalid input (ClusterId sentinel, out-of-range)
- AltitudeField::validate() catches dimension/count mismatches
- GMM converges on synthetic Gaussian blobs within 20 iterations
- Snapshot roundtrip with and without altitude field

**Property tests:**

- Every node in AltitudeField has exactly 3 assignments (one per level)
- Hierarchical containment: each medium cluster maps to exactly one low cluster
- Determinism: same input + fixed seed → identical clusters

**Integration tests:**

- Full pipeline: build HNSW → compute altitude → snapshot → reload → search at each resolution
- Backward compat: old snapshot (no altitude.bin) loads and searches without error
- CLI: `sca search --resolution low|medium|high` produces results at expected granularity

**Benchmarks (feeds Phase 11.5 decision gate):**

- Altitude computation < 2× HNSW build time
- Recall@10 regression < 2% at resolution=high vs no-altitude baseline
- Memory: altitude sidecar < 25% of vector payload size
- **Architectural precision** at resolution=low: measure % of top-K from entry points / interfaces

### Phase 11.5 verification (conditional)

**Unit tests:**

- FlatGraph with per-level node counts: base level has all nodes
- `add_node()` backward compat: adds to all levels (existing behavior preserved)
- `add_node_at_level(l)`: node appears at levels 0..l only
- GMM level assignment: coarse cluster → high level, fine cluster → low level
- SnapshotManifest v2: per-level geometry validation passes

**Integration tests:**

- v1 snapshot loads in v2 code (backward compat)
- v2 snapshot roundtrip with per-level node counts
- Stage A vs Stage B: same query, same dataset, compare recall + storage

**Benchmarks:**

- Stage B storage ≤ 50% of Stage A (structural hierarchy is more compact)
- Stage B recall ≥ Stage A at all resolution levels
- HNSW build time with GMM levels ≤ 1.5× build time with random levels

### Quality gate (both phases)

- `just pc-full` all green
- `just check-all` passes

---

## 10. Research References

- [HNSW++ (Dual-Branch with LID-Driven Optimization)](https://arxiv.org/abs/2501.13992) — Proves data-driven deterministic level assignment improves recall +18-30%
- [SPANN (Microsoft)](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/11/SPANN_finalversion1.pdf) — Hierarchical balanced clustering + HNSW centroids at Bing scale
- [Vespa HNSW-IF Hybrid](https://blog.vespa.ai/vespa-hybrid-billion-scale-vector-search/) — Production billion-scale hybrid with HNSW over centroids
- [Distribution-Aware HNSW](https://arxiv.org/html/2512.06636v1) — Adaptive per-query ef based on distance distribution (complements our approach)
- [Constrained EM with Projection](https://www.researchgate.net/publication/257338034_Constrained_EM_algorithm_with_projection_method) — Z-step theoretical foundation for manifold projection in EM
- [RoarGraph](https://arxiv.org/abs/2408.08933) — Projected bipartite graph for cross-modal search (relevant for future multi-modal code search)
