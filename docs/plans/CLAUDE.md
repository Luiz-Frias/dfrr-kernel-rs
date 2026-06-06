# CLAUDE.md — `docs/plans/` Mental Model & Vocabulary

This file seeds the framing needed to work on any plan doc in this directory. Read it first; every plan here assumes this shared model. When in doubt about a term or architectural shape, resolve it from this document, not from folklore.

---

## Core Mental Model: Splats over a Point Cloud, Mesh-Net Graph Alongside

The DFRR index is best visualized as **a constellation of stars in a nebula** — every embedding is a point in high-dimensional space (the "cloud"). Two parallel structures live *over* that same point cloud:

1. **Graph mesh** — edges connect nearby points for local traversal. This is the HNSW-style `FlatGraph` in `src/graph.rs`. Captures **navigability**: "where can I go from here?"
2. **Gaussian splats** — probabilistic volumes (mean + covariance + weight) that wrap regions of high point density. This is the `AltitudeField` from `multi-scale-resolution-feature.plan.md`. Captures **density**: "where are points concentrated?"

**Critical framing**: splats and graph are **siblings**, not nested. The graph does not "contain" the splats; the splats are not "draped over" the graph. Both are derived from the same point cloud by different operators (proximity edges vs density EM). The `HoloGraph` is their composition at query time, not their hierarchy.

### The Resolution Axis = Cell Division / Splat Fission

Resolution is not "more clusters vs fewer clusters" — it's **the same manifold re-partitioned at finer granularity**. Think of a splat at low resolution as a fuzzy blob wrapping an entire package; at higher resolution it fissions into children that wrap modules; at the highest resolution it has fissioned further into children wrapping functions.

Key invariant: **conservation of matter across fission**. A parent splat's volume is the union of its children's volumes. The Z-step in the EM plan enforces this as *hierarchical containment*: `low ⊃ medium ⊃ high`. Before fission, a boundary is a fuzzy membrane; post-fission, two children have stable membranes of their own.

The engineering discretizes the continuous resolution axis to three levels (`ResolutionLevel::{Low, Medium, High}`) for snapshot simplicity. The underlying mathematics is continuous — `k` (number of GMM components) can in principle be any positive integer, and the field can be computed at any `k`.

### Grounding in Published Research

The splat framing is **Gaussian Splatting** (Kerbl et al., SIGGRAPH 2023), adapted from 3D scene rendering to vector-space indexing:

- In 3D rendering: splats are fit to multi-view image observations via gradient descent.
- In DFRR: splats are fit to the embedding point cloud via expectation-maximization.
- Same mathematical object (`N(μ, Σ)`), same optimization shape, different target.

The multi-scale extension (hierarchical splats at varying resolution) mirrors how LOD (level-of-detail) rendering works in modern graphics pipelines: coarse splats for far views, fine splats for close inspection.

Reference: [HNSW++ (arxiv:2501.13992)](https://arxiv.org/abs/2501.13992) validated that *data-driven* level assignment (LID-based, in their case) beats random exponential assignment on recall by 18–30%. Our GMM-cluster-membership approach is strictly more informative than LID and sits in the same structural position.

---

## DFRR's Position in This Picture

DFRR is **a search strategy layer**, not a graph geometry. It is currently implemented on top of an HNSW-style proximity graph (`src/graph.rs` + `src/build.rs`), but the *search innovations* (rank-bucketed frontier, statistical gate, BQ1 Hamming pre-filter) are graph-agnostic in principle — they operate on any structure where a node has neighbor lists.

The long-term pitch (see `dfrr_v3.roadmap.plan.md` Phase 13) is to port the search layer onto a Vamana/DiskANN graph for disk-resident, billion-scale operation. At that point, DFRR becomes "the search primitive that runs over whatever graph geometry is appropriate for the scale."

### Query-Time Pipeline (Splat-Aware Framing)

When a query arrives:

1. **Query is a point in the cloud** — its embedding sits somewhere in the same space the corpus lives in.
2. **Probabilistic membership, not hard assignment** — the query has soft membership in multiple splats (e.g., 80% auth-splat, 20% session-splat). Multi-modal queries are the norm, not the edge case.
3. **Descend the splat ancestry** — navigate from coarse parent splats to fine children via the Z-step containment relationships.
4. **Frontier expansion is dual-scored** — the rank-bucketed frontier expands along graph edges (mesh-net navigability) *and* scores candidates by splat alignment (altitude-aware scoping).
5. **BQ1 filter operates on splat-centroid Hamming distance** — fast pre-reject on centroid-quantized codes. Candidates that fail BQ1 never get expensive cosine evaluation.

This is materially different from HNSW's "start at entry point, beam-search until saturation." It is **navigation of a structured manifold**, not greedy descent on an unstructured graph.

---

## Vocabulary (binding terms to structures)

| Term (informal) | Structure (code-level) | Lives in |
|---|---|---|
| Point cloud | `Vec<EmbeddingVector>` | `VectorStore` trait |
| Graph / mesh / mesh-net | `FlatGraph` (flat `Vec<u32>` adjacency, multi-level) | `src/graph.rs` |
| Splat | GMM component `(μ_k, Σ_k, π_k)` | `AltitudeField` in `src/altitude.rs` (Phase 10.5) |
| Splat field / altitude field | Complete GMM fit across all resolution levels | `AltitudeField` |
| Fission | Parent splat partitioning into child splats at next resolution level | Enforced by Z-step in EM |
| Z-step | Hierarchical containment projection during EM | `DiagonalGmm::fit` Z-step |
| Resolution axis | Discretized as `ResolutionLevel::{Low, Medium, High}`; continuous underneath | `src/types.rs` |
| HoloGraph | Composition of FlatGraph + AltitudeField | `src/holograph.rs` (Phase 10.5) |
| DFRR search | Rank-bucketed frontier traversal + statistical gate + BQ1 filter | `src/dfrr/search.rs` |
| BQ1 | Binary quantized lane-1 Hamming pre-filter | `src/dfrr/frontier.rs` bq1 gating |
| Rank-bucketed frontier | Percentile-rank bucket partitioning of candidate frontier (Duan BSSSP-inspired) | `BucketedFrontier` |
| Statistical gate | Adaptive pull-policy with EMA-learned priors | `PullPolicy::StatisticalGate` |

---

## Anti-Patterns: Framings to Avoid

**Avoid: "splats over the graph skeleton"**
The splats do not drape over the graph. They are fit to the point cloud directly, as is the graph. The picture is not "splats contain graph nodes" but "splats and graph are parallel structures over the same points."

**Avoid: "HNSW is the graph, DFRR is the search"** — too simplified.
HNSW is **both** a specific graph geometry (hierarchical multi-layer with probabilistic level assignment + M-ary neighbor selection) **and** a specific search algorithm (greedy descent then beam search). They are co-designed. You can't cleanly pop one off and run the other.
DFRR's search layer **could** in principle run over other graph geometries (Vamana, NSG, SPANN partitioning, HoloGraph with GMM levels), but the current implementation ships with its own HNSW-style build. Portability is an aspirational/planned property, not a current one.

**Avoid: "clusters" when you mean splats**
The word "cluster" in ANN literature often implies hard assignment (one point, one cluster, discrete label). Our GMM uses **soft membership** — a point can be 0.8 in one splat and 0.2 in another. When reviewing code or plans, prefer "splat," "region," or "altitude cell" to emphasize the probabilistic volume nature. Use "cluster" only when referring to hard-assigned partitions (e.g., IVF-style cells).

**Avoid: "resolution = fewer nodes vs more nodes"**
Resolution is not a node count. It is the granularity at which the splat field has fissioned. The same point participates at every resolution level — it belongs to one parent splat, one child, one grandchild. What changes with resolution is the *partition shape*, not which points are visible.

**Avoid: conflating GraphRAG with ANN graph indexing**
GraphRAG uses a **knowledge graph** (entities + relationships) as a retrieval structure, composed with a vector index (often HNSW). The "graph" in GraphRAG is semantic structure; the "graph" in HNSW/DFRR is a proximity mesh. They are different things that happen to share the word "graph." They often work together (KG scopes → ANN retrieves), not in competition.

**Avoid: "DFRR beats HNSW"** as the success metric.
The Pareto probe measurements confirm that at static-in-memory N=10K–100K, HNSW with M=32/efC=200 owns the frontier. DFRR's differentiation lives on *different axes*: calibrated uncertainty, streaming/online adaptation, distribution-invariance, billion-scale via Phase 13 tiered storage + DiskANN-style beam. The fair-success framing is "DFRR occupies Pareto corners HNSW cannot," not "DFRR is faster than HNSW at the same recall."

---

## How Plans Interrelate (quick map)

| Plan | What it advances | Connects to |
|---|---|---|
| `dfrr_v3.roadmap.plan.md` | Master roadmap, all phases P01–P15+ | All other plans |
| `multi-scale-resolution-feature.plan.md` | Phase 10.5 (sidecar) + 11.5 (structural) HoloField-EM | Absorbs legacy Phase 14; precedes Phase 13 |
| `dfrr-search-architecture-realignment.plan.md` | Search-layer refactors | Sets up graph-agnostic search primitive goal |
| `dfrr-build-parity-redesign.plan.md` | Graph build parity | Feeds Phase 11 (multi-graph / codebase structure) |
| `bq1-resilience-redesign.plan.md` | BQ1 robustness | Feeds statistical gate and chirality work |
| `DFRR_Kernel_u8_Mmap_Perf_Roadmap_v2.plan.md` | u8 + mmap perf | Feeds Phase 13 (SSD page layout) |

---

## When To Update This File

Update `CLAUDE.md` when:
- A new structural concept enters the design that affects how *all* plans should be framed (e.g., if we discover a fundamentally different mental model that supersedes splats-over-point-cloud).
- A term in the vocabulary table is renamed, replaced, or deprecated.
- A frequently-made framing mistake shows up in plan reviews or implementation drift, warranting a new "anti-pattern" entry.

Do **not** put topic-specific architectural reasoning here. That belongs in focused exploration docs (see next section in the `research-intel/` and `explore-*` convention below).

---

## Where Topic-Specific Content Lives (convention)

- **`*.plan.md`** — Committed implementation plans, with todos, milestones, exit gates. Something we intend to execute.
- **`*.research.md`** (proposed) — Architectural explorations, paper analyses, transfer maps. Thinking that may or may not graduate into a plan.
- **`research-intel/YYYY-MM-*.md`** (proposed) — Rolling industry intelligence briefs, dated. Capture "what was true in the field at time X" so we can diff later.
- **`*.context.md`** — Snapshots of prior conversation context / state for cross-session continuity.
- **`PROGRESS.md`** — Active progress tracking.
