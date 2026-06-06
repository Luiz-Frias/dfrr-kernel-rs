# Multi-Vector MaxSim Integration (research, not plan)

**Status**: exploration — may graduate to `.plan.md` post Phase-2 PQ UB work.
**Related**: `dfrr_v3.roadmap.plan.md` Phase 10+, GEM (HKUST, arxiv:2603.20336), ColBERT/LateOn-Edge style retrieval, Duan BSSSP (arxiv:2504.17033).

---

## Problem Statement

Production retrieval is increasingly multi-vector: ColBERT-style late-interaction, multi-token document representations, and the LateOn-Edge / ColGrep family treat each document as a *set* of embeddings rather than a single vector. Single-vector ANN (including DFRR today) is becoming insufficient — GEM shows a 16× speedup over single-vector SOTA on multimodal / OOD benchmarks using a native graph index built at the set level.

The question: can DFRR integrate multi-vector MaxSim-style scoring without redesigning the kernel?

## Key Insight: EMD vs Duan BSSSP Compose, Not Compete

EMD and Duan's O(m·log^{2/3} n) SSSP operate at **different abstraction levels**:

| Concept | Role | Operator |
|---|---|---|
| Earth Mover's Distance (EMD) | Distance *function* between two distributions / vector sets | Answers: "how far apart are these two sets?" |
| Duan BSSSP machinery (bucketed frontier, median-split, prune) | Graph *traversal* strategy | Answers: "how do I explore the frontier efficiently?" |

In a multi-vector DFRR:

- **EMD (or qEMD) becomes the metric** for graph construction and frontier scoring — a drop-in replacement for `true_distance` at the set level.
- **Duan's shapes remain the traversal machinery**: pivots, bucketed pulls, completeness marks. These are indifferent to what the distance function is — they care about the *ordering properties* of the frontier.

**EMD is a proper metric** (satisfies triangle inequality), which means DFRR's completeness marks remain valid. If `min_ub(region) >= best_true` under EMD, the region is provably done. **Chamfer/MaxSim is NOT a metric**, which is exactly why GEM decouples: *build with EMD (stable navigable topology), search with Chamfer (what the user actually wants)*.

## The GEM Pattern (adapted)

GEM's architectural trick, translated to DFRR:

1. **Graph construction**: `qEMD` (metric, stable, quantized for speed)
2. **DFRR search**: `qCH` (quantized Chamfer — MaxSim proxy, the user metric)
3. **Frontier bucket scoring**: `qEMD` upper-bounds `qCH` ⇒ soundness of `prune_complete_regions` preserved
4. **Final re-ranking**: full Chamfer on top-K′ candidates

## Trait Extension (preserves hexagonal boundary)

```rust
// Current
pub trait UpperBound {
    fn ub(&self, query: &[f32], node_centroid: CentroidId) -> f32;
}

// Multi-vector extension (backward compatible)
pub trait UpperBound {
    fn ub(&self, query: &[f32], node_centroid: CentroidId) -> f32;
    fn ub_set(&self, query_set: &[&[f32]], node_codewords: &[CentroidId]) -> f32;
}
```

The `ub_set` implementation uses a **pre-computed centroid-to-centroid similarity table**: `qCH(Q,P) = Σᵢ maxⱼ centroid_sim_table[qᵢ_centroid][pⱼ_centroid]`. Cost: `O(|Q| · |C_quant|)` table lookups instead of `O(|Q| · |P| · d)` exact.

## Two-Stage Codebook (GEM's structure)

GEM uses two stages that map cleanly to DFRR:

1. **Fine-grained codebook (`C_quant`, ~40K centroids)** — trained on *individual token vectors* across all documents. Powers `qCH`/`qEMD`. This becomes DFRR's PQ codebook but trained on token vectors, not document vectors.
2. **Coarse-grained codebook (`C_index`, ~hundreds)** — trained on `C_quant` centroids. Powers set-level clustering + TF-IDF-weighted cluster assignment. Maps to DFRR's pivot/landmark structure.

**Critical constraint**: the PQ codebook must be trained on individual token vectors, not document-level aggregates. Different from standard single-vector PQ.

## Impact on Scaling

DFRR already trails HNSW in expansions per query at scale (2611 vs 680 at 690K pre-fix). Multi-vector amplifies this gap unless `qCH` UB is tight enough to prune aggressively. Each expansion costs more (multi-vector distance), so every wasted expansion costs more.

**Counter-lever**: GEM's TF-IDF-guided cluster pruning composes naturally with DFRR's cone pruning. The cone extends from single-angular-gate to per-query-token angular gates — union for breadth, intersection for tightness.

## Sequencing

1. Ship PQ UB with single-vector first (current Phase 2 plan)
2. Generalize `UpperBound` trait to `ub_set`
3. Add `qCH`/`qEMD` codebook training to ingest pipeline
4. Build multi-vector graph using `qEMD`, search using `qCH` + DFRR
5. Validate with LateOn-Code-Edge / ColGrep embeddings on code corpus

Keeps Phase 2 on track; lays trait interface for multi-vector in Phase 3-4.

## Open Questions

- **qEMD quantization error**: how does PQ quantization affect EMD's triangle inequality soundness? (EMD + quantization = qEMD is not trivially a metric — worth a short proof or empirical check before relying on it for completeness marks.)
- **Graph construction cost**: EMD is O(n³) exact. qEMD via table lookups is O(n·m) but how does build time scale vs single-vector PQ HNSW?
- **Ground truth for multi-vector**: what does top-50 "correct" look like when documents are sets? GEM uses Chamfer as ground truth — we need to adopt or justify a different choice.

## Sources

- [GEM: Native Graph Index for Multi-Vector Retrieval](https://arxiv.org/abs/2603.20336) (HKUST, 2026)
- [Breaking the Sorting Barrier for Directed SSSP (Duan et al.)](https://arxiv.org/abs/2504.17033) (STOC 2025)
- ColBERT / LateOn-Edge / ColGrep family (late-interaction retrieval)
