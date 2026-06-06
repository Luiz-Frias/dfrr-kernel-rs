# Optimistic Routing + Ada-ef: Producer-Consumer Multi-Entry Probing (research, not plan)

**Status**: exploration — near-term plan candidate. Producer/consumer split is concrete and actionable.
**Related**: Optimistic Query Routing (Bruch/Krishnan/Nardini, NeurIPS 2025, arxiv:2405.12207), Ada-ef (Zhang/Miller, SIGMOD 2026, arxiv:2512.06636), `trie-lexical-cluster-routing.research.md`.

---

## Problem Statement

DFRR's current `choose_pivots` uses a cosine-sort heuristic over the entrypoint's 1-hop/2-hop neighbors. Effective, but empirical. Two complementary 2025/2026 papers answer sharper questions:

1. **Optimistic Query Routing**: given K cluster shards, which should I probe?
2. **Ada-ef**: once I've chosen shards, how much compute budget should I allocate per query?

Together they form a **producer-consumer probing architecture** where cluster routing is the producer and DFRR's evaluator is the consumer.

---

## Optimistic Query Routing (NeurIPS 2025)

**Core result**: use the first two moments (**mean + variance**) of the inner-product distribution within each shard to compute an **optimistic estimate** of the maximum inner product.

```
score(cluster_i) = mean_ip(q, cluster_i) + α · sqrt(var_ip(cluster_i))
```

**"Optimism in the face of uncertainty"**: probe shards where the *upper confidence bound* is highest — shards that **might** contain your target, not just shards whose centroid is nearest.

**Reported**: matches SOTA router recall while probing up to **50% fewer points**. Per-shard sketch is **O(1) vectors per shard** — space-independent of the number of points.

**α is the exploration-exploitation knob**: higher α = more exploration (probe more shards), lower α = more exploitation (concentrate on best shards).

---

## Ada-ef (SIGMOD 2026)

**Core result**: the **Full Distance List (FDL)** between a query and a vector dataset **converges to a Gaussian** as dimensionality grows. This lets you estimate query difficulty from just the 2-hop neighborhood distances at the entry point, then set `ef` adaptively:

- Easy queries (tight FDL) → small ef
- Hard queries (broad FDL) → large ef

**Reported**: up to **4× latency reduction** vs static ef with no recall loss.

---

## Mapping to DFRR's Architecture

### Pipeline

```
QUERY ARRIVES
     |
     v
[PRODUCER: Optimistic Cluster Router]
  For each of K clusters:
    score(cluster_i) = mean_ip(q, cluster_i) + α · sqrt(var_ip(cluster_i))
  Select top-P clusters where P = index_size/K (or adaptive)
  For each selected cluster: extract best entry point (nearest-centroid node)
     |
     v
[CONSUMER: DFRR Evaluator]
  Receive P entry points from producer
  seed_frontier() from all P entry points simultaneously
  Run DFRR expansion loop (bucketed frontier, BQ1 chirality, completeness)
  Merge candidate streams via BucketedFrontier priority
     |
     v
[RESULT]
```

### Producer cost
- `O(K · d)` for mean inner product computation + `O(K)` for variance lookup
- Negligible vs DFRR search that follows
- Variance per cluster precomputed at index time (store alongside CDF quantile tables)

### α as Exploration Knob
- `α = 0.0` — pure mean-based routing (cosine-like)
- `α = 1.0` — standard UCB
- `α = 2-3` — aggressive exploration
- Maps to query-mode presets: `fast` → low α; `deep` → high α

### Composition with Existing DFRR
`choose_pivots` already is a **crude version** of optimistic routing: entry point → 1-hop → 2-hop → cosine sort → top pivots. Optimistic Router replaces the cosine-sort heuristic with **principled mean+var scoring**.

---

## Ada-ef FDL Feeds BQ1 Threshold Crystallization

Current adaptive BQ1: thresholds learned from the first 16 candidates (sampling window). Cold start period where thresholds are uncertain.

**Ada-ef FDL shortcut**: pre-estimate the distance distribution from the FDL model at entry point, set initial α/β thresholds **before the first expansion fires**. Replaces cold-start observation with Gaussian prior.

Reduces BQ1's learning-lag, improves first-K retrieval quality.

---

## Concrete Integration Point

In `dfrr_search_with_strategy`, Phase 0 (SearchPlanBuilder):

```rust
// Current: choose_pivots() uses cosine sort
// Proposed: optimistic_route() uses mean+var per cluster
let probed_clusters = optimistic_route(
    query,
    &cluster_stats,      // precomputed at index time
    cfg.probe_count,     // or adaptive from FDL
    cfg.alpha,           // exploration knob
);
let pivots: Vec<NodeId> = probed_clusters
    .iter()
    .map(|c| c.best_entry_node)
    .collect();
```

`cluster_stats` (mean vector + variance scalar per cluster) is built alongside `build_clustered_rank_index` at index time. **No graph structure changes**. Pure query-time improvement.

---

## index_size / K: Choosing Probe Count

Luiz's intuition: `P = index_size / K` where K = number of centroids. This corresponds to a heuristic **"probe enough clusters to cover index_size / K points."** Sensible default; can be made adaptive via Ada-ef's FDL signal:

- Easy query (tight FDL) → `P = max(2, index_size / K / 4)` (fewer shards)
- Hard query (broad FDL) → `P = index_size / K · 2` (more shards)

---

## Multi-Entry Graph Traversal / Probing

With P entry points from optimistic routing, DFRR's `seed_frontier` receives all P simultaneously. The BucketedFrontier naturally merges candidate streams across entry points — same bucket structure, seeds from multiple origins.

This is **architecturally a producer-consumer split**:
- **Producer**: cluster routing discovers candidate entry points
- **Consumer**: DFRR evaluator runs the main expansion loop
- **Channel**: `Vec<NodeId>` pivot list + per-pivot priority (from optimistic score)

Clean hexagonal boundary: producer knows about clusters, consumer knows about graph.

---

## Composition with Trie Routing

See `trie-lexical-cluster-routing.research.md`. The trie produces cluster priority bitmaps; the optimistic router produces cluster scores. They compose:

```
trie_hits = walk_trie(query_tokens)  // {C2, C5} say
optimistic_scores = optimistic_route(query, cluster_stats, α)
  // e.g., [(C5, 0.92), (C2, 0.87), (C7, 0.64), (C1, 0.51), ...]

// Rank-swap: trie hits get priority boost within score ordering
boosted_order = rank_swap(optimistic_scores, trie_hits)
  // [C5, C2, C7, C1, ...]  — trie hits already at top here
  // If trie_hits were not top-ranked by cosine, they'd be promoted
```

**Layered signals**: trie (lexical) + optimistic (semantic mean+var) + DFRR (bucketed exploration). Each layer tightens the candidate set for the next.

---

## Open Questions

- **α calibration**: optimal α is dataset-dependent. Meta-learning or user-mode preset?
- **Cluster stats storage**: one mean vector (d floats) + one variance scalar per cluster. At K=8 and d=1024, that's 32KB — trivial. At K=10,000, 40MB — reasonable. Past that, per-cluster sketch helps.
- **FDL computation cost**: 2-hop distance distribution estimation adds graph visits. How does this compare to savings from adaptive ef?
- **Interaction with streaming updates**: inserting a new vector changes its cluster's mean/variance. Incremental updates to `cluster_stats` are cheap (constant per insert); a recompute budget might still be needed.

---

## Sources

- [Optimistic Query Routing (Bruch, Krishnan, Nardini)](https://arxiv.org/abs/2405.12207) (NeurIPS 2025)
- [Ada-ef: Distribution-Aware Adaptive ef for HNSW](https://arxiv.org/html/2512.06636v1) (SIGMOD 2026)
- Internal: existing `choose_pivots` implementation at `src/dfrr/search.rs`.
