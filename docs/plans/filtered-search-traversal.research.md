# Metadata Filtering During Traversal (research, not plan)

**Status**: exploration — architectural reasoning to feed a future filter plan.
**Related**: ACORN (Patel et al.), Filtered-DiskANN, JAG (arxiv:2602.10258), Amanbayev et al. taxonomy (arxiv:2602.11443), DFRR BQ1 chirality.

---

## Three Strategies: Taxonomy

| Strategy | Mechanism | Behavior |
|---|---|---|
| **Pre-filter** | Run metadata filter → get candidate set `X_p` → brute-force scan or build fresh index over `X_p` | Perfect recall, `O(s·n)` scan. Optimal when selectivity `s` is very small. |
| **Post-filter** | Vanilla ANN → top-K' → discard results that fail filter | Suffers **recall cliff** at low selectivity. If only 1% matches, need K' ~100× larger and may still miss distant-but-valid vectors. |
| **Runtime / in-filtering** | At each graph-walk step, check metadata of visited nodes. Non-matching nodes are **traversed for connectivity** (stepping stones) but never added to result set. Only matching nodes become candidates. | The architectural sweet spot for mid-range selectivity. |

## ACORN (SOTA for during-traversal)

**Core insight**: build a **denser HNSW** than normal. Each node gets `M × γ` neighbors instead of `M`. After filtering out `(1-s)` fraction of nodes, the remaining **predicate subgraph** still has ~M edges per node and approximates what an HNSW built over only-matching-vectors would look like.

**Construction parameter**: `γ = 1 / s_min`. For filters that leave 10% of data, `γ = 10` ⇒ each node stores 10× more edges.

**Trade-off**: index size grows linearly in γ, but search over the predicate subgraph is `O(log(s·n) + K)` — sublinear in filtered dataset size.

## Necessary & Sufficient Conditions for During-Traversal Filtering

### What must be TRUE
1. Graph has enough redundant edges that removing `(1-s)` fraction leaves remainder navigable (connected, sufficient degree). Means **graph density ≥ 1/s_min**.
2. Non-matching nodes are traversable as stepping stones (expanded for connectivity, not scored). Preserves small-world property.
3. Valid entry points into the predicate subgraph exist. If the global entry doesn't match the filter, we need to find one that does before useful work.
4. Filter predicate evaluable at node-visit time **without additional I/O** (metadata co-located with vector).

### What must be FALSE (failure conditions)
1. **Selectivity below `s_min`**: predicate subgraph disconnects, greedy search traps. ACORN falls back to pre-filtering here.
2. **Strong negative query correlation**: matching vectors concentrated far from query in embedding space. Traversal crosses large graph distances through non-matching stepping stones; expansion count explodes. (Amanbayev's GLS correlation metric detects this.)

### What's unsolved
Scale-independent during-traversal filtering across all selectivity ranges without `M·γ` index blowup. JAG folds attribute info into graph structure; Filtered-DiskANN does filter-aware construction — both sacrifice predicate-agnosticism. No clean predicate-agnostic solution at arbitrary selectivity.

## DFRR Integration Point

Natural integration is in `pull_small` and `seed_frontier`. The `BucketedFrontier` structure doesn't change — just add a `passes_filter(node_id) -> bool` check.

### Gate Ordering (Cheapest First)

Current per-neighbor expansion pipeline in `expand_batch_neighbors`:

```
STEP A:   visited_check        O(1)   bit test
STEP B:   BQ1 gate             O(16)  popcount
STEP C:   exact cosine         O(1024) fma
STEP D:   percentile observation
STEP E:   rank + frontier insert
```

Filter check inserts between A and B:

```
STEP A:   visited_check        O(1)   bit test
STEP A':  FILTER CHECK         O(1)   metadata lookup   ← NEW
STEP B:   BQ1 gate             O(16)  popcount
STEP C:   exact cosine         O(1024) fma
STEP D:   percentile observation
STEP E:   rank + frontier insert
```

**Why before BQ1**: a filter-failing node doesn't need BQ1 evaluation — already know it can't be a result candidate. Only need its neighbors for connectivity. Skipping BQ1 (16 popcount ops) on every filter-failing node adds up at low selectivity.

### Three Outcomes with BQ1 Chirality

```
candidate
    |
    v
[STEP A: visited?] --yes--> SKIP
    |no
    v
[STEP A': passes_filter?]
    |                    \
    |yes                  \no
    v                      v
[BQ1 CHIRALITY]      [STEPPING STONE MODE]
    |                      |
  Alpha/Beta/Skip    Expand neighbors ONLY
    |                (skip BQ1 + cosine)
    v                (no frontier insert)
  exact cosine       (no best_results insert)
    |                      |
    v                      v
  frontier insert    neighbors enter pipeline
  best_results       at STEP A (visited check)
```

Stepping-stone mode is the ACORN insight, adapted.

## The `γ` Question for DFRR

Does DFRR need `γ > 1` or can the rank-bucketed frontier + BQ1 chirality compensate for connectivity loss?

**Hypothesis**: DFRR with `γ = 1` (no densification) may achieve the same filtered recall as vanilla HNSW at `γ = 3–5`, because:
- **Multi-pivot entry** distributes starting points → reduces dead-zone starts
- **Bucketed frontier** maintains breadth single-beam doesn't have
- **BQ1 chirality** concentrates budget on Alpha candidates → higher effective beam quality
- **Completeness marks** prevent re-exploration → frees budget for new directions

**Testable**: bench DFRR filtered recall vs HNSW filtered recall at `γ = 1, 3, 5` across selectivity levels `{100%, 50%, 25%, 10%, 5%}`. If DFRR at `γ = 1` matches HNSW at `γ = 3`, the richer exploration machinery IS our gamma — no index blowup needed.

## Hexagonal Boundary

SCA owns filter parsing and scope derivation. DFRR kernel receives a `SearchScope`:

```rust
pub fn dfrr_search_with_strategy(
    query: &Query,
    graph: &FlatGraph,
    vectors: &Float32Vectors,
    rank_index: &RankIndex,
    scope: SearchScope,  // NEW from SCA
    cfg: &DfrrLoopConfig,
) -> DfrrSearchResult {
    let filter_fn: Box<dyn Fn(NodeId) -> bool> = match scope {
        SearchScope::Global => Box::new(|_| true),
        SearchScope::Subset { ids } => {
            let set: HashSet<_> = ids.into_iter().collect();
            Box::new(move |id| set.contains(&id))
        }
    };
    // existing search, with filter_fn called at STEP A'
}
```

Closure is constructed once at search entry. In the common `SearchScope::Global` case, the closure always returns true; branch predictor learns it instantly — near-zero overhead.

## Sources

- [ACORN: Performant and Predicate-Agnostic Search Over Vector Embeddings (Patel et al.)](https://arxiv.org/abs/2403.04871)
- [Systematic Treatment of Filtered ANN (Amanbayev et al.)](https://arxiv.org/abs/2602.11443)
- [JAG: Joint Attribute Graphs](https://arxiv.org/abs/2602.10258)
- Filtered-DiskANN (Microsoft, 2023)
