# d-HNSW Transfer Opportunities (research, not plan)

**Status**: exploration — some items (capacity ceiling) graduate to existing build plans; others are informational.
**Related**: d-HNSW paper (UC Santa Cruz, arxiv:2603.13591), `dfrr-build-parity-redesign.plan.md`, Phase 13 DiskANN plan.

---

## Context

d-HNSW is the **first RDMA-based vector search engine for disaggregated memory**. Identifies HNSW's primary weakness in distributed settings: the **pointer-chasing traversal pattern** that generates thousands of unpredictable memory hops per query.

Reported: **<0.01× query latency, >100× throughput** vs baselines.

Several of its innovations transfer directly to DFRR, even without disaggregated memory.

---

## Transfer Map

| d-HNSW Innovation | DFRR Current State | Transfer Opportunity |
|---|---|---|
| **Balanced clustering** (k-means++ init + priority-queue *capacity-constrained* assignment) | k-means++ without capacity constraints | **Add capacity ceiling per cluster.** d-HNSW enforces `⌈N/K⌉` max per partition via a priority queue that greedily assigns each vector to its nearest centroid that **still has room**. Directly addresses the bucket-size variance problem DFRR's sweep data shows (expansions explode 3-4× from 200K to 690K). The `median_split` helps but is **reactive**; balanced clustering is **proactive**. |
| **Contiguous graph layout** (each sub-HNSW stored as single contiguous memory region) | RCM ordering for cache locality | **Complement, not replace.** RCM reorders *within* the adjacency; d-HNSW enforces contiguity *across* the partition. For DFRR: lay out each PQ-cell's node data contiguously so `pull_small` hits sequential memory. "RCM within partition, contiguous packing across partitions." |
| **Meta-HNSW routing** (lightweight centroid index for coarse-grained routing before touching sub-HNSWs) | `choose_pivots` via cached entrypoints + sketch similarity | **Structurally isomorphic.** d-HNSW's meta-HNSW is our pivot selection step. Delta: d-HNSW *caches the meta-index* on compute nodes and only touches disaggregated memory for sub-HNSWs. For DFRR: build a tiny HNSW over our PQ centroids and use it as the `choose_pivots` implementation — potentially faster than current sketch+landmark approach at small centroid counts (hundreds). |
| **Query-aware batched loading** (batch optimizer deduplicates partition fetches across queries) | `pull_small(k)` operates per-query | **For batch query mode** (bench runs 78 queries): deduplicate partition loads. If `query_i` and `query_j` both need PQ cell #42, decode once. Pure engineering win; could cut expansion count in batch benchmarks. |
| **Pipelined execution** (overlap RDMA fetch of next partition with compute on current) | Sequential in v1 | Maps directly to Phase 3 (rayon parallelization) and DiskANN hybrid tier. Pattern: while computing `true_distance` on batch_k, prefetch `pull_small` candidates for batch_{k+1}. |

## The Expansion Blowup Story

Sweep data shows DFRR_static at 2600+ expansions at 690K while HNSW uses 680. The capacity-constrained balanced clustering from d-HNSW is a strong candidate fix:

- **Uneven buckets waste pulls**: oversized buckets get over-pulled; small buckets get under-pulled
- **`median_split` is reactive**: fires after imbalance is already causing expansion inefficiency
- **Balanced clustering is proactive**: enforces `⌈N/K⌉` ceiling at index time

**Hypothesis**: balanced clustering at index time + DFRR's adaptive bucket widths at query time = flatter expansion curve with scale.

Worth a quick probe — inject capacity ceiling into the existing cluster assignment, re-run the sweep, see if expansion blowup is dampened at large N.

---

## Contiguous Packing: The "RCM Within / Contiguous Across" Pattern

Current layout:
- RCM reorders nodes within the global adjacency list → improves cache locality for sequential graph walks
- No enforcement of partition-level contiguity → when DFRR pulls from a PQ cell, its member nodes may be scattered across the graph memory

Proposed layout:
- Each PQ cell's nodes packed contiguously in memory (one cell = one contiguous block)
- RCM ordering preserved *within* each block
- When `pull_small` drains from a bucket corresponding to a PQ cell, we hit sequential pages

Cost: index-time reorder, one-time. Snapshot format needs a per-cell offset table.

---

## Meta-HNSW for Pivot Selection

Current `choose_pivots`:
1. Start at entrypoint
2. 1-hop expansion
3. 2-hop expansion
4. Sort by cosine to query
5. Take top `pivot_count`

Proposed:
1. Small HNSW built over PQ centroids at index time (M=8, efC=50 — tiny graph, hundreds of nodes)
2. Query centroid lookup via this meta-HNSW — `O(log K)`
3. Best meta-HNSW neighbors become pivots into the main graph

**Potential benefit**: principled scoring of centroids (not just cosine), faster at small K, composable with `optimistic_route` from the Optimistic Router work (see `optimistic-routing-ada-ef.research.md`).

## Query-Aware Batching

For DFRR's bench workload (78 queries per run):

```
Current (per-query):
  for query in queries:
    pulls = pull_small(query, k)  // each query touches its own PQ cells

Proposed (batched):
  batch_plan = plan_batch(queries, k)  // dedupes PQ cell touches
  results = execute_batch(batch_plan)  // shared PQ cell decodes
```

Savings proportional to query locality — if many queries hit overlapping cells, dedup is large. If queries are spread, marginal savings.

---

## Open Questions

- **Capacity ceiling interaction with DFRR's adaptive bucket widths**: does enforcing `⌈N/K⌉` at index time conflict with query-time adaptive widening? Need empirical check.
- **Contiguous packing cost**: does the one-time index reorder cost exceed the per-query cache win? Likely yes at 100K+ scale, but TBD.
- **Meta-HNSW fit**: at small K (100s of centroids), is HNSW overkill? A flat scan over centroids is O(K·d) which might be faster than meta-HNSW `O(log K · M · d)` below some threshold.
- **Batched execution and streaming updates**: batch-optimization assumes a fixed query set. Interactive / streaming queries lose batching benefits.

## Sources

- [d-HNSW: First RDMA-based Vector Search for Disaggregated Memory](https://arxiv.org/abs/2603.13591) (UC Santa Cruz, 2026)
- Internal: `dfrr-build-parity-redesign.plan.md` — existing build improvements (RCM, k-means++)
- `dfrr_v3.roadmap.plan.md` Phase 13 — tiered storage + DiskANN integration
