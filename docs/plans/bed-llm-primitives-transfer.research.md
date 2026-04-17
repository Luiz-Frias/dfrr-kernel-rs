# BED-LLM Composable Primitives → DFRR Transfer (research, not plan)

**Status**: exploration — some primitives (especially var_ub tracking) graduate soon; others are reference.
**Related**: BED-LLM paper (Bayesian Experimental Design for LLMs), `multi-vector-maxsim-integration.research.md` (metric decoupling).

---

## Framing

BED-LLM decomposes Bayesian experimental design for language models into reusable primitives. Each primitive has a structural analog in DFRR's search architecture. Mapping them surfaces transfer opportunities — especially the **Rao-Blackwellization of action selection** which is the single highest-impact transfer.

---

## Primitive 1: Prior–Likelihood Pairing

**BED-LLM**: `p(θ) · p_LLM(y; [θ, x])` — explicit separation of *belief* (prior over hypotheses) from *observation model* (likelihood of evidence given hypothesis).

**DFRR analog (already present)**:
- `UB(q, node)` = **prior** belief about proximity
- `true_distance(q, node)` = **observation**

**Transfer opportunity**: make the prior *adaptive*. The PQ UB distribution should update as you observe true distances. Currently the prior is **static** (the PQ codebook, fixed). A Bayesian update would tighten UB estimates for regions already sampled, reducing wasted pulls.

**Concrete action**: after each `pull_small` batch, recompute a **local correction factor** for the UB in that bucket based on the observed `(UB - true_distance)` gap. Regions where UB is consistently loose get corrected; regions where UB is tight maintain their estimate.

---

## Primitive 2: Sample-then-Filter Belief Updating

**BED-LLM**: Generate hypothesis candidates at **high temperature**, filter out those inconsistent with observations.

**DFRR analog (nearly 1:1)**:
- `choose_pivots` (broad candidate generation via sketch/PQ) — "temperature"
- `seed_frontier` (seeding with candidates)
- `prune_complete_regions` (filtering out inconsistent regions)

**Transfer opportunity**: "temperature" parameter maps to **how aggressively you seed**. More pivots = higher temperature = more exploration. Expose as a tuning knob on query modes (see trie-lexical-cluster-routing.research.md for mode presets).

---

## Primitive 3: EIG-Maximizing Action Selection (Rao-Blackwellized)

**BED-LLM**: Select the question that maximizes **Expected Information Gain** about θ. Uses a **Rao-Blackwellized estimator** rather than naive predictive entropy.

**DFRR analog**: Select the `pull_small` batch that maximizes expected frontier reduction. Currently DFRR uses `min_ub` as the selection criterion — naive. The BED-LLM insight transfers directly:

> Bucket-level `min_ub` alone is insufficient for pull selection. Just as "predictive entropy alone" fails because it doesn't account for varying *conditional uncertainty* across questions, your bucket's `min_ub` doesn't account for **variance within the bucket**. Two buckets with the same `min_ub` can have wildly different information value — one might be tight (low variance, little to learn), the other loose (high variance, lots to learn).

**Concrete action** — this is the **highest-impact near-term transfer**:

Track `var_ub` per bucket. Select the pull batch by:

```
EIG(bucket) ≈ var_ub · bucket_size / min_ub
```

**Interpretation**: high variance + large bucket + low min_ub = high information gain. The bucket with the highest `EIG` score gets pulled next, not the bucket with the lowest `min_ub`.

This reframes `pull_small` from "pull the cheapest bucket" to "pull the bucket that teaches you the most about the frontier." **The Rao-Blackwellization of our action selection.**

---

## Primitive 4: Diversified Candidate Generation

**BED-LLM**: Generate M=15 candidates at temperature T=1.3 to ensure diversity.

**DFRR analog**: **Diversified pivot proposals**. Instead of selecting the single best pivot set, generate multiple candidate pivot sets (varying landmark weights, sketch thresholds) and score each by expected coverage gain. Keeps from collapsing to a single traversal path.

**Transfer opportunity**: plumbs into the **query modes at UX surface** idea (fast / balanced / deep / exhaustive / filtered). Diversity-level becomes a mode knob.

---

## Primitive 5: Hypothesis Retention Across Turns

**BED-LLM**: Hypotheses consistent with all prior observations are **retained**, avoiding re-evaluation.

**DFRR analog (partially present)**:
- `completeness marks` + `visited bitset` = **retained negative hypotheses** ("this region contains no better candidates"). Persist across level descent.

**Transfer opportunity**: retain **positive hypotheses** too, not just negative ones.

A **"hot region" marker** that increases the priority of unexplored neighbors in a region that has already yielded good results. Currently we mark regions "done" (negative retention); we don't mark regions "promising" (positive retention). BED-LLM suggests we should do both.

---

## Primitive 6: Metric Decoupling (Prior vs Data-Estimation)

**BED-LLM**: Choose joint model construction based on whether θ-space or y-space is more complex.

**DFRR analog**: Choose UB function based on relative complexity:
- **PQ UB** for cheap frontier scoring (y-space = tractable)
- **True distance** for expensive final scoring (θ-space = complex)

This is **GEM's metric decoupling** all over again (see `multi-vector-maxsim-integration.research.md`): EMD for build (metric, cheap via quantization), Chamfer for search (what you actually want).

---

## The Meta-Pattern: Layered Uncertainty Reduction

All six primitives converge on one architectural pattern: **each layer operates at a different granularity and cost point, reducing uncertainty for the next layer**.

| Layer | Granularity | Cost | Primitive |
|---|---|---|---|
| Trie prefix | Cluster-level | O(tokens · prefix_len) ≈ free | Sample-then-filter |
| Optimistic router | Shard-level | O(K·d) table lookup | Prior-likelihood pairing |
| BQ1 chirality | Candidate-level | O(16) popcount | EIG-maximizing action selection |
| Bucketed frontier | Region-level | O(ef·d) cosine | Hypothesis retention |
| Final re-rank | Result-level | O(K'·full_distance) | Metric decoupling |

Each layer hands a **tighter candidate set** to the next. The multi-lever Pareto frontier expands because each layer's savings compound with every layer downstream.

## Near-Term Actionable

| Primitive | Action | Phase |
|---|---|---|
| 1 (adaptive prior) | Compute per-bucket UB correction factor from observed gaps | Post PQ UB (Phase 2) |
| 2 (sample-then-filter) | Expose pivot count as mode knob | Near-term UX work |
| **3 (Rao-Blackwellization)** | **Track var_ub per bucket; select pulls by EIG score** | **Highest near-term impact** |
| 4 (diversified candidates) | Multi-candidate pivot proposal | Post mode-surface work |
| 5 (hot-region marker) | Positive-retention counterpart to completeness marks | Medium-term |
| 6 (metric decoupling) | Already structurally present; reinforce via trait cleanup | Ongoing |

## Open Questions

- **var_ub measurement**: current DFRR tracks `min_ub` per bucket. Variance tracking needs either incremental update (streaming variance) or a second pass. What's the cost?
- **EIG scaling**: `var_ub · bucket_size / min_ub` is a heuristic. Does it calibrate against a principled EIG derivation, or do we need a better formula?
- **Correction factor half-life**: adaptive prior correction should decay as we move to new regions. EMA with what α?

## Sources

- BED-LLM paper (referenced from upstream conversation; canonical citation TBD)
- [Rao-Blackwell–Kolmogorov theorem (statistical foundations)](https://en.wikipedia.org/wiki/Rao%E2%80%93Blackwell_theorem)
- Internal: the variance-weighted EIG formulation is novel framing for DFRR; may warrant its own short technical note.
