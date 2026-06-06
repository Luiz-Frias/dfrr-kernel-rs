# Trie-Based Lexical Cluster Routing (research, not plan)

**Status**: exploration — Phase-1 (pre-filter) is concrete and near-term; Phases 2-3 are longer tail.
**Related**: `filtered-search-traversal.research.md`, `optimistic-routing-ada-ef.research.md`, `bed-llm-primitives-transfer.research.md`.

---

## Core Idea

A **hybrid lexical-semantic routing cascade** that operates before (and optionally during) graph traversal. Leverages the fact that in *code*, identifiers are deliberately lexically meaningful (`asyncErrorHandler`, `max_retry_count`, `HttpResponseParser`). Trie prefix matching can narrow the candidate cluster set cheaply, *before* the embedding is even computed.

## Pipeline

```
QUERY: "async error handling in Python"

STAGE 1: TRIE LEXICAL ROUTING (pre-embedding)
  Walk trie with "async"    → cluster bitmap: {C2, C5, C7, C11}
  Walk trie with "error"    → cluster bitmap: {C1, C2, C5, C8}
  Walk trie with "handling" → cluster bitmap: {C2, C3, C5}
  Walk trie with "Python"   → cluster bitmap: {C1, C5, C9, C12}

  INTERSECTION:  {C5}           (appears in all 4)
  UNION thresh≥2: {C1, C2, C5}  (appears in ≥2)

  Selected clusters: {C1, C2, C5}  (3 of 8)

STAGE 2: ANGULAR GATE SEMANTIC ROUTING (post-embedding)
  Embed query → q vector
  For each selected cluster centroid cᵢ:
    cos_angle(q, cᵢ) → angular proximity
  Prune clusters outside angular cone

  Surviving clusters: {C2, C5}

STAGE 3: DFRR TRAVERSAL
  Enter graph at best entry points in {C2, C5}
  Run DFRR with BQ1 chirality routing
```

**Total cost**: `O(query_tokens · avg_prefix_length)` trie walks + `O(selected_clusters · d)` angular gates + DFRR search. If trie narrows 8→3 and angular narrows 3→2, effective search space is cut 75% before the first graph hop.

## Why It Works Especially Well for Code Search

In natural language, lexical signals are weak semantic predictors. "Error handling" and "exception management" share zero characters but are semantically identical. The trie would miss this.

In **code**, identifiers are *designed* to be lexically meaningful:
- `async` prefix → async-related clusters
- `Error` prefix → error-handling clusters
- `Handler` prefix → handler-pattern clusters
- The **intersection** tightly targets the right neighborhoods

This is a domain-specific advantage for code search that NLP-trained embeddings don't natively exploit. The trie provides a zero-cost prefilter leveraging developers' lexical conventions.

## BPE Tokenization Interaction

The embedding model's BPE tokenizer breaks identifiers into subwords. `asyncErrorHandler` might tokenize as `['async', 'Error', 'Handler']` or `['as', 'ync', 'Error', 'Hand', 'ler']`. The trie must map character prefixes → BPE token subsets:

```
BUILD TIME:
  For each BPE token in vocab:
    For each prefix of the token:
      trie[prefix].add_token(token_id)

  For each document chunk in corpus:
    tokens = tokenize(chunk)
    cluster = cluster_assignment(chunk)
    For each token in tokens:
      For each prefix of detokenize(token):
        trie[prefix].cluster_bitmap |= (1 << cluster)
```

**Memory footprint**: vocabulary ~32K BPE tokens × avg prefix count × 2B bitmap = **500KB–2MB**. Tiny relative to graph.

## Google Autocomplete Analogy

Pre-2020 Google autocomplete = prefix trie with **frequency counts** (answer: "what do people search for?").

Our trie = prefix trie with **cluster bitmaps** (answer: "where in embedding space do documents with this prefix live?").

Same data structure, different semantics.

## Progressive Real-Time Narrowing (interactive mode)

```
User types: "a"     → trie: all clusters (too broad, skip)
User types: "as"    → trie: {C1, C2, C3, C5, C7}
User types: "asy"   → trie: {C2, C5, C7}
User types: "asyn"  → trie: {C2, C5}
User types: "async" → trie: {C2, C5}
User types: " e"    → intersect with "e": {C1, C2, C5, C8}
                        combined: {C2, C5}
User submits        → embed + DFRR over {C2, C5} only
```

**Speculative routing** — narrowing begins before the user finishes typing. By submit, the cluster set is already resolved; DFRR skips straight to search. Latency savings are front-loaded.

For batch / agentic queries (DFRR's primary use case today), collapses to single-shot lookup at query time. Still valuable; the magic shows up most in interactive mode.

## Risk: Lexical-Semantic Misalignment

Trie fails for queries like "how do I handle failures in concurrent processes" where semantic target is `asyncErrorHandler` but lexical overlap is zero. Mitigation:
- Trie is a **narrowing hint, not a hard filter**
- If trie returns all clusters, pipeline degrades gracefully to angular-only routing
- Minimum cluster floor (always probe ≥ 2 clusters) keeps the pure-semantic path available

## Trie as Priority Modulator (not Hard Filter)

The stronger design is **soft steering**, not binary gating. Rank-swap mechanism:

```
CURRENT: choose_pivots() → sorted by cosine(q, centroid_i)
  probe_order = [C5(0.12), C2(0.18), C7(0.24), C1(0.31), C8(0.39), ...]

PROPOSED: trie_boost(probe_order, trie_hits)
  trie_hits = {C2, C5}

  Step 1: partition into trie-hit vs non-hit, preserving internal order
    hit_group:     [C5(0.12), C2(0.18)]
    non_hit_group: [C7(0.24), C1(0.31), C8(0.39), ...]

  Step 2: concatenate
    boosted_order = [C5, C2, C7, C1, C8, ...]

  Step 3: feed to seed_frontier() / choose_pivots()
```

**Properties**:
- Cosine ordering within each group is preserved
- Trie only affects *inter-group* priority
- Early termination via `prune_complete_regions` kicks in sooner when the right clusters are probed first
- Graceful degradation: no trie hits ⇒ pure cosine order, zero penalty

This is the same chirality-not-hard-gate principle as BQ1 — modulate priority, never drop a true positive.

## Pipelined Design (Phase 2)

Trie walk cost is ~10μs for 4 tokens. Embedding cost is ~1.5ms.

```
TIMELINE (serial, well-ordered):
t=0.00ms  Start trie walk + start embedding in parallel
t=0.01ms  Trie done; waiting for embedding
t=1.50ms  Embedding done → angular gates
t=1.52ms  Angular gates done → DFRR search begins
t=2.80ms  DFRR done
```

Trie is ~150× faster than embedding, so "parallel" is essentially free. Start trie first; by embedding completion, trie is already done. No threads required — ordering alone makes this cheap.

The **real parallel play** is in-flight trie steering during traversal. That's Phase 3 and has engineering cost.

## In-Flight Trie Steering (Phase 3, highest risk)

Concept: as DFRR traverses and discovers content, trie-walk the tokens of frontier candidates to refine cluster priorities in real time.

```
EXPANSION LOOP ITERATION 5:
  DFRR pulls candidate N from bucket 1
  N's chunk text contains tokens: ["parse", "json", "response"]

  IN-FLIGHT TRIE:
    Walk "parse"    → {C3, C5}
    Walk "json"     → {C5, C6}
    Walk "response" → {C4, C5}
    Signal: C5 reinforced (3 hits), C3/C4/C6 are new signals

  EFFECT ON DFRR:
    Neighbors of N that are in C5 get priority boost in frontier
    Neighbors in C3/C4/C6 get softer boost
    Modulates next pull_small() selection
```

Structurally identical to **BED-LLM belief updating** (see `bed-llm-primitives-transfer.research.md`). Each expansion is an observation; the trie converts observations into cluster-level belief updates.

### Three Engineering Concerns

1. **Determinism**. DFRR is currently deterministic given fixed seeds. In-flight steering makes the search path dependent on discovery order, risking non-determinism under any parallel pulls.
   - *Fix*: compute trie boost as a deterministic function of `(node_id, query)` — precompute at search entry, not dynamically. Preserves determinism; loses adaptivity.
2. **Cost accounting**. At 4 tokens × 17 neighbors × 10μs trie walk = 680μs per expansion. For 256 iters × 4 pulls = ~700ms of trie overhead. **200× more expensive than pre-filter trie**.
   - *Fix*: trie-walk only the **best candidate** (one that updates `best_results`) — ~10-50× per search instead of ~1024×. Cost: ~2ms bounded.
3. **Token content not available during traversal**. `FlatGraph` stores vectors + adjacency, not chunk text. Pulling text into the kernel violates hexagonal boundary.
   - *Fix*: precompute per-node **token signature** (compact set of BPE token IDs) at index time, store alongside vectors. Token signature doubles as metadata for runtime in-filtering (e.g., `language == "python"`).

## Three-Phase Sequencing

| Phase | Risk | Scope | Exit criterion |
|---|---|---|---|
| **Phase 1: Pre-filter** | Low | Build trie at index time. Single-shot lookup at query entry. Modulate `choose_pivots()` probe order via rank-swap. No traversal changes. | Does trie-boosted probe order reduce expansions ≥ 10–15% at same recall? |
| **Phase 2: Pipelined** | Medium | Run trie walk + embedding concurrently. Cheap in-process ordering. | Does pipeline reduce time-to-first-expansion measurably? |
| **Phase 3: In-flight steering** | High | Add per-node token signature to graph. Trie-walk best candidates during traversal. Modulate frontier priorities adaptively. | Does adaptive steering improve recall at fixed latency? (empirical) |

Phase 1 is the anchor — pure probe-order optimization with zero traversal change. If Phase 1 shows 10-15% reduction, validates the whole concept and justifies Phase 2-3 investment.

## Per-Node Token Signature: Dual Use

Same structure enables:
- **Trie steering** (Phase 3): walk candidate content during traversal
- **Runtime in-filtering** (see `filtered-search-traversal.research.md`): filter predicates like `language == "python"` evaluate as token-signature checks with O(1) lookup at the BQ1 gate position (STEP A')

## Open Questions

- **Trie signal quality vs observation count**: does trie-signal-from-frontier produce useful belief updates after 5-10 observations, or does it need 50+ before it diverges from the static probe order? Empirical.
- **Cross-language vocabulary**: BPE tokenizer trained on one model (pplx-embed-0.6b). If we swap embedding models, the trie rebuild cost?
- **Cluster stability**: the cluster bitmap in the trie depends on cluster assignment at index time. Incremental re-clustering (streaming updates) requires trie updates too.

## Sources

- No direct paper for trie+cluster-bitmap hybrid; BPE tokenization is standard; Google autocomplete trie is folklore-documented.
- Related: [Filter-Free Hybrid Retrieval](https://arxiv.org/abs/2403.04871) patterns from ACORN.
