# DFRR-Enhanced Agentic RAG Platform
Comprehensive overview and in-depth technical report of the software engine and system described

## 1) Executive Summary
- Purpose: Upgrade vanilla HNSW retrieval in an agentic-RAG stack with a Deterministic Frontier-Reduced Retrieval (DFRR) kernel, improving Coverage@K and tail latency while preserving recall and correctness.
- Thesis: Replace strict global ordering (heap) with pivotized, bucketed frontier plus bound-based completeness, borrowing shapes from deterministic SSSP advances. Feed a cleaner candidate set into late fusion (RRF with BM25).
- Scope: v1 correctness-first Rust implementation; later add PQ bounds, TTL cache, concurrency, sharding, and optional remote vector DB backends behind VecStore trait.
- Observable outcomes: Coverage@K increases at matched p95 latency; fewer expansions per query; stable determinism and reproducible regressions.

## 2) System Goals
- Quality: Maximize Coverage@K and Recall@K with deterministic behavior and correctness-first constraints.
- Latency: Tight p95/p99 tail through bounded-degree hygiene, pivotization, and bucketed pulls; short-circuit via upper bounds and completeness marks.
- Extensibility: Feature-gated backends (in-memory HNSW+DFRR, optional Qdrant/Milvus/pgvector/Faiss) and gRPC/pyO3 surface to Python agents.
- Observability: First-class metrics and SLOs; acceptance gates that enforce “truth > friction.”

## 3) Architecture Overview
- Compute kernel (Rust):
  - embedder/: ONNXRuntime CPU for sentence embeddings (MiniLM now; Gemma 300M later with weight-only int8 + fp16 activations).
  - dfrr_hnsw/: HNSW build + DFRR search loop (pivotized frontier, bucketed pulls, bound-based completeness).
  - vecstore/: trait with inmem backend (HNSW+DFRR; Parquet snapshots). Feature flags for remote backends.
  - rrf/: Reciprocal Rank Fusion for ANN + BM25 results.
  - service/: tonic gRPC + pyO3 bindings; optional cache_redis/ (v2+) for TTL entrypoints and small neighbor list caches.
- Orchestration (Python): Agents (DSPy/LangChain/Pydantic-AI) select retrieval modes via policy knobs mapped to search budgets and routing.
- Data pipeline:
  - text_chunker/: deterministic semantic recursive chunking with optional clustering tags (GMM/Spectral).
  - Embeddings: fp32/fp16 L2-normalized vectors; PQ/OPQ codebooks used for upper bounds, not final scoring.
  - Index: HNSW with constant-degree hygiene; optional landmarks and sketches (SRP/PCA-sign) for gating.

## 4) End-to-End Flow
- Ingest:
  - Chunk documents deterministically; embed chunks; optional clustering tags as metadata.
  - Build HNSW per classic insertion (ef_construction, cap degree M).
  - Optionally store PQ codewords and sketches per node.
- Query:
  - HYDE embed; compute optional sketch and landmark distances.
  - DFRR-HNSW search:
    - Pivotization: choose small pivot set from cached entrypoints, sketch similarity, and PQ/landmark upper bounds.
    - Bucketed pulls: group frontier by coarse upper-bound buckets; pull-small batches; median-split oversized buckets.
    - Completeness: mark regions complete when min_ub falls below current best; prune.
    - Descent: select next-level pivots; refine at base with bounded efSearch using buckets.
  - Fusion: RRF with BM25/pg_trgm; optional light cross-encoder re-rank.
  - Synthesis: Compose final answer with citations.

## 5) Core Algorithms

### 5.1 HNSW Build (Correctness Baseline)
- Insert first node as global enterpoint.
- For node x:
  - Greedy descend from top to level(x)+1 (standard HNSW).
  - At each level, best-first with ef_construction; select up to M neighbors via heuristic; add undirected edges.
  - Enforce constant-degree hygiene (drop farthest edges until degree == M).
- Optional: store PQ/OPQ codewords; store SRP/PCA-sign sketch per node.

### 5.2 DFRR-HNSW Search (Kernel)
- Inputs: q, Graph(levels), PQ codebook, optional Sketch/Landmarks; cfg {ef_search, buckets, pull, pivots}.
- State: Visited bitset, Bucketed frontier by UB, Best actual distance, Complete region marks.

Pseudocode:
pub fn dfrr_search(q: &Query, hnsw: &Graph, ub: &impl UpperBound, cfg: &Cfg) -> Vec<NodeId> {
    let mut pivots = choose_pivots(q, hnsw, ub, cfg); // cache + sketch + landmarks
    for level in (0..hnsw.max_level()).rev() {
        let mut frontier = Bucketed::new(cfg.buckets);
        seed_frontier(&mut frontier, &pivots, level, ub);
        let mut best = INF;
        while !frontier.empty() && !stable(best) {
            let batch = frontier.pull_small(cfg.pull);
            for v in batch {
                let d = true_distance(q.vec, v);
                if d < best { best = d; }
                for u in neighbors(level, v) {
                    if !visited(u) {
                        mark_visited(u);
                        let u_ub = ub.ub(q.vec, u.centroid);
                        frontier.push(u, u_ub);
                    }
                }
            }
            if frontier.too_big() { frontier.median_split(); }
            prune_complete_regions(&mut frontier, best); // region min_ub < best => complete
        }
        pivots = select_descent_pivots(&frontier, best, level);
    }
    refine_bottom_level(q, hnsw, ub, cfg) // bucketed, bounded beam
}

Key traits:
- UpperBound: ub(q, node) -> f32 using PQ/landmarks for UB.
- BucketedFrontier: push, pull_small(k), median_split.
- Completeness: mark/is_complete(region).

### 5.3 RRF Fusion
- Inputs: ANN and BM25 lists larger than K.
- Procedure:
  - Convert to ranks.
  - Score: sum over lists of 1/(rrf_k + rank).
  - Tie-breaks: lower ANN true distance, then lower BM25 rank, then lower doc_id.
- Output: top-K fused results.

## 6) Design Choices and Guardrails
- Determinism: fixed seeds, stable tie-breaks; bounded randomness only for tie-breaks.
- Distances: fp32 (or fp16->fp32 refine) for scoring; PQ/OPQ 8-bit per subquantizer for UB; 4-bit used only as sketch (gating).
- Frontier pruning only pays off when UB is meaningful (PQ/landmarks); otherwise, DFRR behaves like a bucketed heap (correct but not faster).
- Ingest clustering tags are metadata; avoid biasing HNSW neighbor selection in v1.

## 7) Rust Implementation Plan (v1 Correctness)
Crates:
- embedder/: ONNXRuntime CPU, tokenizer, L2-normalized vectors.
- dfrr_hnsw/: graph.rs, pq.rs, sketch.rs, landmarks.rs, dfrr.rs, search.rs, types.rs.
- vecstore/: trait + inmem backend; Parquet snapshots; load/save graph adjacency and enterpoint.
- rrf/: fusion implementation.
- service/: tonic gRPC with pyO3 mirror; Search/Upsert/Snapshot/Stats.

Service API:
- EmbedTexts(inputs) -> Embeddings
- UpsertEmbeddings(ids, vectors)
- Search(query_text|query_vector, top_k, mode)
- Snapshot / LoadSnapshot
- Stats() {Coverage@K, expansions/query, p50/p95 latency}

Policy knobs:
- ef_search, pivot_count, bucket_count, pull size
- mode=fast|deep|recency|comprehensive
- time_decay, strict vs relaxed expansion

## 8) Observability, Metrics, and SLOs
- Primary quality: Coverage@K (did gold land in probed set?)
- Recall@K, MRR
- Efficiency: expansions/query, bucket pulls/query
- Latency: p50/p95/p99
- Cache: TTL entrypoint hit-rate; shard fan-out
- Storage: snapshot time, SSD page-ins (DiskANN hybrid)
- Stop/Go: If DFRR fails to improve Coverage@K at matched p95 vs HNSW, roll back; tune buckets/pivots/bounds before deeper changes.

## 9) Phase Roadmap (12–14 weeks)
- Phase 1 (Weeks 1–3): v1 correctness
  - HNSW build; DFRR search loop without PQ; deterministic tests; Parquet snapshots; basic gRPC/pyO3.
- Phase 2 (Weeks 4–6): Bounds + cache
  - PQ/OPQ UB integration; SRP sketch gating; Redis TTL entrypoints; A/B vs vanilla HNSW at matched p95.
- Phase 3 (Weeks 7–8): Concurrency & sharding
  - SIMD UB evals; rayon for parallelization; crossbeam lock-free frontier; shard graph by centroid prefix; k-way merge.
- Phase 4 (Weeks 9–11): Hypothesis graph optimization
  - RoarGraph (Rust) for belief state; FINGER sub-vector indices; learned hop predictor; DFRR belief state navigator.
- Phase 5 (Weeks 12–14): Production hardening
  - OpenTelemetry; gRPC service API polish; MLflow integration; Prometheus + Grafana; load testing & SLO validation.

## 10) Answers to Specific Design Questions

### 10.1 Adaptive threshold pruning + cone-based pruning
- Adaptive threshold policy:
  - Maintain rolling percentiles of UB and true distances (per shard/centroid). Set dynamic UB threshold τ so that min_ub(frontier) ≥ τ implies “unlikely improvement.”
  - τ can be computed from a smoothed estimate: τ = μ_best + α·σ_best or percentile-based (e.g., 10th percentile of seen bests).
  - When prior entropy is high, lower τ (explore); when evidence accumulates (stable best), raise τ (exploit).
- Cone-based pruning (directional gating):
  - Compute query direction unit vector q̂; for each candidate centroid c, compute cosθ = ⟨q̂, ĉ⟩.
  - Define half-angle θ_max adaptive via top-K angular spread; prune nodes with θ > θ_max (“outside cone”).
  - Combine with PQ cell/landmark UB: require both angular gate and UB gate; this drops obvious misses fast while preserving recall.
- Transitive pruning aided by lightweight ANN:
  - Use SRP/LSH sketches to preselect candidates within the cone; treat them as a cheap ANN prefilter feeding DFRR.
  - As expansions proceed, if a pivot’s region becomes complete, transitively mark its neighbors in the same coarse PQ cell complete unless a landmark triangle bound contradicts.
- Expected win: 60–70% pruning on dense neighborhoods at same recall when UB + cone agree; falls back gracefully when UB absent (behaves like bucketed heap).

### 10.2 Immediate path to DiskANN + HNSW+PQ hybrid
- Tiered storage (warm RAM + cold SSD):
  - Warm tier: in-memory HNSW+DFRR with PQ UB; handles hot partitions, low tail latency.
  - Cold tier: DiskANN (asynchronous SSD paging), warmed by PQ UB decisions; page-in only when UB suggests likely improvement below τ_disk.
- Orchestration:
  - Step 1: Run DFRR on warm tier; if best_true stabilizes and min_ub(frontier) ≥ τ_warm, stop.
  - Step 2: For unresolved candidates whose PQ UB < τ_disk, issue batched DiskANN probes (async); merge results via k-way merge; maintain deterministic tie-breaks.
  - Caching: LRU of decoded neighbor slices; TTL cache for hot entrypoints; prefetch next-likely pivot buckets.
- SLO guardrails:
  - Budget SSD IOPS per query; enforce back-pressure when frontier grows; yield and surface “deep dive” status in CRL.
- Practical trigger: Index sizes beyond ~50–100M vectors/node or p95 tail pressure at ≥1–2k qps.

### 10.3 Relative-order-aware proximity graph + fine-grained sub-vector search for EIG + RLAD + “Aristotle”
- Relative-order-aware graph:
  - Maintain edges chosen to preserve local rank order stability (neighbor lists optimized for monotone RkNN coverage). Use pruning that drops long triangles but preserves rank order under small perturbations.
- Fine-grained sub-vector search:
  - OPQ rotate; PQ subquantizers with 8 bits; select “salient” sub-vectors per query (late interaction) to refine ordering without full re-score; helps RRF tie-breaks.
- EIG (Expected Information Gain):
  - Treat frontier reduction as entropy reduction. Choose pivots maximizing EIG over region membership of nearest neighbors. Implement via small MLP predicting coverage and uncertainty per pivot.
- RLAD (Robust L1) component:
  - Use RLAD-style loss for learned bounds regressors (predict UB/coverage) to be robust to outliers; improves stability of gate decisions.
- “Aristotle” heuristic layer:
  - Codify rule-based priors (semantic headings, recency buckets, document types) feeding pivot selection and RRF tie-breaks; useful for explainability and control.
- Learned hop predictor:
  - Train a tiny model that predicts next pivot level descent and hop budget given current evidence (UBs, angular proximity, prior mass). This integrates with DFRR’s select_descent_pivots.

### 10.4 Mapping Dijkstra–Bellman-Ford hybrid to hypothesis graph traversal
- Hypothesis graph nodes: candidate explanations/answers; edges: entailment/transition costs (non-negative).
- Algorithm:
  - Local greedy extractions (Dijkstra-ish): expand best buckets of hypotheses with lowest UB cost.
  - Bulk relax (Bellman-Ford-ish): tighten bounds using global constraints (landmark relations, logical axioms); mark subgraphs complete when their min_ub exceeds current best.
  - Recursion: run blocked pulls without global strict ordering; median-split uncertain hypothesis buckets; descend to more concrete hypotheses when local best stabilizes.
- Benefit: Same $O(m\log^{2/3} n)$ shape inspires fewer “full sort” operations; practically yields fewer expansions for the same coverage in hypothesis space.

## 11) Data Structures and Files
- Graph:
  - levels: Vec<LevelGraph>; LevelGraph.nbrs: Vec<SmallVec<[NodeId; 32]>>; m: usize; max_level: usize; enterpoint.
- PQCodebook:
  - OPQ rotation matrices; centroids; codeword tables; UB eval functions.
- Sketcher:
  - SRP planes or PCA-sign bits; gating only.
- Parquet snapshots:
  - nodes.parquet {id: u64, vec: fixed_len_list<float32>, ts: i64, meta_crc: u32}
  - graph.bin adjacency per level; enterpoint; manifest.

## 12) Testing and Acceptance
- Build invariants: degree ≤ M; symmetric undirected edges.
- Search sanity: on Gaussian blobs, DFRR recall@50 within ±1% of vanilla HNSW at matched ef_search.
- RRF monotonicity: Adding BM25 never worsens top-K recall for lexical-friendly queries vs ANN-only.
- Chunk bounds: no chunk exceeds max_tokens + overlap; every chunk ≥ min_tokens unless doc shorter.
- Embedder validation: top-K neighbor overlap ≥ 0.99 at k=50 vs PyTorch reference; cosine drift mean < 2e-4.

## 13) Risks and Counterpoints
- If PQ/landmark bounds are loose, frontier pruning yields correctness but limited speedups; prioritize UB quality.
- Overly aggressive cone or adaptive thresholds can crater recall in rare clusters; enforce exploration entropy floors.
- Weight-only quantization must pass rank-preserving tests; otherwise revert to fp16/fp32.
- Multi-tenant isolation requires collection-per-tenant and mode controls; avoid premature distribution.

## 14) Immediate Next Steps
1. Lock core traits (Embedder, VecStore, ReRank) and service API endpoints.
2. Implement v1 HNSW + DFRR kernel without PQ; Parquet snapshots; deterministic tests.
3. Run A/B at matched p95: Coverage@K, expansions/query, p50/p95; report tail behavior.
4. Integrate PQ/OPQ UB and SRP sketch gating; add Redis TTL cache for entrypoints.
5. Wire policy knobs to Python agents; visualize “pivots explored” in CRL.
6. If DFRR improves Coverage@K at fixed p95, proceed to concurrency and sharding; if not, ship vanilla HNSW and iterate bounds.

## 15) Appendix A — Minimal Function Map
- dfrr_hnsw/:
  - build_graph(X, M, efc) -> Graph
  - dfrr_search(q, &Graph, &Cfg, pq: Option<&PQCodebook>, sketch: Option<&Sketcher>) -> Vec<NodeId>
  - choose_pivots(q, Graph, ...) -> SmallVec<NodeId>
  - seed_frontier(frontier, pivots, level, ub_fn)
  - pull_small(frontier, k) -> SmallVec<NodeId>
  - median_split(frontier)
  - tighten_bounds_and_prune(frontier, best)
  - refine_bottom_level(...)
- text_chunker/:
  - chunk(doc, cfg) -> Vec<Chunk>
  - sentence_split(text) -> Vec<Span>
  - semantic_cuts(spans, model) -> Vec<Span>
  - pack_blocks(spans, max_tokens, min_tokens, overlap) -> Vec<Chunk>
  - cluster_chunks(chunks, k, algo) -> Vec<Chunk>
- rrf/:
  - fuse(ann: Vec<(DocId,f32)>, bm25: Vec<(DocId,f32)>, cfg) -> Vec<(DocId,f32)>

## 16) Appendix B — DFRR Bucket Design and Completeness
- Buckets: 8–16 coarse bins by UB distance (configurable).
- Pull-small: k=4–8 per step; chosen from lowest UB bucket.
- Median-split: when bucket size exceeds S, split by median UB; avoids full resort.
- Regioning: group nodes by pivot or coarse PQ cell; mark region complete when min_ub(region) ≥ best_true.
- Degenerate mode: If pq absent, UB=∞; algorithm reduces to bucketed best-first and remains correct.

## 17) Appendix C — DiskANN Integration Sketch
- Trigger: unresolved candidates with UB below τ_disk.
- Batch SSD probes: schedule via async runtime (Tokio) with IOPS budget; overlap compute and I/O.
- Merge: k-way merge with deterministic tie-breaks; reuse decoded buffers across queries; track SSD page-ins metric.
- Snapshot: keep warm-tier graph and node vectors; cold-tier index versioned; manifest ensures crash safety.

## 18) Appendix D — Complexity Lens (Informal)
- Inspiration: Deterministic directed SSSP achieves $O(m\log^{2/3} n)$ by reducing frontier size via pivots and avoiding full priority queue ordering with block/median pulls.
- Translation: DFRR shrinks candidate frontier structurally (bounds + pivots + buckets) rather than strictly sorting; fewer expansions at similar recall; improved tails.

## 19) Appendix E — A/B Plan (Blocked Beam vs Heap)
- Setup: Same corpus, same embedder, same HNSW build, same ef_search; compare vanilla heap vs DFRR bucketed beam.
- Metrics: Coverage@K, Recall@K, expansions/query, p50/p95/p99.
- Ablations: with/without PQ UB; with/without cone gating; entropy floor on/off.
- Acceptance: DFRR must improve Coverage@K or reduce expansions without hurting p95; otherwise revert and tune bounds.
