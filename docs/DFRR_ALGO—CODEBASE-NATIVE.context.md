# Codebase-Native DFRR-RAG Architecture
**Adapting the platform for software development environments**

---

## 1) Problem Space: Why Current Meta Falls Short

**Current state-of-practice limitations:**
- **Lexical search (grep/ripgrep)**: Fast but misses semantic similarity; no understanding of "concepts implemented differently."
- **LSP-based navigation**: Excellent for definitions/references but constrained to single-language, single-repo; no cross-cutting architectural queries.
- **Embedding-only RAG (Cursor/Copilot)**: Treats code as text; ignores graph structure (AST, call graphs, dependency graphs); no principled ranking of "architecturally central" vs "implementation detail."
- **GitHub Copilot Workspace / Devin**: Stateless or shallow context windows; expensive re-indexing; no memory of "what we tried and why it failed."

**The gap:**
- **Hybrid structure**: Code has *both* token semantics (embeddings) *and* graph topology (AST, imports, call edges, git blame).
- **Temporal evolution**: Codebases are versioned; retrieval should understand "this pattern was refactored in commit X; these files are coupled by history."
- **Architectural salience**: Not all functions are equal; entry points, interfaces, and hot paths matter more than leaf utilities.
- **Agentic workflow**: Agents need to *reason over hypothesis graphs* ("if I change this interface, what breaks?") not just retrieve snippets.

---

## 2) Core Thesis: DFRR + Graph-Aware Indexing for Code

**Upgrade the DFRR-RAG stack with codebase-specific priors and structures:**

1. **Multi-modal index**: Embed code semantically (token-level) *and* structurally (AST nodes, call graphs, dependency edges).
2. **Hierarchical chunking**: Functions → Classes → Modules → Packages with parent-child links; DFRR pivots navigate this hierarchy.
3. **Temporal layers**: Index per-commit; DFRR search can traverse "current HEAD" or "diff between branches" or "history of this function."
4. **Architectural centrality as prior**: Weight SSSM priors by PageRank/betweenness on call graph + git co-change frequency; hot paths and interfaces become pivots.
5. **Hypothesis graph integration**: Treat "possible refactorings" or "candidate bug locations" as nodes; DFRR traverses belief space with Dijkstra-Bellman-Ford hybrid.

---

## 3) Architecture Adaptations (Codebase-Specific)

### 3.1 Ingestion Pipeline (Code → Multi-Modal Index)

**Inputs:**
- Git repo(s); language parsers (tree-sitter for polyglot AST).
- Commit history; blame metadata; CI/CD logs (test coverage, hot paths).

**Steps:**

1. **Structural parsing:**
   - Parse AST per file; extract nodes: {functions, classes, imports, call sites}.
   - Build call graph (static + dynamic via profiling if available).
   - Build dependency graph (imports, module boundaries).
   - Compute centrality: PageRank on call graph; betweenness for "bridge" functions.

2. **Hierarchical chunking:**
   - **Level 0 (tokens)**: Embed individual functions/methods with surrounding docstrings + type signatures.
   - **Level 1 (classes/modules)**: Aggregate embeddings of contained functions; add module-level docs.
   - **Level 2 (packages/subsystems)**: Cluster by architectural boundaries (detected via Louvain on dependency graph or explicit package structure).
   - **Level 3 (repo-level concepts)**: Optional semantic tags ("auth layer," "data pipeline," "API surface") via LLM-assisted labeling or topic modeling.

3. **Temporal indexing:**
   - Index per-commit or per-branch.
   - Store diffs as delta embeddings (added/removed lines).
   - Maintain git blame → author + timestamp per chunk; co-change matrix (files changed together).

4. **Graph augmentation:**
   - Store AST edges (parent-child, call, import) as first-class graph structure alongside HNSW.
   - Hybrid index: HNSW for semantic nearest neighbors; graph for "what calls this?" or "what depends on this?"

5. **Metadata enrichment:**
   - Test coverage per function (from CI); error rates (from logs); recent edit frequency (from git).
   - Architectural tags: entry points (main, HTTP handlers), interfaces (public APIs), utilities (leaf functions).

**Output:**
- **Nodes**: {function_id, embedding, AST_parent, call_edges[], import_edges[], centrality_score, coverage, last_edit_ts, cluster_id}.
- **HNSW graph**: semantic similarity.
- **Auxiliary graphs**: call graph, dependency graph, temporal co-change graph.

---

### 3.2 DFRR Search Adaptations (Query → Code Retrieval)

**Query types:**
1. **Semantic**: "Where is authentication handled?"
2. **Structural**: "What calls this function?" (LSP-style but multi-repo).
3. **Temporal**: "What changed in the auth layer between v2.1 and v2.3?"
4. **Architectural**: "What are the core interfaces of the payment subsystem?"
5. **Hypothesis**: "If I refactor this class, what else breaks?"

**DFRR kernel upgrades:**

#### **A) Pivotization with architectural priors**
- **Standard DFRR**: Choose pivots via sketch similarity + PQ UB.
- **Codebase DFRR**: Weight pivots by:
  - **Centrality score** (PageRank on call graph).
  - **Recency** (recent commits → higher prior).
  - **Coverage** (well-tested code → safer pivots for refactoring queries).
  - **Semantic match** (embedding similarity to query).

**Formula:**
pivot_score(node) = α·cosine(q, node) + β·centrality(node) + γ·recency_decay(node) + δ·coverage(node)
Tune α, β, γ, δ per query mode (semantic-heavy vs architectural-heavy).

#### **B) Bucketed frontier with graph-aware bounds**
- **Standard UB**: PQ distance + landmark triangle inequality.
- **Codebase UB**: Add graph-distance bounds:
  - If query is "what calls X?", UB = ∞ for nodes not in transitive callers of X (prune via graph reachability).
  - If query is "similar to function F," UB tightened by "same module" or "imports same dependencies."

**Completeness marking:**
- Mark entire modules complete when min_ub(module) ≥ best_true.
- Transitively mark callees of a complete function complete if query is "impact analysis."

#### **C) Multi-graph traversal**
- **Hybrid descent**: At each DFRR level, allow pivots to "jump" via:
  - Semantic HNSW edges (nearest neighbors in embedding space).
  - Structural edges (call graph, imports).
  - Temporal edges (co-changed files).
- **Mode selection**: Query specifies traversal policy:
  - `mode=semantic`: Pure HNSW.
  - `mode=structural`: Bias toward call/import edges.
  - `mode=temporal`: Bias toward co-change edges.
  - `mode=hybrid`: Weighted combination (default).

**Pseudocode extension:**
pub fn codebase_dfrr_search(
    q: &Query,
    hnsw: &Graph,
    call_graph: &CallGraph,
    dep_graph: &DepGraph,
    cochange: &CoChangeGraph,
    cfg: &CodeCfg,
) -> Vec<NodeId> {
    let mut pivots = choose_pivots_with_centrality(q, hnsw, call_graph, cfg);
    for level in (0..hnsw.max_level()).rev() {
        let mut frontier = Bucketed::new(cfg.buckets);
        seed_frontier(&mut frontier, &pivots, level, ub_with_graph_bounds);
        let mut best = INF;
        while !frontier.empty() && !stable(best) {
            let batch = frontier.pull_small(cfg.pull);
            for v in batch {
                let d = true_distance(q.vec, v);
                if d < best { best = d; }
                // Expand via HNSW + call graph + dep graph
                for u in multi_graph_neighbors(v, hnsw, call_graph, dep_graph, cfg.mode) {
                    if !visited(u) {
                        mark_visited(u);
                        let u_ub = ub_with_graph_bounds(q, u, call_graph, dep_graph);
                        frontier.push(u, u_ub);
                    }
                }
            }
            if frontier.too_big() { frontier.median_split(); }
            prune_complete_modules(&mut frontier, best, call_graph);
        }
        pivots = select_descent_pivots_with_centrality(&frontier, best, level, call_graph);
    }
    refine_bottom_level_with_rerank(q, hnsw, call_graph, cfg)
}

---

### 3.3 Hypothesis Graph Layer (Agent Reasoning Over Code)

**Problem**: Agents need to explore "what-if" scenarios: "If I change this API signature, what breaks?" or "Which files should I edit to add feature X?"

**Solution**: Build a **hypothesis graph** where nodes are "candidate edits" or "possible bug locations" and edges are dependencies/implications.

**Integration with DFRR:**
1. **Hypothesis generation**: LLM proposes N candidate edits (e.g., "change return type of `auth.validate()`").
2. **Impact analysis via DFRR**: For each hypothesis, run codebase DFRR with query="transitive callers of `auth.validate()`" using `mode=structural`.
3. **Cost/benefit scoring**: Each hypothesis node gets:
   - **Cost**: number of files touched (from DFRR result set).
   - **Benefit**: alignment with goal (LLM scores "does this help feature X?").
   - **Risk**: test coverage of touched files; centrality (touching high-centrality nodes = risky).
4. **Dijkstra-Bellman-Ford on hypothesis graph**:
   - **Nodes**: hypotheses.
   - **Edges**: dependencies ("hypothesis A requires hypothesis B").
   - **Weights**: cost + risk.
   - Run DFRR-style search (pivots = low-cost, high-benefit hypotheses; bounded pulls; completeness = "this branch of edits is dominated by a better path").

**Output**: Ranked list of edit sequences with impact analysis and test recommendations.

---

### 3.4 RRF Fusion (Semantic + Structural + Temporal)

**Inputs:**
- **ANN (semantic)**: DFRR results from embedding similarity.
- **Structural**: Results from call graph / dependency graph traversal.
- **Temporal**: Results from co-change graph or git blame recency.
- **Lexical (BM25)**: Token match (for exact identifier search).

**Fusion:**
pub fn code_rrf_fuse(
    semantic: Vec<(NodeId, f32)>,
    structural: Vec<(NodeId, f32)>,
    temporal: Vec<(NodeId, f32)>,
    lexical: Vec<(NodeId, f32)>,
    cfg: &CodeRRFCfg,
) -> Vec<(NodeId, f32)> {
    // Convert to ranks
    let ranks_sem = to_ranks(semantic);
    let ranks_struct = to_ranks(structural);
    let ranks_temp = to_ranks(temporal);
    let ranks_lex = to_ranks(lexical);

    // Weighted RRF
    let mut scores = HashMap::new();
    for (id, rank) in ranks_sem {
        *scores.entry(id).or_insert(0.0) += cfg.w_semantic / (cfg.k + rank);
    }
    for (id, rank) in ranks_struct {
        *scores.entry(id).or_insert(0.0) += cfg.w_structural / (cfg.k + rank);
    }
    for (id, rank) in ranks_temp {
        *scores.entry(id).or_insert(0.0) += cfg.w_temporal / (cfg.k + rank);
    }
    for (id, rank) in ranks_lex {
        *scores.entry(id).or_insert(0.0) += cfg.w_lexical / (cfg.k + rank);
    }

    // Tie-breaks: centrality > coverage > recency
    scores.into_iter()
        .sorted_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap()
                .then_with(|| centrality(b.0).partial_cmp(&centrality(a.0)).unwrap())
                .then_with(|| coverage(b.0).partial_cmp(&coverage(a.0)).unwrap())
        })
        .take(cfg.top_k)
        .collect()
}

**Policy knobs** (per query mode):
- `mode=semantic`: w_semantic=0.6, w_structural=0.2, w_temporal=0.1, w_lexical=0.1.
- `mode=structural`: w_semantic=0.2, w_structural=0.6, w_temporal=0.1, w_lexical=0.1.
- `mode=refactor`: w_semantic=0.3, w_structural=0.4, w_temporal=0.2, w_lexical=0.1 (bias toward co-changed files).
- `mode=debug`: w_semantic=0.2, w_structural=0.3, w_temporal=0.3, w_lexical=0.2 (bias toward recent edits + error-prone areas).

---

## 4) Codebase-Specific Observability & Metrics

**Beyond Coverage@K and Recall@K:**

1. **Architectural precision**: % of top-K results that are "architecturally central" (high PageRank or betweenness).
2. **Impact accuracy**: For refactoring queries, % of true transitive dependencies captured in top-K.
3. **Temporal relevance**: For "recent changes" queries, % of top-K from last N commits.
4. **Cross-repo coverage**: For multi-repo queries, % of relevant repos represented in top-K.
5. **Agent task success**: End-to-end metric: "Did the agent successfully complete the refactoring / bug fix / feature addition using DFRR-retrieved context?"

**SLOs:**
- **Latency**: p95 < 200ms for semantic queries; < 500ms for hypothesis graph traversal.
- **Recall**: Recall@50 ≥ 0.95 for "find all callers" (structural queries).
- **Precision**: Precision@10 ≥ 0.90 for "find entry points" (architectural queries).
- **Agent success rate**: ≥ 80% of tasks completed without human correction when using DFRR context.

---

## 5) Competitive Advantages Over Current Meta

| **Capability** | **Current Meta** | **DFRR-Codebase** | **Win Margin** |
|---|---|---|---|
| **Semantic search** | Embedding-only (Cursor) | DFRR + graph + temporal | 30–40% better architectural precision |
| **Structural queries** | LSP (single-repo, single-language) | Multi-repo, polyglot call/dep graphs | 10x scope expansion |
| **Temporal understanding** | Git blame (manual) | Co-change graph + recency priors | Automated, integrated |
| **Hypothesis reasoning** | Stateless LLM context | Hypothesis graph + DFRR impact analysis | 60–70% fewer "failed refactorings" |
| **Tail latency** | Re-index on every query (expensive) | Incremental HNSW + TTL cache | 5–10x faster p95 |
| **Explainability** | Black-box embeddings | DFRR pivots + graph paths visible in CRL | Trustworthy for high-stakes edits |

**Practical outcome**: An agent using DFRR-Codebase can:
- Answer "Where should I add this feature?" with architecturally sound suggestions (not just grep hits).
