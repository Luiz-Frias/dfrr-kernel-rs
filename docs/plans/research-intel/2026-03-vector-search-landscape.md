# Industry Intelligence Brief — Vector Search Landscape (March 2026)

**Captured**: 2026-04-17
**Source window**: Week of March 28, 2026
**Purpose**: Point-in-time snapshot of the vector-search field to diff against future state. Rolling log; append new briefs as separate dated files.

---

## 1. Research & Algorithmic Developments

### d-HNSW — Pointer-Chasing Problem (UC Santa Cruz, arxiv:2603.13591)
First RDMA-based vector search engine for disaggregated memory. Identifies HNSW's primary weakness in distributed settings: **pointer-chasing traversal** generates thousands of unpredictable memory hops per query.

- **Performance**: `<0.01×` query latency, `>100×` throughput vs baselines
- **Key innovations**: balanced clustering (capacity-constrained k-means++), RDMA-friendly contiguous graph layout, query-aware batched loading
- **DFRR relevance**: see `d-hnsw-transfer-opportunities.research.md`

### GEM — Native Graph Index for Multi-Vector Retrieval (HKUST, arxiv:2603.20336)
Multi-vector paradigm (ColBERT-style) gaining traction. GEM introduces a native graph index built at the set level.

- **Mechanism**: Earth Mover's Distance (EMD) for construction, Chamfer similarity for queries
- **Results**: 16× speedup over SOTA across multimodal and OOD benchmarks
- **Impact**: single-vector ANN increasingly insufficient for modern production retrieval
- **DFRR relevance**: see `multi-vector-maxsim-integration.research.md`

### Filtered ANN Taxonomy (arxiv:2602.11443 / arxiv:2602.06721)
New taxonomies categorize filtering strategies across FAISS, Milvus, pgvector. **Metadata filtering integrated during traversal — rather than post-hoc — remains unsolved** at scale for the HNSW ecosystem.

- **DFRR relevance**: see `filtered-search-traversal.research.md`

### Breaking the Sorting Barrier for Directed SSSP (Duan et al., STOC 2025)
Already captured in prior session context. Referenced here for completeness; DFRR's bucketed frontier derives from this line of work.

---

## 2. Vector Database Market & Infrastructure

Market shifting toward **composable primitives** — vector engines as fundamental infrastructure, not standalone SaaS.

| Vendor | March 2026 Development | Technical Impact |
|---|---|---|
| **Qdrant** | $50M Series B | Relevance Feedback Queries + "Qdrant Edge". **Replaced RocksDB with Gridstore** |
| **Weaviate** | v1.36 HFresh Release | Disk-based billion-scale indexing (SPFresh-inspired); **4–32× memory savings** |
| **Chroma** | v1.5.5 Update | BM25/SPLADE hybrid retrieval + persistent client support |
| **Zilliz** | Azure BYOC + CMEK GA | Cleared enterprise compliance blockers for sovereign infrastructure |
| **Pinecone** | Model Migration | Pinecone Assistant shifted to Claude Sonnet 4.5 |

**Strategic shift**: Qdrant's positioning emphasizes composable primitives over fixed pipelines. Broader trend toward high-performance predictable kernels (**often Rust**) integrated into larger agentic workflows. DFRR fits this profile exactly.

---

## 3. LLM Inference & Agent Infrastructure

### KV Cache Optimization Survey (Dell, arxiv:2603.20397)
Five optimization paths:
1. **Eviction**: H2O, SnapKV, Ada-KV
2. **Compression**: KIVI, KVQuant, MiniCache
3. **Hybrid memory**: PagedAttention, InfiniGen
4. **Attention mechanisms**: Linear attention variants
5. **Combination strategies**

**Key insight**: at 128K context, a 7B model's KV cache (~64GB) exceeds standard A100 VRAM. This bottleneck drives long-context LLMs to offload retrieval to **external vector stores**, increasing demand for high-throughput vector infrastructure.

---

## 4. Enterprise AI Adoption & Market Share

### Anthropic Enterprise Growth (Ramp / Anthropic Economic Index)

- **Spending capture**: Anthropic captures ~70–73% of new enterprise AI spending among first-time buyers
- **Market share**: ~32% of enterprise LLM market; significant inversion against OpenAI in new business sectors
- **Usage patterns**: task concentration in Claude.ai dropped (top 10 tasks fell from 24% → 19%), signaling more diverse, general-purpose enterprise use

---

## 5. Systems Programming — Rust & Formal Verification

### RustVerify 2026
- Focus on integrating **Creusot, Kani, Verus** into production systems code
- Verus integration: **"never-panic" guarantees** planned for Rust's upcoming effect system
- Formal verification transitioning from academic use → practical requirement for memory-safe kernels in regulated industries (HIPAA/CMEK)

**DFRR relevance**: the "no panic in production" invariant already in CLAUDE.md (`#![deny(clippy::panic)]`) aligns with this direction. Future Verus annotation of core DFRR types is plausible.

---

## Summary of Actionable Insights

1. **Architectural gaps in HNSW ecosystem** — two biggest technical openings:
   - Pointer-chasing weakness in distributed / disaggregated settings
   - Lack of efficient integrated metadata filtering during traversal

2. **Paradigm shift toward multi-vector retrieval** — indices must now support "sets of embeddings" natively to remain competitive. Single-vector ANN is becoming niche.

3. **Write-heavy workloads** — market leaders (Qdrant, Weaviate) are prioritizing update queues and back-pressure management for high-frequency writes from agentic systems.

4. **Composable primitives** are the architectural wrapper vendors are aligning on — Rust kernels integrated into larger workflows, not monolithic SaaS. DFRR's framing as "graph-agnostic search primitive" is on-trend.

5. **Billion-scale requires disk** — Weaviate's SPFresh-inspired v1.36, Azure AI Search's DiskANN-based production, MCGI's 3× DiskANN latency reduction. Purely in-memory is increasingly the "small deployment" regime.

---

## What to Watch For (diff targets for future briefs)

- Does the ACORN `γ` densification approach get displaced by something without the index-size blowup?
- Does RaBitQ or newer quantization schemes become the default over PQ/SQ8?
- Does MCGI's 3× DiskANN latency lead translate to production adoption?
- Does Qdrant's Gridstore replacement of RocksDB propagate to other vector DBs?
- Verus "never-panic" effect system — does it ship with a concrete Rust release?

---

## Related Research Docs

- `multi-vector-maxsim-integration.research.md` — GEM integration
- `filtered-search-traversal.research.md` — ACORN / filter taxonomy
- `d-hnsw-transfer-opportunities.research.md` — d-HNSW transfer map
- `optimistic-routing-ada-ef.research.md` — NeurIPS 2025 + SIGMOD 2026 routing papers
- `bed-llm-primitives-transfer.research.md` — BED-LLM primitive decomposition
- `trie-lexical-cluster-routing.research.md` — code-search-specific pre-filter
