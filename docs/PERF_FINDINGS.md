# dfrr_hnsw Performance Findings (2026-02-16)

## Scope

- Direct crate-level benchmark on kernel path only (no CLI simulation paths).
- Corpus: `stanfordnlp/dspy` checked out at
  `/private/tmp/sca-bench-dspy-1771208574/dspy`.
- Harness: `crates/dfrr_hnsw/examples/dfrr_bench.rs`.
- Mode: synthetic vectors over real chunk order; one line per chunk (`--chunk-lines 1`).
- Default vector dimension: `768`, top-k: `10`, `queries=2000` (unless noted).

## Command template

```bash
cargo run --release -p semantic-code-dfrr-hnsw --example dfrr_bench -- \
  --repo /private/tmp/sca-bench-dspy-1771208574/dspy \
  --chunk-lines 1 \
  --max-chunks <N> \
  --dim 768 \
  --top-k 10 \
  --queries <Q> \
  --ef-search <ef_s> \
  --ef-construction <ef_c> \
  --max-neighbors <M> \
  --max-levels <L>
```

## Current run status

- `perf` profiling utility is not available in this environment (`perf: command not found`).
- Measurements are timing-based and already include build + search wall-clock.

## Controlled one-change experiment (zero-copy `Vec<Vec<f32>>`, heap frontier only)

- Scope: reverted `build.rs` to prior zero-copy style and applied only one experimental change in `build.rs`: binary-heap frontier maintenance in `search_level` (candidate ordering still re-stabilized with final sort).
- This keeps vector representation as `Vec<Vec<f32>>` and does not introduce contiguous-row or extra index metadata.

| max-chunks | build_ms | build_per_sec | query_ms_p50 | query_ms_p95 | query_ms_mean | query_qps | notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10,000 | `6364.802` | `1571.141` | `0.911` | `4.276` | `1.322` | `756.500` | 1-change heap frontier path |
| 50,000 | `35161.782` | `1421.998` | `0.958` | `4.456` | `1.475` | `677.695` | 1-change heap frontier path |
| 100,000 | `73144.512` | `1367.157` | `0.972` | `4.335` | `1.408` | `709.935` | 1-change heap frontier path |

## Baseline vs optimized snapshot

- Baseline `100k` (pre-top-5 changes): `251599.001 ms`.
- Optimized `100k` (post-top-5 changes): `200969.743 ms`.
- Improvement: `~20.1%` reduction in build time for this configuration.

## First-four leverage pass (build.rs) re-benchmark

- `search_level` candidate handling moved to heap-based maintenance, `search_level`/descent now consume contiguous rows + cached norms metadata path.
- This pass is intended to address:
  - ordered insertion maintenance,
  - candidate allocation reuse,
  - vector materialization memory layout,
  - repeated `NodeId` conversion churn.

| max-chunks | build_ms | build_per_sec | query_p50_ms | query_p95_ms | query_mean_ms | query_qps | notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10,000 | `27090.290` | `369.136` | `1.258` | `3.554` | `1.678` | `595.975` | slower than previous optimized baseline |
| 50,000 | `184383.695` | `271.174` | `1.332` | `6.330` | `1.871` | `534.521` | slower than previous optimized baseline |

100k run for the first-four pass is still in progress; prior runs on this machine were extremely slow past 50k with this patchset and are being re-run for deterministic completion before finalizing the row.

## Baseline scaling results (10k/100k query sweep)

| max-chunks | build_ms | build_per_sec | query_p50_ms | query_p95_ms | query_mean_ms | query_qps | notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1,000 | `1085.351` | `921.361` | `1.016` | `1.349` | `1.130` | `885.127` | build dominates less at tiny scale |
| 5,000 | `7698.199` | `649.503` | `1.197` | `3.022` | `1.492` | `670.052` | build dominates |
| 10,000 | `16039.422` | `623.464` | `1.269` | `3.733` | `1.668` | `599.537` | optimized (post-change) |
| 50,000 | `94695.071` | `528.011` | `1.321` | `6.290` | `1.890` | `529.158` | optimized (post-change) |
| 100,000 | `200969.743` | `497.587` | `1.333` | `6.410` | `1.926` | `519.131` | optimized (post-change), still build bottleneck |

### Query scaling sanity check

100k corpus, 20k queries:
- 100k-query results were being re-run for longer windows to capture a stable recall-latency profile; a completed 20k-query capture is still pending due long-running environment conditions.

100k corpus, 2k queries (optimized, no recall-path change):
- build_ms: `200969.743`
- query_p50: `1.333`
- query_p95: `6.410`
- query_mean: `1.926`
- query_qps: `519.131`

Search still stays far below build cost at this size.

## Sensitivity slices (10k chunks unless otherwise noted)

| config | build_ms | build_per_sec | query_p50_ms | query_p95_ms | query_mean_ms | query_qps |
|---|---:|---:|---:|---:|---:|---:|
| `ef_construction=64`, `max_neighbors=16`, `ef_search=64` | `15283.859` | `654.285` | `1.227` | `5.665` | `1.635` | `611.652` |
| `ef_construction=128`, `max_neighbors=16`, `ef_search=64` | `17031.050` | `587.163` | `1.255` | `5.777` | `1.689` | `591.990` |
| `ef_construction=128`, `max_neighbors=32`, `ef_search=64` | `38074.872` | `262.640` | `1.998` | `3.314` | `2.369` | `422.152` |
| `ef_construction=128`, `max_neighbors=8`, `ef_search=64` | `8280.023` | `1207.726` | `0.797` | `4.014` | `1.133` | `882.850` |
| `ef_construction=128`, `max_neighbors=16`, `ef_search=32` | `17100.504` | `584.778` | `0.772` | `3.419` | `1.017` | `983.278` |
| `ef_construction=128`, `max_neighbors=16`, `ef_search=256` | `16909.561` | `591.381` | `3.769` | `9.712` | `4.617` | `216.595` |
| `max_levels=8` (all else default) | `16520.262` | `605.317` | `1.226` | `5.667` | `1.615` | `619.066` |
| `max_levels=24` (all else default) | `17445.592` | `573.211` | `1.249` | `5.754` | `1.644` | `608.258` |

## Key findings

1) **Build is the bottleneck by far for real corpus sizes**
   - At 100k chunks, index construction (~252s) dominates total run time.
   - Queries are comparatively cheap: few milliseconds per request.

2) **Scaling appears superlinear in effective cost**
   - Throughput drops from ~921 chunks/s (1k) to ~397 chunks/s (100k).
   - This is consistent with multiple O(log n) / O(n) hotspots in build internals.

3) **`ef_search` mostly controls query latency, not build**
   - Increasing `ef_search` from 64 to 256 raises query latency heavily with minimal build impact.
   - Increasing `ef_construction` influences build more than query.

4) **Memory traffic and allocation patterns likely dominate around build stage**
   - Current build code repeatedly materializes visit/entry state with per-call patterns and repeated candidate sorting behavior that grows in total cost with node count.
   - A one-change `BinaryHeap` frontier on `search_level` improved run time versus the older baseline in this environment, suggesting the earlier multi-change pass was dominated by other regressions (not this frontier change).

### Bitmap / roaring consideration

- For dense, contiguous `NodeId` visit tracking in `search_level`, a `Vec<u32>` token mark remains superior to `Vec<bool>` and Roaring/bitmap for this workload:
  - O(1) direct index writes/reads.
  - No hash/trie overhead.
  - Predictable cache-line traversal pattern.
- If frontier membership de-duplicates become the bottleneck (stale revisit checks), a custom dense bitset (word-packed `u64` slices) may be a compromise worth benchmarking, but RoaringBitmap is likely to be a worse fit for dense local IDs and high-hit search paths.

## Top-5 highest-leverage items addressed

### 1) Replace linear reverse entrypoint scan (largest build hotspot)
- Location: `crates/dfrr_hnsw/src/build.rs` (`insert_node` / `entrypoint_for_level` path).
- Change: now maintain per-level entrypoint cache (`BuildIterationState::level_entrypoints`) and O(1) lookup.

### 2) Replace per-search `Vec<bool>` visited allocation
- Location: `search_level` path in `crates/dfrr_hnsw/src/build.rs`.
- Change: token-based reuse (`visit_marks` + `visit_token`) avoids reallocation every insertion.

### 3) Preallocate candidate worklists in construction-time search
- Location: `search_level` in `crates/dfrr_hnsw/src/build.rs`.
- Change: `Vec::with_capacity(ef)` for `candidates` / `to_process`.

### 4) Reduce unnecessary membership scans in back-edge maintenance
- Location: `keep_bidirectional_neighbors` in `crates/dfrr_hnsw/src/build.rs`.
- Change: single pass with in-loop flag instead of `contains()` + second path.

### 5) Remove scratch-vector clone during vector materialization
- Location: `materialize_vectors` in `crates/dfrr_hnsw/src/build.rs`.
- Change: allocate final row directly and dequantize into it.

## Token-to-work conversion

- The benchmark currently prints a best-effort token proxy as:
  - `approx 4 chars/token`.
- This is an approximation only; real tokenizer tokens can differ significantly.
- Recommended: run the same sweep with corpus token counts from the exact embedding/model tokenizer for final projections.

## 1k/10k/100k/1M projection

Observed 1M-point projection from 100k sample:
- Linear extrapolation: ~42 minutes.
- Superlinear trend in this dataset suggests practical range could be slower (multiple hours at worst without optimizations).
- This is why indexing profile is the principal lever before tuning query knobs.

## Profile-Guided Optimization (PGO)

DFRR benefits from PGO through SCA's build pipeline — no separate DFRR PGO
script is needed.

### How it works

SCA consumes DFRR as a library dependency via `[patch]`. When SCA's PGO
pipeline (`just build-pgo`) instruments the binary with `-Cprofile-generate`,
all DFRR code compiled into the binary is instrumented alongside SCA. The
training workload exercises DFRR's hot paths (HNSW graph traversal, distance
computation, neighbor selection) through SCA's index and search operations.

After training, `llvm-profdata` merges the profile data and the final
`-Cprofile-use` build applies optimizations across the full dependency tree,
including DFRR.

### PGO Cargo profiles

PGO profiles were added to DFRR's `Cargo.toml` for consistency with SCA:

| Profile | LTO | Strip | Purpose |
|---|---|---|---|
| `release-pgo-generate` | thin | no | Instrumented build (needs symbols) |
| `release-pgo-use` | fat | yes | Optimized build with profile data |

When SCA patches DFRR into its workspace, SCA's own profile definitions take
effect. DFRR's matching profiles ensure consistent settings if DFRR is built
standalone (e.g., for benchmarks).

### Expected benefit

PGO typically yields 10–20% throughput improvement on tight loops. For DFRR,
the primary beneficiaries are:

- **Distance computation** — called millions of times during graph construction
  and search. PGO enables aggressive inlining and branch prediction.
- **Graph traversal** — `search_level` neighbor iteration patterns become
  predictable to the CPU branch predictor with profile data.
- **Candidate selection** — heap operations in frontier maintenance benefit
  from optimized comparison inlining.
