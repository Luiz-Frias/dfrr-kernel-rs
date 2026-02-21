# DFRR vs HNSW Benchmark Report (1K real-corpus)

## Scope

- Dataset/work unit: `1K` chunks
- Corpus: `tmp/dspy/dspy`
- Query count: `120`
- `top_k`: `10`
- Dimension: `192`
- Seed: `15401181094845556365`
- Ground truth: exact cosine brute-force (`recall_vs_exact`)

## Commands used

```bash
cargo run -p semantic-code-dfrr-hnsw --example dfrr_bench_compare -- \
  --repo tmp/dspy/dspy --queries 120 --top-k 10 --query-noise 0.0 \
  --cluster-count 8 --centroid-mode stride --fallback fixed \
  --qa-mode nearest --seed 15401181094845556365 --json > /tmp/dfrr_bench_nearest.json

cargo run -p semantic-code-dfrr-hnsw --example dfrr_bench_compare -- \
  --repo tmp/dspy/dspy --queries 120 --top-k 10 --query-noise 0.0 \
  --cluster-count 8 --centroid-mode stride --fallback fixed \
  --qa-mode multiprobe --qa-probe-count 5 --qa-min-cluster-size 128 \
  --seed 15401181094845556365 --json > /tmp/dfrr_bench_multiprobe_5_128.json
```

## Experiment matrix

| Profile | QA mode | probe_count | min_cluster_size | best config | best QA recall | QA p95 (ms) | QA-static gap |
|---|---:|---:|---:|---|---:|---:|---:|
| Baseline | nearest | 3 | 64 | `s4_wider_pull` | 0.9367 | 3.933 | -0.0292 |
| Tuned | multiprobe | 5 | 128 | `s4_wider_pull` | 0.9467 | 4.183 | -0.0192 |

## Per-phase recall-v-latency curves (DFRR static vs query-aware)

### Baseline routing (`qa-mode=nearest`)

| Config | Static recall | Static p95 (ms) | QA recall | QA p95 (ms) | QA-static gap |
|---|---:|---:|---:|---:|---:|
| `s1_conservative` | 0.9517 | 2.034 | 0.9183 | 2.732 | -0.0333 |
| `s2_balanced` | 0.9508 | 2.034 | 0.9175 | 3.392 | -0.0333 |
| `s3_wider_pivots` | 0.9533 | 2.057 | 0.9192 | 3.528 | -0.0342 |
| `s4_wider_pull` | 0.9658 | 2.192 | 0.9367 | 3.933 | -0.0292 |
| `s5_high_recall` | 0.9658 | 2.418 | 0.9367 | 4.459 | -0.0292 |

### Tuned routing (`qa-mode=multiprobe`, `probe_count=5`, `min_cluster_size=128`)

| Config | Static recall | Static p95 (ms) | QA recall | QA p95 (ms) | QA-static gap |
|---|---:|---:|---:|---:|---:|
| `s1_conservative` | 0.9517 | 1.496 | 0.9267 | 2.977 | -0.0250 |
| `s2_balanced` | 0.9508 | 1.661 | 0.9267 | 3.591 | -0.0242 |
| `s3_wider_pivots` | 0.9533 | 1.799 | 0.9292 | 3.784 | -0.0242 |
| `s4_wider_pull` | 0.9658 | 2.040 | 0.9467 | 4.183 | -0.0192 |
| `s5_high_recall` | 0.9658 | 2.085 | 0.9467 | 4.724 | -0.0192 |

## Top-5 wall-time contributors (tuned profile, `s4_wider_pull`, mean ms/query)

1. `exact` brute-force: `2.4407 ms`
2. `dfrr_query_aware`: `1.9732 ms`
3. `hnsw_kernel`: `1.6460 ms`
4. `dfrr_static`: `1.3999 ms`
5. `vector_main`: `0.3319 ms`

## Ranked lift per change

1. Build fix: candidate-heap worst/best handling in construction search (`build.rs`): material recall lift from low-0.2 range to mid-0.3 range (DFRR static) and kernel lift from ~0.17 to ~0.24.
2. Build fix: chained entrypoint descent across levels (`build.rs`): major lift (kernel ~0.24 -> ~0.66, DFRR static ~0.38 -> ~0.75).
3. Build fix: heuristic neighbor selection for inserted node (`build.rs`): strong lift (kernel -> high-0.8s, DFRR static -> low/mid-0.9s).
4. Build fix: heuristic reciprocal edge selection (`build.rs`): final parity lift (kernel ~0.94, DFRR static ~0.97 on best config).
5. Query-aware routing tune: multiprobe nearest-centroid with cluster-size gating (`rank.rs` + benchmark ablation flags): QA recall lift +0.0100 absolute on best config (`0.9367 -> 0.9467`), gap to static improved from `-0.0292` to `-0.0192`.

## Query-aware-only tuning result

- Best observed routing setting: `qa-mode=multiprobe`, `qa-probe-count=5`, `qa-min-cluster-size=128`.
- Outcome: query-aware recall improves materially, but still trails static by about `1.9` recall points on best config at 1K.

## New ablation flags added (benchmark)

- `--qa-mode <nearest|multiprobe>`
- `--qa-probe-count <n>`
- `--qa-min-cluster-size <n>`

These are in addition to existing routing controls:

- `--cluster-count <n>`
- `--centroid-mode <stride|random>`
- `--fallback <fixed|none>`
